from pathlib import Path
import argparse
import fcntl
import hashlib
import inspect
import json
import shutil
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score
from sklearn.svm import SVC

import train_gl_interaction_v1_1 as base
import run_quality_fusion_v2_batch as util
import probe_motion_query_inner_v1 as mq
import probe_centered_motion_query_v1 as inputs
import evaluate_local_span_pair_v1 as common


BASELINE = "concat_l3_g4"
PRIMARY = "base_plus_dual_contrast"

EXTRAS = {
    "base_plus_mean_motion": ("global_mean_motion",),
    "base_plus_local_grid": ("local_grid",),
    "base_plus_local_contrast": ("local_contrast",),
    "base_plus_global_contrast": ("global_contrast",),
    PRIMARY: ("local_contrast", "global_contrast"),
    "base_plus_dual_static": ("local_static", "global_static"),
    "base_plus_time_shuffle": (
        "local_time_shuffle", "global_time_shuffle"
    ),
    "base_plus_position_shuffle": (
        "local_position_shuffle", "global_position_shuffle"
    ),
    "base_plus_dispersion": (
        "local_dispersion", "global_dispersion"
    ),
}

MODES = (BASELINE,) + tuple(EXTRAS)
C_VALUES, GAMMAS = mq.C_VALUES, mq.GAMMAS
ETA = 0.25

PAIRS = tuple(
    (PRIMARY, b) for b in MODES if b != PRIMARY
) + (
    ("base_plus_local_contrast", BASELINE),
    ("base_plus_local_grid", BASELINE),
)


def capture_grid(torch, output):
    h, w = output.shape[-2:]
    assert h >= 3 and w >= 2

    cells, areas = [], []


    for yy in np.array_split(np.arange(h), 3):
        for xx in np.array_split(np.arange(w), 2):
            cell = output[
                ...,
                int(yy[0]):int(yy[-1]) + 1,
                int(xx[0]):int(xx[-1]) + 1,
            ]
            cells.append(
                cell.mean((-1, -2)).transpose(1, 2)
            )
            areas.append(len(yy) * len(xx))

    grid = (
        torch.stack(cells, dim=2)
        .detach().cpu().numpy().copy()
    )
    mean = (
        output.detach().mean((-1, -2))
        .transpose(1, 2).cpu().numpy().copy()
    )

    weights = np.asarray(
        areas, dtype=np.float64
    ) / (h * w)

    reconstructed = np.einsum(
        "ktrc,r->ktc", grid, weights
    )

    np.testing.assert_allclose(
        reconstructed, mean,
        atol=5e-5, rtol=1e-5,
    )

    return grid, mean, weights


def extract(
    torch, prep, bundle, cache, requested
):
    (
        rows, labels, manifest, queries, keys,
        gstate, _, local_cache, global_cache,
    ) = bundle

    old_cfg = json.loads(
        (base.FEATURE_ROOT / "config.json").read_text(
            encoding="utf-8"
        )
    )
    old_index = json.loads(
        (base.FEATURE_ROOT / "cache_index.json").read_text(
            encoding="utf-8"
        )
    )

    assert (
        base.sha256_file(prep.core.__file__)
        == old_cfg["core_sha256"]
    )
    assert (
        base.sha256_file(prep.views.__file__)
        == old_cfg["views_sha256"]
    )

    cfg = dict(
        version="spatial_grid_3x2_v1",
        dataset_sha256=base.sha256_file(base.CSV_PATH),
        original_index_sha256=base.sha256_file(
            base.FEATURE_ROOT / "cache_index.json"
        ),
        local_index_sha256=base.sha256_file(
            local_cache / "cache_index.json"
        ),
        global_index_sha256=base.sha256_file(
            global_cache / "cache_index.json"
        ),
        checkpoint_sha256=old_cfg["checkpoint_sha256"],
        preparation_sha256=base.sha256_file(prep.__file__),
        core_sha256=old_cfg["core_sha256"],
        views_sha256=old_cfg["views_sha256"],
        extractor_sha256=hashlib.sha256(
            inspect.getsource(extract).encode()
        ).hexdigest(),
        grid_pool_sha256=hashlib.sha256(
            inspect.getsource(capture_grid).encode()
        ).hexdigest(),
        torch_version=str(torch.__version__),
        torchvision_version=str(
            prep.core.torchvision.__version__
        ),
        grid=[3, 2],
        partition=(
            "nonoverlapping array_split; row-major "
            "image regions, not anatomical labels"
        ),
        sampling="exact original frame indices and ROI",
        cnn_frozen=True,
    )

    cfg["signature"] = base.config_hash(cfg)
    cp = cache / "config.json"

    if cp.is_file():
        assert json.loads(
            cp.read_text(encoding="utf-8")
        ) == cfg, (
            "Cache configuration changed; "
            "choose a new cache-root"
        )
    else:
        assert not [
            p for p in cache.iterdir()
            if p.name != "worker.lock"
        ]
        base.write_json(cp, cfg)
        shutil.copyfile(
            __file__, cache / "source_program.py"
        )

    ip = cache / "cache_index.json"
    index = (
        json.loads(ip.read_text(encoding="utf-8"))
        if ip.is_file() else {}
    )

    model, handle = None, None
    captured, replays = [], []

    transform = (
        prep.core.R2Plus1D_18_Weights
        .KINETICS400_V1.transforms()
    )
    started = time.time()

    try:
        for i, row in enumerate(rows):
            sid = row["sample_id"]
            target = cache / (sid + ".npz")

            with np.load(
                base.FEATURE_ROOT / (sid + ".npz"),
                allow_pickle=False,
            ) as z:
                ix = z["sample_frame_indices"].copy()
                box = z["crop_box"].copy()
                n = int(z["decoded_frames"].item())
                fps = float(z["fps"].item())
                reference4 = {
                    "g": z["global_tokens"].copy(),
                    "l": z["local_tokens"].copy(),
                }

            if sid in index:
                assert (
                    target.is_file()
                    and base.sha256_file(target) == index[sid]
                ), "Grid cache changed: " + sid

            if not target.is_file():
                assert (
                    base.sha256_file(
                        Path(row["absolute_path"])
                    ) == row["sha256"]
                ), "Video changed: " + sid

                if model is None:
                    device_name = mq.select_device(
                        torch, requested
                    )
                    device = torch.device(device_name)

                    checkpoint = prep.core.checkpoint_path(
                        prep.OLD
                    )
                    assert Path(checkpoint).is_file()
                    assert (
                        base.sha256_file(checkpoint)
                        == old_cfg["checkpoint_sha256"]
                    )

                    prep.core.seed_all(42)
                    model = (
                        prep.core.pretrained(prep.OLD)
                        .eval()
                        .requires_grad_(False)
                        .to(device)
                    )

                    def hook(module, args, output):
                        captured.append(
                            capture_grid(torch, output)
                        )

                    handle = (
                        model.layer3.register_forward_hook(
                            hook
                        )
                    )

                print(
                    f"EXTRACT GRID {i+1}/{len(rows)} "
                    f"{sid}, clips={len(ix)}",
                    flush=True,
                )

                frames = prep.core.selected_frames(
                    Path(row["absolute_path"]),
                    ix, n, fps,
                )

                arrays, checks = {}, {}

                settings = (
                    (
                        "g", False,
                        global_cache / (sid + ".npz"),
                        "global_l3_tokens",
                    ),
                    (
                        "l", True,
                        local_cache / (sid + ".npz"),
                        "local_l3_tokens",
                    ),
                )

                for view, is_local, reference_path, key in settings:
                    captured.clear()

                    last = prep.encode(
                        model, transform, frames,
                        ix, box, is_local, device,
                    )

                    absolute4, relative4 = prep.replay(
                        last,
                        reference4[view],
                        sid + "/" + view + "_l4",
                    )

                    grid = np.concatenate(
                        [x[0] for x in captured]
                    ).astype(np.float32)

                    mean = np.concatenate(
                        [x[1] for x in captured]
                    ).astype(np.float32)

                    weights = captured[0][2]
                    assert all(
                        np.array_equal(x[2], weights)
                        for x in captured
                    )

                    with np.load(
                        reference_path,
                        allow_pickle=False,
                    ) as z:
                        ref = z[key].copy()

                    assert (
                        mean.shape == ref.shape
                        == (len(ix), 4, 256)
                    )
                    assert grid.shape == (
                        len(ix), 4, 6, 256
                    )

                    absolute3 = float(
                        np.max(np.abs(mean - ref))
                    )
                    relative3 = float(
                        np.max(
                            np.linalg.norm(
                                (mean - ref).reshape(-1, 256),
                                axis=1,
                            )
                            / np.linalg.norm(
                                ref.reshape(-1, 256),
                                axis=1,
                            ).clip(1e-6)
                        )
                    )

                    assert (
                        absolute3 <= 0.005
                        and relative3 <= 0.001
                    ), (
                        "Original L3 mean changed: "
                        + sid + "/" + view
                    )

                    arrays.update(
                        {
                            view + "_grid": grid,
                            view + "_mean": mean,
                            view + "_weights": weights,
                        }
                    )

                    checks[view] = [
                        absolute3, relative3,
                        absolute4, relative4,
                    ]

                tmp = target.with_suffix(".npz.tmp")

                with tmp.open("wb") as f:
                    np.savez_compressed(
                        f,
                        sample_id=sid,
                        signature=cfg["signature"],
                        source_feature_sha256=old_index[sid],
                        source_video_sha256=row["sha256"],
                        frame_indices=ix,
                        replay=np.asarray(
                            [checks["g"], checks["l"]]
                        ),
                        **arrays,
                    )

                tmp.replace(target)
                del frames, arrays

            with np.load(
                target, allow_pickle=False
            ) as z:
                assert str(z["sample_id"].item()) == sid
                assert (
                    str(z["signature"].item())
                    == cfg["signature"]
                )
                assert (
                    str(z["source_feature_sha256"].item())
                    == old_index[sid]
                )
                assert (
                    str(z["source_video_sha256"].item())
                    == row["sha256"]
                )
                assert np.array_equal(
                    z["frame_indices"], ix
                )

                for view in ("g", "l"):
                    grid = z[view + "_grid"]
                    mean = z[view + "_mean"]
                    weights = z[view + "_weights"]

                    assert grid.shape == (
                        len(ix), 4, 6, 256
                    )
                    assert mean.shape == (
                        len(ix), 4, 256
                    )
                    assert weights.shape == (6,)
                    assert np.all(weights > 0)
                    assert abs(
                        float(weights.sum()) - 1
                    ) < 1e-12

                    assert np.isfinite(grid).all()
                    assert np.isfinite(mean).all()

                    np.testing.assert_allclose(
                        np.einsum(
                            "ktrc,r->ktc",
                            grid, weights,
                        ),
                        mean,
                        atol=5e-5,
                        rtol=1e-5,
                    )

                replays.append(z["replay"].copy())

            if sid not in index:
                index[sid] = base.sha256_file(target)
                base.write_json(ip, index)

            if (
                i == 0
                or (i + 1) % 10 == 0
                or i + 1 == len(rows)
            ):
                print(
                    f"GRID CACHE {i+1}/{len(rows)} "
                    f"elapsed={time.time()-started:.1f}s; "
                    "means/L4 replay PASS",
                    flush=True,
                )

    finally:
        if handle is not None:
            handle.remove()

        if model is not None:
            model.cpu()
            del model

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    assert set(index) == {
        r["sample_id"] for r in rows
    }

    summary = dict(
        samples=len(rows),
        index_sha256=base.sha256_file(ip),
        signature=cfg["signature"],
        max_replay_by_view=np.max(
            np.stack(replays), axis=0
        ).tolist(),
    )

    base.write_json(
        cache / "complete.json", summary
    )

    print(
        "GRID EXTRACTION COMPLETE:",
        summary,
        flush=True,
    )


def region_statistics(x):
    assert x.ndim == 4

    x = x.reshape(
        -1, x.shape[-2], x.shape[-1]
    )

    return np.concatenate(
        [
            x.mean(0),
            np.abs(x).mean(0),
            x.std(0),
        ],
        axis=-1,
    )


def region_motion(grid, mean):
    grid = np.asarray(grid, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)

    scale = np.sqrt(
        np.mean(mean.mean(1) ** 2, axis=-1)
    ).clip(1e-6)

    raw = (
        np.diff(grid, axis=1)
        / scale[:, None, None, None]
    )

    whole = (
        np.diff(mean, axis=1)
        / scale[:, None, None]
    )

    return raw, raw - whole[:, :, None, :]


def permutation(sid, tag, size):
    seed = int(
        hashlib.sha256(
            f"spatial-grid-v1/{sid}/{tag}".encode()
        ).hexdigest()[:16],
        16,
    )

    p = np.random.default_rng(
        seed
    ).permutation(size)

    if np.array_equal(p, np.arange(size)):
        p = np.roll(p, 1)

    return p


def build_blocks(bundle, cache):
    (
        rows, labels, manifest,
        queries, keys, gstate, *_
    ) = bundle

    records = []

    for i, row in enumerate(rows):
        sid = row["sample_id"]

        r = dict(
            old=mq.statistics(queries[i]),
            global_=gstate[i],
            global_mean_motion=mq.statistics(keys[i]),
        )

        with np.load(
            cache / (sid + ".npz"),
            allow_pickle=False,
        ) as z:
            for view, name in (
                ("l", "local"),
                ("g", "global"),
            ):
                grid = z[
                    view + "_grid"
                ].astype(np.float64)

                mean = z[
                    view + "_mean"
                ].astype(np.float64)

                raw, contrast = region_motion(
                    grid, mean
                )
                pattern = region_statistics(contrast)

                r[name + "_contrast"] = pattern.ravel()

                r[name + "_dispersion"] = np.concatenate(
                    [
                        pattern.mean(0),
                        pattern.std(0),
                    ]
                )

                if name == "local":
                    r["local_grid"] = (
                        region_statistics(raw).ravel()
                    )

                state = (
                    grid - mean[:, :, None, :]
                ).mean(axis=1)

                r[name + "_static"] = np.concatenate(
                    [
                        state.mean(0),
                        state.std(0),
                    ],
                    axis=-1,
                ).ravel()

                order = permutation(
                    sid, view + "/position", 6
                )
                r[name + "_position_shuffle"] = (
                    pattern[order].ravel()
                )

                sg, sm = grid.copy(), mean.copy()

                for j in range(len(grid)):
                    order = permutation(
                        sid, f"time/{j}", 4
                    )
                    sg[j] = grid[j, order]
                    sm[j] = mean[j, order]

                _, changed = region_motion(sg, sm)

                r[name + "_time_shuffle"] = (
                    region_statistics(changed).ravel()
                )

        records.append(r)

    blocks = {
        n: np.stack([r[n] for r in records])
        for n in records[0]
    }
    blocks["global"] = blocks.pop("global_")

    assert all(
        np.isfinite(v).all()
        for v in blocks.values()
    )

    print(
        "FEATURE DIMENSIONS:",
        {k: v.shape[1] for k, v in blocks.items()},
        flush=True,
    )

    return blocks


def kernels(scaled, factor):
    a, b = common.matrix(
        scaled, ("old", "global"), factor
    )

    kt = {BASELINE: a}
    kv = {BASELINE: b}

    for mode, names in EXTRAS.items():
        ar, br = common.matrix(
            scaled, names, factor * ETA
        )
        kt[mode] = a * ar
        kv[mode] = b * br

    return kt, kv


def make_report(
    root, reference, rows, labels, manifest
):
    df = pd.read_csv(
        root / "oof_predictions.csv"
    )

    assert len(df) == 220 * len(MODES)
    assert not df.duplicated(
        ["model", "sample_index"]
    ).any()

    pp, points, metrics, cm = {}, {}, [], {}
    folds = np.empty(220, dtype=int)

    for o, f in enumerate(manifest["folds"]):
        folds[np.asarray(f["test"], dtype=int)] = o

    for mode in MODES:
        s = df[
            df.model == mode
        ].sort_values("sample_index")

        assert s.sample_index.tolist() == list(range(220))
        assert s.sample_id.tolist() == [
            r["sample_id"] for r in rows
        ]
        assert np.array_equal(
            s.label.to_numpy(int), labels
        )
        assert np.array_equal(
            s.outer_fold.to_numpy(int), folds
        )

        p = s.prediction.to_numpy(int)
        pp[mode] = p

        scores = util.fast_scores(labels, p)
        points[mode] = scores

        cm[mode] = base.calculate_metrics(
            labels, p
        )["confusion_matrix"]

        metrics.append(
            dict(
                model=mode,
                correct=int((p == labels).sum()),
                accuracy=scores[0],
                macro_f1=scores[1],
                balanced_accuracy=scores[2],
                recall0=float(
                    (p[labels == 0] == 0).mean()
                ),
                recall1=float(
                    (p[labels == 1] == 1).mean()
                ),
                recall2=float(
                    (p[labels == 2] == 2).mean()
                ),
            )
        )

    old = pd.read_csv(reference)
    old = old[
        old.model == BASELINE
    ].sort_values("sample_index")

    assert old.sample_index.tolist() == list(range(220))
    assert old.sample_id.tolist() == [
        r["sample_id"] for r in rows
    ]
    assert np.array_equal(
        old.label.to_numpy(int), labels
    )
    assert np.array_equal(
        old.outer_fold.to_numpy(int), folds
    )
    assert np.array_equal(
        old.prediction.to_numpy(int),
        pp[BASELINE],
    ), "Original 76.36% predictions changed"

    rng = np.random.default_rng(20261110)
    groups = [
        np.flatnonzero(labels == k)
        for k in range(3)
    ]
    samples = {m: [] for m in MODES}

    print(
        "BOOTSTRAP: 2000 paired patient resamples",
        flush=True,
    )

    for _ in range(2000):
        ix = np.concatenate(
            [
                rng.choice(g, len(g), replace=True)
                for g in groups
            ]
        )
        for m, p in pp.items():
            samples[m].append(
                util.fast_scores(
                    labels[ix], p[ix]
                )
            )

    ci, changes = [], []

    for a, b in PAIRS:
        delta = (
            np.asarray(samples[a])
            - np.asarray(samples[b])
        )

        for j, name in enumerate(
            ("accuracy", "macro_f1")
        ):
            lo, hi = np.percentile(
                delta[:, j], [2.5, 97.5]
            )

            ci.append(
                dict(
                    comparison=f"{a} - {b}",
                    metric=name,
                    difference=(
                        points[a][j] - points[b][j]
                    ),
                    ci95_low=lo,
                    ci95_high=hi,
                )
            )

        ga = pp[a] == labels
        gb = pp[b] == labels
        gained = int((ga & ~gb).sum())
        lost = int((~ga & gb).sum())

        changes.append(
            dict(
                comparison=f"{a} - {b}",
                corrected=gained,
                newly_wrong=lost,
                net=gained - lost,
            )
        )

    for name, values in (
        ("aggregate_results.csv", metrics),
        ("paired_bootstrap.csv", ci),
        ("patient_changes.csv", changes),
    ):
        util.save_csv(root / name, values)

    base.write_json(
        root / "confusion_matrices.json", cm
    )

    text = "\n".join(
        [
            "SPATIAL_GRID_REPORT_BEGIN",
            f"Run: {root}",
            (
                "DEVELOPMENT OOF: repeatedly inspected "
                "patients/folds, not independent confirmation."
            ),
            (
                "Primary: base_plus_dual_contrast. "
                "Same original sampling/ROI/backbone; "
                "only spatial pooling representation changes."
            ),
            (
                "Image grid regions are not anatomical "
                "labels. No ordinal/severity assumptions "
                "or physical gait measurements."
            ),
            (
                "Each extension retains the original "
                "descriptor and adds 0.25 normalized "
                "feature distance."
            ),
            (
                "Static/shuffle controls affect the NEW "
                "branch; the base CNN descriptor still "
                "contains temporal information."
            ),
            (
                "Temporal shuffle occurs after the CNN, "
                "with the same per-clip order in both views. "
                "It does not remove all motion information."
            ),
            (
                "Position shuffle differs by patient/view "
                "and remains constant across that patient's "
                "clips and time points."
            ),
            (
                "Original concat patient predictions "
                "reproduced exactly; all model parameters "
                "frozen before outer evaluation."
            ),
            "\nSELECTED PARAMETERS:",
            pd.read_csv(
                root / "selected_parameters.csv"
            ).to_string(
                index=False,
                float_format=lambda x: f"{x:.5f}",
            ),
            "\nPOOLED OOF:",
            pd.DataFrame(metrics).to_string(
                index=False,
                float_format=lambda x: f"{x:.5f}",
            ),
            "\nPAIRED PATIENT CHANGES:",
            pd.DataFrame(changes).to_string(index=False),
            "\nDESCRIPTIVE PAIRED BOOTSTRAP:",
            pd.DataFrame(ci).to_string(
                index=False,
                float_format=lambda x: f"{x:.5f}",
            ),
            (
                "Intervals condition on fitted predictions; "
                "exclude retraining/search uncertainty "
                "and multiplicity correction."
            ),
            "\nPRIMARY CONFUSION MATRIX:",
            str(cm[PRIMARY]),
            "SPATIAL_GRID_REPORT_END",
        ]
    )

    (root / "report.txt").write_text(
        text, encoding="utf-8"
    )
    print("\n" + text, flush=True)


def evaluate(root, cache, blocks, bundle):
    rows, labels, manifest, *_ = bundle

    old_root = (
        base.PROJECT / "runs/local_span_pair_outer_v1"
    )
    assert (old_root / "COMPLETE.json").is_file()

    reference = old_root / "oof_predictions.csv"

    cfg = dict(
        version="spatial_grid_eval_v1",
        models=MODES,
        primary=PRIMARY,
        extras=EXTRAS,
        eta=ETA,
        C_values=C_VALUES,
        gamma_factors=GAMMAS,
        dataset_sha256=base.sha256_file(base.CSV_PATH),
        fold_sha256=base.sha256_file(base.FOLD_PATH),
        cache_index_sha256=base.sha256_file(
            cache / "cache_index.json"
        ),
        cache_config_sha256=base.sha256_file(
            cache / "config.json"
        ),
        reference_oof_sha256=base.sha256_file(reference),
        previous_selection_sha256=base.sha256_file(
            old_root / "selected_parameters.csv"
        ),
        sources={
            n: base.sha256_file(p)
            for n, p in (
                ("program", __file__),
                ("base", base.__file__),
                ("utilities", util.__file__),
                ("inputs", inputs.__file__),
                ("query", mq.__file__),
                ("common", common.__file__),
            )
        },
        numpy_version=np.__version__,
        sklearn_version=sklearn.__version__,
        python_version=sys.version,
        status="development OOF",
    )

    cfg["fingerprint"] = base.config_hash(cfg)
    cp = root / "config.json"

    if cp.is_file():
        assert json.loads(
            cp.read_text(encoding="utf-8")
        )["fingerprint"] == cfg["fingerprint"], (
            "Resume mismatch; choose a new run-root"
        )
    else:
        assert not [
            p for p in root.iterdir()
            if p.name != "worker.lock"
        ]
        base.write_json(cp, cfg)
        shutil.copyfile(
            __file__, root / "source_program.py"
        )

    total = (
        5 * 3 * len(C_VALUES)
        * len(GAMMAS) * len(MODES)
        + 5 * len(MODES)
    )

    records, selected = [], []
    completed, started = 0, time.time()

    print(
        f"PLAN: {total} SVM fits "
        "including resumed fits; CPU",
        flush=True,
    )

    for outer, fold in enumerate(manifest["folds"]):
        for inner, sp in enumerate(fold["inner"]):
            tr = np.asarray(sp["train"], dtype=int)
            va = np.asarray(sp["val"], dtype=int)

            scaled, _ = common.prepare(
                blocks, tr, va
            )

            for factor in GAMMAS:
                done = root / (
                    f"inner/outer_{outer}/inner_{inner}/"
                    f"gamma_{factor:g}.json"
                )

                if done.is_file():
                    pack = json.loads(
                        done.read_text(encoding="utf-8")
                    )
                    assert (
                        pack["fingerprint"]
                        == cfg["fingerprint"]
                    )
                    current = pack["results"]

                else:
                    kt, kv = kernels(scaled, factor)
                    current = []

                    for mode in MODES:
                        for c in C_VALUES:
                            model = SVC(
                                C=c,
                                kernel="precomputed",
                            ).fit(
                                kt[mode], labels[tr]
                            )

                            p = model.predict(
                                kv[mode]
                            ).astype(int)

                            current.append(
                                dict(
                                    outer=outer,
                                    inner=inner,
                                    model=mode,
                                    C=c,
                                    gamma_factor=factor,
                                    macro_f1=float(
                                        f1_score(
                                            labels[va],
                                            p,
                                            average="macro",
                                            zero_division=0,
                                        )
                                    ),
                                )
                            )

                    base.write_json(
                        done,
                        dict(
                            fingerprint=cfg["fingerprint"],
                            results=current,
                        ),
                    )

                assert len(current) == (
                    len(MODES) * len(C_VALUES)
                )

                records.extend(current)
                completed += len(current)

                print(
                    f"INNER {completed}/{total}: "
                    f"outer={outer} inner={inner} "
                    f"gamma={factor:g}",
                    flush=True,
                )

        for mode in MODES:
            options = []

            for c in C_VALUES:
                for factor in GAMMAS:
                    rr = [
                        r for r in records
                        if r["outer"] == outer
                        and r["model"] == mode
                        and r["C"] == c
                        and r["gamma_factor"] == factor
                    ]

                    assert len(rr) == 3

                    options.append(
                        (
                            float(np.mean([
                                r["macro_f1"] for r in rr
                            ])),
                            c,
                            factor,
                        )
                    )

            score, c, factor = sorted(
                options,
                key=lambda z: (-z[0], z[1], z[2]),
            )[0]

            selected.append(
                dict(
                    outer=outer,
                    model=mode,
                    C=c,
                    gamma_factor=factor,
                    mean_inner_macro_f1=score,
                )
            )

    previous = pd.read_csv(
        old_root / "selected_parameters.csv"
    )

    for r in selected:
        if r["model"] == BASELINE:
            p = previous[
                (previous.outer == r["outer"])
                & (previous.model == BASELINE)
            ].iloc[0]

            assert (
                p.C == r["C"]
                and p.gamma_factor == r["gamma_factor"]
                and abs(
                    p.mean_inner_macro_f1
                    - r["mean_inner_macro_f1"]
                ) < 1e-12
            ), "Original baseline inner result changed"

    util.save_csv(
        root / "selected_parameters.csv", selected
    )
    util.save_csv(
        root / "inner_results.csv", records
    )
    base.write_json(
        root / "SELECTION_FROZEN.json",
        dict(
            fingerprint=cfg["fingerprint"],
            selected=selected,
        ),
    )

    schedule = {
        (r["outer"], r["model"]): r
        for r in selected
    }

    print(
        "PARAMETERS FROZEN. "
        "START OUTER DEVELOPMENT EVALUATION",
        flush=True,
    )

    oof, fold_results = [], []

    for outer, fold in enumerate(manifest["folds"]):
        tr = np.asarray(
            fold["trainval"], dtype=int
        )
        te = np.asarray(
            fold["test"], dtype=int
        )

        scaled, scalers = common.prepare(
            blocks, tr, te
        )

        folder = root / f"outer_{outer}"
        folder.mkdir(parents=True, exist_ok=True)
        asset = folder / "feature_assets.joblib"

        if not asset.is_file():
            tmp = asset.with_suffix(".tmp")

            joblib.dump(
                dict(
                    scalers=scalers,
                    scaled_train={
                        n: v[0]
                        for n, v in scaled.items()
                    },
                    train_indices=tr.tolist(),
                    config=cfg,
                ),
                tmp,
                compress=3,
            )

            tmp.replace(asset)

        asset_sha = base.sha256_file(asset)
        by_factor = {}

        for mode in MODES:
            r = schedule[(outer, mode)]
            c = float(r["C"])
            factor = float(r["gamma_factor"])

            dest = folder / mode
            dest.mkdir(parents=True, exist_ok=True)
            done = dest / "result.json"

            if done.is_file():
                result = json.loads(
                    done.read_text(encoding="utf-8")
                )

                assert (
                    result["fingerprint"]
                    == cfg["fingerprint"]
                )
                assert (
                    result["assets_sha256"]
                    == asset_sha
                )
                assert (
                    result["model_sha256"]
                    == base.sha256_file(
                        dest / "model.joblib"
                    )
                )

            else:
                if factor not in by_factor:
                    by_factor[factor] = kernels(
                        scaled, factor
                    )

                kt, kv = by_factor[factor]

                model = SVC(
                    C=c,
                    kernel="precomputed",
                ).fit(
                    kt[mode], labels[tr]
                )

                p = model.predict(
                    kv[mode]
                ).astype(int)

                tmp = dest / "model.joblib.tmp"

                joblib.dump(
                    dict(
                        model=model,
                        mode=mode,
                        C=c,
                        gamma_factor=factor,
                        assets_file=str(asset),
                        assets_sha256=asset_sha,
                        config=cfg,
                    ),
                    tmp,
                    compress=3,
                )

                tmp.replace(
                    dest / "model.joblib"
                )

                result = dict(
                    fingerprint=cfg["fingerprint"],
                    outer=outer,
                    model=mode,
                    C=c,
                    gamma_factor=factor,
                    model_sha256=base.sha256_file(
                        dest / "model.joblib"
                    ),
                    assets_sha256=asset_sha,
                    metrics=base.calculate_metrics(
                        labels[te], p
                    ),
                    predictions=[
                        dict(
                            sample_index=int(i),
                            sample_id=rows[i]["sample_id"],
                            label=int(labels[i]),
                            prediction=int(v),
                            outer_fold=outer,
                            model=mode,
                        )
                        for i, v in zip(te, p)
                    ],
                )

                base.write_json(done, result)

            assert result["C"] == c
            assert result["gamma_factor"] == factor
            assert [
                r["sample_index"]
                for r in result["predictions"]
            ] == te.tolist()

            oof.extend(result["predictions"])
            m = result["metrics"]

            fold_results.append(
                dict(
                    outer=outer,
                    model=mode,
                    C=c,
                    gamma_factor=factor,
                    accuracy=m["accuracy"],
                    macro_f1=m["macro_f1"],
                )
            )

            util.save_csv(
                root / "oof_predictions.csv", oof
            )
            util.save_csv(
                root / "outer_fold_results.csv",
                fold_results,
            )

            completed += 1

            print(
                f"OUTER {completed}/{total}: "
                f"outer={outer} {mode} "
                f"ACC={m['accuracy']:.4f} "
                f"F1={m['macro_f1']:.4f}",
                flush=True,
            )

    make_report(
        root, reference, rows, labels, manifest
    )

    assert completed == total

    base.write_json(
        root / "COMPLETE.json",
        dict(
            fingerprint=cfg["fingerprint"],
            fits=completed,
            seconds=time.time() - started,
            status="complete",
        ),
    )

    print(
        "全部空间分区提取、内外层评估和统计完成，程序结束。",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["auto", "cpu"],
        default="auto",
    )
    parser.add_argument(
        "--cache-root",
        default="dataset/spatial_grid_3x2_v1",
    )
    parser.add_argument(
        "--run-root",
        default="runs/spatial_grid_outer_v1",
    )

    args = parser.parse_args()

    import torch
    import prepare_gl_temporal_v1 as prep

    assert (
        Path(prep.ROOT).resolve()
        == base.PROJECT.resolve()
    )

    torch.set_num_threads(4)
    bundle = inputs.load_inputs()

    cache = Path(args.cache_root)
    root = Path(args.run_root)

    if not cache.is_absolute():
        cache = base.PROJECT / cache
    if not root.is_absolute():
        root = base.PROJECT / root

    cache.mkdir(parents=True, exist_ok=True)

    with (cache / "worker.lock").open("a") as lock:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

        extract(
            torch, prep, bundle, cache, args.device
        )

    blocks = build_blocks(bundle, cache)
    root.mkdir(parents=True, exist_ok=True)

    with (root / "worker.lock").open("a") as lock:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

        evaluate(root, cache, blocks, bundle)


if __name__ == "__main__":
    main()

