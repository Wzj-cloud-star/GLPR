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
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import train_gl_interaction_v1_1 as base
import run_quality_fusion_v2_batch as util
import local_multistage_inner_v1 as early
import evaluate_l3_temporal_fusion_v1 as prior
import probe_motion_query_inner_v1 as mq


BASELINE = "concat_l3_g4"
PRIMARY = "base_plus_span_difference"

REPLACE = {
    "matched_fast": ("fast", "global"),
    "matched_slow": ("slow", "global"),
    "matched_dual": ("fast", "slow", "global"),
}

EXTRA = {
    "base_plus_fast": ("fast",),
    "base_plus_slow": ("slow",),
    "base_plus_dual": ("fast", "slow"),
    PRIMARY: ("span_difference",),
    "base_plus_duration": ("duration",),
}

MODES = (BASELINE,) + tuple(REPLACE) + tuple(EXTRA)
C_VALUES, GAMMAS = mq.C_VALUES, mq.GAMMAS
ETA = 0.25

PAIRS = (
    ("matched_slow", "matched_fast"),
    ("matched_dual", "matched_fast"),
    (PRIMARY, BASELINE),
    ("base_plus_slow", BASELINE),
    ("base_plus_dual", BASELINE),
    (PRIMARY, "base_plus_fast"),
    (PRIMARY, "base_plus_slow"),
    (PRIMARY, "base_plus_dual"),
    (PRIMARY, "base_plus_duration"),
)


def sample_pair(n, fps, desired):
    assert n >= 16 and fps > 0 and desired >= 1

    fast_span = min(n - 1, int(round(fps)))
    slow_span = min(n - 1, int(round(2 * fps)))

    if desired == 1:
        starts = np.array([
            int(round((n - 1 - slow_span) / 2))
        ])
    else:
        starts = np.unique(
            np.rint(
                np.linspace(
                    0, n - 1 - slow_span, desired
                )
            ).astype(int)
        )

    centers = starts + slow_span / 2

    pair = [
        np.rint(
            centers[:, None]
            + np.linspace(
                -span / 2, span / 2, 16
            )[None]
        ).astype(int)
        for span in (fast_span, slow_span)
    ]

    for ix in pair:
        assert ix.min() >= 0 and ix.max() < n
        assert all(
            len(np.unique(v)) == 16 for v in ix
        )
        assert len(np.unique(ix, axis=0)) == len(ix)

    assert np.allclose(
        (pair[0][:, 0] + pair[0][:, -1]) / 2,
        centers,
        atol=0.5,
    )
    assert np.allclose(
        (pair[1][:, 0] + pair[1][:, -1]) / 2,
        centers,
        atol=0.5,
    )

    return pair[0], pair[1], centers


def old_inventory():
    root = (
        base.PROJECT.parent
        / "Parkinson_Gait_Second/results"
    )
    print("OLD MULTIRATE RESULTS:", root, flush=True)

    if not root.is_dir():
        return

    matches = [
        p for p in sorted(root.iterdir())
        if p.is_dir()
        and "rate" in p.name.lower()
    ]

    for p in matches[:6]:
        print("OLD DIRECTORY:", p, flush=True)

        subdirs = [
            x for x in sorted(p.iterdir())
            if x.is_dir()
        ][:3]

        for q in [p] + subdirs:
            for name in (
                "aggregate_results.csv",
                "summary.csv",
                "selected_inner_results.csv",
                "inner_summary.csv",
            ):
                f = q / name

                if f.is_file():
                    try:
                        d = pd.read_csv(f)
                        print(
                            str(f),
                            "rows=", len(d),
                            "\n",
                            d.head(12).to_string(index=False),
                            flush=True,
                        )
                    except Exception as e:
                        print(
                            "OLD RESULT READ ERROR:",
                            f,
                            type(e).__name__,
                            str(e),
                            flush=True,
                        )

    if not matches:
        print(
            "No top-level directory name containing "
            "'rate'; this does not establish no "
            "earlier study.",
            flush=True,
        )


def extract(
    torch, prep, rows, data, cache, requested
):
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

    local = (
        base.PROJECT / "dataset/local_multistage_v1"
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
        version="local_span_pair_1s2s_v1",
        dataset_sha256=base.sha256_file(base.CSV_PATH),
        original_index_sha256=base.sha256_file(
            base.FEATURE_ROOT / "cache_index.json"
        ),
        local_index_sha256=base.sha256_file(
            local / "cache_index.json"
        ),
        checkpoint_sha256=old_cfg["checkpoint_sha256"],
        prep_sha256=base.sha256_file(prep.__file__),
        core_sha256=old_cfg["core_sha256"],
        views_sha256=old_cfg["views_sha256"],
        sampler_sha256=hashlib.sha256(
            inspect.getsource(sample_pair).encode()
        ).hexdigest(),
        extractor_sha256=hashlib.sha256(
            inspect.getsource(extract).encode()
        ).hexdigest(),
        torch_version=str(torch.__version__),
        torchvision_version=str(
            prep.core.torchvision.__version__
        ),
        frames=16,
        fast_target_span_s=1,
        slow_target_span_s=2,
        cnn_frozen=True,
        sampling=(
            "common centers and clip count; fit slow "
            "window; shorten to video span; no repeated "
            "frames or duplicate clips"
        ),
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
    captured, metadata = [], []

    transform = (
        prep.core.R2Plus1D_18_Weights
        .KINETICS400_V1.transforms()
    )
    started = time.time()

    try:
        for i, (row, item) in enumerate(zip(rows, data)):
            sid = row["sample_id"]

            with np.load(
                base.FEATURE_ROOT / (sid + ".npz"),
                allow_pickle=False,
            ) as z:
                old_ix = z["sample_frame_indices"].copy()
                box = z["crop_box"].copy()
                n = int(z["decoded_frames"].item())
                fps = float(z["fps"].item())
                reference4 = z["local_tokens"].copy()

            fi, si, centers = sample_pair(
                n, fps, len(old_ix)
            )

            target = cache / (sid + ".npz")

            if sid in index:
                assert (
                    target.is_file()
                    and base.sha256_file(target) == index[sid]
                ), "Cache bytes changed: " + sid

            if not target.is_file():
                assert (
                    base.sha256_file(
                        Path(row["absolute_path"])
                    ) == row["sha256"]
                ), "Video changed: " + sid

                first = model is None

                if first:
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

                    def capture(module, inputs, output):
                        captured.append(
                            output.detach()
                            .mean((-1, -2))
                            .transpose(1, 2)
                            .cpu().numpy().copy()
                        )

                    handle = (
                        model.layer3.register_forward_hook(
                            capture
                        )
                    )

                needed = np.concatenate(
                    [fi, si, old_ix] if first else [fi, si],
                    axis=0,
                )

                frames = prep.core.selected_frames(
                    Path(row["absolute_path"]),
                    needed, n, fps,
                )

                if first:
                    captured.clear()

                    replay4 = prep.encode(
                        model, transform, frames,
                        old_ix, box, True, device,
                    )

                    absolute, relative = prep.replay(
                        replay4,
                        reference4,
                        sid + "/original_local_l4",
                    )

                    replay3 = np.concatenate(captured)

                    with np.load(
                        local / (sid + ".npz"),
                        allow_pickle=False,
                    ) as z:
                        reference3 = z[
                            "local_l3_tokens"
                        ].copy()

                    assert replay3.shape == reference3.shape

                    absolute3 = float(
                        np.max(np.abs(replay3 - reference3))
                    )
                    relative3 = float(
                        np.max(
                            np.linalg.norm(
                                (replay3 - reference3)
                                .reshape(-1, 256),
                                axis=1,
                            )
                            / np.linalg.norm(
                                reference3.reshape(-1, 256),
                                axis=1,
                            ).clip(1e-6)
                        )
                    )

                    assert (
                        absolute3 <= 0.005
                        and relative3 <= 0.001
                    ), "Original L3 replay changed"

                    base.write_json(
                        cache / "replay_audit.json",
                        dict(
                            sample_id=sid,
                            l4_max_abs=absolute,
                            l4_max_rel=relative,
                            l3_max_abs=absolute3,
                            l3_max_rel=relative3,
                        ),
                    )

                    print(
                        "ORIGINAL L3/L4 REPLAY PASS:",
                        sid,
                        flush=True,
                    )

                print(
                    f"EXTRACT {i+1}/{len(rows)} {sid}: "
                    f"oldK={len(old_ix)} pairK={len(fi)} "
                    "target spans=1s,2s",
                    flush=True,
                )

                captured.clear()
                f4 = prep.encode(
                    model, transform, frames,
                    fi, box, True, device,
                )
                f3 = np.concatenate(
                    captured
                ).astype(np.float32)

                same = np.array_equal(fi, si)

                if same:
                    s3, s4 = f3.copy(), f4.copy()
                else:
                    captured.clear()
                    s4 = prep.encode(
                        model, transform, frames,
                        si, box, True, device,
                    )
                    s3 = np.concatenate(
                        captured
                    ).astype(np.float32)

                tmp = target.with_suffix(".npz.tmp")

                with tmp.open("wb") as f:
                    np.savez_compressed(
                        f,
                        sample_id=sid,
                        signature=cfg["signature"],
                        source_feature_sha256=old_index[sid],
                        source_video_sha256=row["sha256"],
                        fast_indices=fi,
                        slow_indices=si,
                        centers=centers,
                        fast_l3_tokens=f3,
                        slow_l3_tokens=s3,
                        fast_l4_tokens=f4,
                        slow_l4_tokens=s4,
                    )

                tmp.replace(target)
                del frames, f3, f4, s3, s4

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
                    z["fast_indices"], fi
                )
                assert np.array_equal(
                    z["slow_indices"], si
                )

                expected = (
                    ("fast_l3_tokens", (len(fi), 4, 256)),
                    ("slow_l3_tokens", (len(fi), 4, 256)),
                    ("fast_l4_tokens", (len(fi), 2, 512)),
                    ("slow_l4_tokens", (len(fi), 2, 512)),
                )

                for name, shape in expected:
                    assert z[name].shape == shape
                    assert np.isfinite(z[name]).all()

            if sid not in index:
                index[sid] = base.sha256_file(target)
                base.write_json(ip, index)

            label = (
                int(item["label"])
                if "label" in item
                else int(row["label"])
            )

            metadata.append(
                dict(
                    sample_id=sid,
                    label=label,
                    duration_s=n / fps,
                    full_2s=int(
                        n - 1 >= int(round(2 * fps))
                    ),
                    old_clips=len(old_ix),
                    pair_clips=len(fi),
                    fast_span_s=float(
                        np.median(fi[:, -1] - fi[:, 0])
                        / fps
                    ),
                    slow_span_s=float(
                        np.median(si[:, -1] - si[:, 0])
                        / fps
                    ),
                    same_indices=int(
                        np.array_equal(fi, si)
                    ),
                )
            )

            if (
                (i + 1) % 10 == 0
                or i == 0
                or i + 1 == len(rows)
            ):
                print(
                    f"CACHE {i+1}/{len(rows)} "
                    f"elapsed={time.time()-started:.1f}s",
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
    assert (cache / "replay_audit.json").is_file()

    util.save_csv(
        cache / "sampling_audit.csv",
        metadata,
    )

    base.write_json(
        cache / "complete.json",
        dict(
            samples=len(rows),
            index_sha256=base.sha256_file(ip),
            signature=cfg["signature"],
        ),
    )

    print(
        "PAIR CACHE COMPLETE. SAMPLING AUDIT:\n",
        pd.DataFrame(metadata).groupby("label").agg(
            patients=("sample_id", "count"),
            full_2s=("full_2s", "sum"),
            median_pair_clips=("pair_clips", "median"),
        ),
        flush=True,
    )

    return metadata


def build_blocks(data, cache, local, metadata):
    records = []

    for item, m in zip(data, metadata):
        sid = item["sample_id"]

        with np.load(
            local / (sid + ".npz"),
            allow_pickle=False,
        ) as z:
            old = mq.statistics(
                mq.differences(z["local_l3_tokens"])
            )

        with np.load(
            cache / (sid + ".npz"),
            allow_pickle=False,
        ) as z:
            fast = mq.differences(
                z["fast_l3_tokens"]
            )
            slow = mq.differences(
                z["slow_l3_tokens"]
            )

        records.append(
            dict(
                old=old,
                global_=early.pooled_state(item["g"]),
                fast=mq.statistics(fast),
                slow=mq.statistics(slow),
                span_difference=mq.statistics(
                    slow - fast
                ),
                duration=np.array(
                    [
                        np.log1p(m["duration_s"]),
                        m["fast_span_s"],
                        m["slow_span_s"],
                        m["pair_clips"],
                        m["full_2s"],
                        m["same_indices"],
                    ],
                    dtype=float,
                ),
            )
        )

    blocks = {
        n: np.stack([r[n] for r in records])
        for n in records[0]
    }
    blocks["global"] = blocks.pop("global_")

    assert all(
        np.isfinite(v).all()
        for v in blocks.values()
    )

    return blocks


def prepare(blocks, tr, va):
    scaled, scalers = {}, {}

    for name, x in blocks.items():
        sc = StandardScaler().fit(x[tr])
        scaled[name] = (
            sc.transform(x[tr]),
            sc.transform(x[va]),
        )
        scalers[name] = sc

    return scaled, scalers


def matrix(scaled, names, factor):
    a, b = [
        np.concatenate(
            [scaled[n][j] for n in names],
            axis=1,
        )
        for j in (0, 1)
    ]

    variance = float(a.var())
    gamma = (
        factor / (a.shape[1] * variance)
        if variance > 0 else factor
    )

    return (
        rbf_kernel(a, a, gamma=gamma),
        rbf_kernel(b, a, gamma=gamma),
    )


def kernels(scaled, factor):
    a, b = matrix(
        scaled, ("old", "global"), factor
    )

    kt = {BASELINE: a}
    kv = {BASELINE: b}

    for mode, names in REPLACE.items():
        kt[mode], kv[mode] = matrix(
            scaled, names, factor
        )

    for mode, names in EXTRA.items():
        ar, br = matrix(
            scaled, names, factor * ETA
        )
        kt[mode] = a * ar
        kv[mode] = b * br

    return kt, kv


def report(
    root, reference, rows, labels,
    manifest, metadata
):
    df = pd.read_csv(root / "oof_predictions.csv")

    assert len(df) == 220 * len(MODES)
    assert not df.duplicated(
        ["model", "sample_index"]
    ).any()

    pp, points, confusions = {}, {}, {}
    folds = np.empty(220, dtype=int)

    for outer, f in enumerate(manifest["folds"]):
        folds[np.asarray(f["test"], dtype=int)] = outer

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

        pp[mode] = s.prediction.to_numpy(int)
        points[mode] = util.fast_scores(
            labels, pp[mode]
        )
        confusions[mode] = base.calculate_metrics(
            labels, pp[mode]
        )["confusion_matrix"]

    old = pd.read_csv(reference)
    s = old[
        old.model == BASELINE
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
    assert np.array_equal(
        s.prediction.to_numpy(int), pp[BASELINE]
    ), "Original concat patient predictions changed"

    metric_rows, subset_rows = [], []
    full = np.asarray(
        [m["full_2s"] for m in metadata],
        dtype=bool,
    )

    for mode, p in pp.items():
        score = points[mode]

        metric_rows.append(
            dict(
                model=mode,
                correct=int((p == labels).sum()),
                accuracy=score[0],
                macro_f1=score[1],
                balanced_accuracy=score[2],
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

        for name, mask in (
            ("full_2s", full),
            ("shorter_than_2s", ~full),
        ):
            if mask.any():
                sc = util.fast_scores(
                    labels[mask], p[mask]
                )
                subset_rows.append(
                    dict(
                        subset=name,
                        n=int(mask.sum()),
                        model=mode,
                        correct=int(
                            (p[mask] == labels[mask]).sum()
                        ),
                        accuracy=sc[0],
                        macro_f1=sc[1],
                    )
                )

    rng = np.random.default_rng(20261110)
    groups = [
        np.flatnonzero(labels == k)
        for k in range(3)
    ]
    samples = {m: [] for m in MODES}

    print(
        "BOOTSTRAP 2000 paired patient resamples",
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
                util.fast_scores(labels[ix], p[ix])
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
        ("aggregate_results.csv", metric_rows),
        ("subset_results.csv", subset_rows),
        ("paired_bootstrap.csv", ci),
        ("patient_changes.csv", changes),
    ):
        util.save_csv(root / name, values)

    base.write_json(
        root / "confusion_matrices.json",
        confusions,
    )

    text = "\n".join(
        [
            "LOCAL_SPAN_PAIR_REPORT_BEGIN",
            f"Run: {root}",
            (
                "DEVELOPMENT OOF: previously inspected "
                "patients/folds; not independent confirmation."
            ),
            (
                "Primary predeclared: base_plus_span_difference. "
                "All 220 patients retained; shortened "
                "windows for short videos."
            ),
            (
                "Matched fast/slow use identical target "
                "centers and clip counts, 16 unique frames; "
                "no duplicate clips."
            ),
            (
                "Original sampling baseline differs from "
                "matched-center fast. Original concat "
                "predictions reproduced exactly."
            ),
            (
                "Span difference compares relative-position "
                "feature responses across window scales; "
                "it is not measured physical velocity."
            ),
            (
                "Duration-only augmentation is a "
                "recording-protocol control, not a "
                "clinical gait feature."
            ),
            "\nSELECTED PARAMETERS:",
            pd.read_csv(
                root / "selected_parameters.csv"
            ).to_string(
                index=False,
                float_format=lambda x: f"{x:.5f}",
            ),
            "\nPOOLED OOF:",
            pd.DataFrame(metric_rows).to_string(
                index=False,
                float_format=lambda x: f"{x:.5f}",
            ),
            (
                "\nSUBSET DESCRIPTIONS "
                "(same OOF fits, no subgroup retraining):"
            ),
            pd.DataFrame(subset_rows).to_string(
                index=False,
                float_format=lambda x: f"{x:.5f}",
            ),
            "\nPAIRED CHANGES:",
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
            str(confusions[PRIMARY]),
            "LOCAL_SPAN_PAIR_REPORT_END",
        ]
    )

    (root / "report.txt").write_text(
        text, encoding="utf-8"
    )
    print("\n" + text, flush=True)


def evaluate(
    root, cache, blocks, metadata,
    rows, labels, manifest
):
    old_root = (
        base.PROJECT
        / "runs/learned_motion_fusion_outer_v1"
    )
    reference = old_root / "oof_predictions.csv"

    assert (old_root / "COMPLETE.json").is_file()

    cfg = dict(
        version="local_span_pair_eval_v1",
        models=MODES,
        primary=PRIMARY,
        C_values=C_VALUES,
        gamma_factors=GAMMAS,
        eta=ETA,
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
                ("query", mq.__file__),
                ("features", early.__file__),
                ("prior", prior.__file__),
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

    records, selected = [], []
    completed, started = 0, time.time()

    total = (
        5 * 3 * len(C_VALUES)
        * len(GAMMAS) * len(MODES)
        + 5 * len(MODES)
    )

    print(
        f"CLASSIFIER PLAN: {total} SVM fits "
        "including resumed fits; CPU",
        flush=True,
    )

    for outer, fold in enumerate(manifest["folds"]):
        for inner, sp in enumerate(fold["inner"]):
            tr = np.asarray(sp["train"], dtype=int)
            va = np.asarray(sp["val"], dtype=int)
            scaled, _ = prepare(blocks, tr, va)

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
            old = previous[
                (previous.outer == r["outer"])
                & (previous.model == BASELINE)
            ].iloc[0]

            assert (
                old.C == r["C"]
                and old.gamma_factor == r["gamma_factor"]
                and abs(
                    old.mean_inner_macro_f1
                    - r["mean_inner_macro_f1"]
                ) < 1e-12
            ), "Original baseline inner results changed"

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
        tr = np.asarray(fold["trainval"], dtype=int)
        te = np.asarray(fold["test"], dtype=int)

        scaled, scalers = prepare(blocks, tr, te)
        by_factor = {}

        asset_dir = root / f"outer_{outer}"
        asset_dir.mkdir(parents=True, exist_ok=True)
        asset_path = asset_dir / "feature_assets.joblib"

        if not asset_path.is_file():
            tmp = asset_path.with_suffix(".tmp")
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
            tmp.replace(asset_path)

        asset_sha = base.sha256_file(asset_path)

        for mode in MODES:
            r = schedule[(outer, mode)]
            c = float(r["C"])
            factor = float(r["gamma_factor"])

            folder = root / f"outer_{outer}/{mode}"
            folder.mkdir(parents=True, exist_ok=True)
            done = folder / "result.json"

            if done.is_file():
                result = json.loads(
                    done.read_text(encoding="utf-8")
                )
                assert (
                    result["fingerprint"]
                    == cfg["fingerprint"]
                )
                assert (
                    result["model_sha256"]
                    == base.sha256_file(
                        folder / "model.joblib"
                    )
                )
                assert (
                    result["assets_sha256"]
                    == asset_sha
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
                ).fit(kt[mode], labels[tr])

                p = model.predict(
                    kv[mode]
                ).astype(int)

                tmp = folder / "model.joblib.tmp"

                joblib.dump(
                    dict(
                        model=model,
                        mode=mode,
                        C=c,
                        gamma_factor=factor,
                        assets_file=str(asset_path),
                        assets_sha256=asset_sha,
                        config=cfg,
                    ),
                    tmp,
                    compress=3,
                )

                tmp.replace(folder / "model.joblib")

                result = dict(
                    fingerprint=cfg["fingerprint"],
                    outer=outer,
                    model=mode,
                    C=c,
                    gamma_factor=factor,
                    model_sha256=base.sha256_file(
                        folder / "model.joblib"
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

    report(
        root, reference, rows, labels,
        manifest, metadata,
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
        "全部双时间窗特征提取、内外层评估和统计完成，程序结束。",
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
        default="dataset/local_span_pair_1s2s_v1",
    )
    parser.add_argument(
        "--run-root",
        default="runs/local_span_pair_outer_v1",
    )

    args = parser.parse_args()

    import torch
    import prepare_gl_temporal_v1 as prep

    assert (
        Path(prep.ROOT).resolve()
        == base.PROJECT.resolve()
    )

    torch.set_num_threads(4)

    rows, labels, data, manifest = base.load_assets()
    util.audit(rows, labels, data, manifest)

    local = (
        base.PROJECT / "dataset/local_multistage_v1"
    )
    prior.validate_inputs(
        local,
        base.PROJECT / "runs/local_multistage_inner_v1",
        rows,
        data,
    )

    cache = Path(args.cache_root)
    root = Path(args.run_root)

    if not cache.is_absolute():
        cache = base.PROJECT / cache
    if not root.is_absolute():
        root = base.PROJECT / root

    old_inventory()

    cache.mkdir(parents=True, exist_ok=True)

    with (cache / "worker.lock").open("a") as lock:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
        metadata = extract(
            torch, prep, rows, data,
            cache, args.device,
        )

    blocks = build_blocks(
        data, cache, local, metadata
    )

    root.mkdir(parents=True, exist_ok=True)

    with (root / "worker.lock").open("a") as lock:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
        evaluate(
            root, cache, blocks, metadata,
            rows, labels, manifest,
        )


if __name__ == "__main__":
    main()

