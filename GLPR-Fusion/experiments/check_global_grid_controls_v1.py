from pathlib import Path
import argparse
import fcntl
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

import evaluate_spatial_grid_v1 as grid


base, util, common = grid.base, grid.util, grid.common
BASELINE = grid.BASELINE
CANDIDATE = "base_plus_global_contrast"
FIXED = "global_fixed_plus_local"

FEATURES = {
    "global_raw_grid_control": ("global_grid",),
    "global_static_control": ("global_static",),
    "global_time_shuffle_control": (
        "global_time_shuffle",
    ),
    "global_position_shuffle_control": (
        "global_position_shuffle",
    ),
    "global_dispersion_control": (
        "global_dispersion",
    ),
}

NEW_MODES = tuple(FEATURES) + (FIXED,)
MODES = (BASELINE, CANDIDATE) + NEW_MODES

IMPORTED = (
    "base_plus_dual_contrast",
    "base_plus_local_grid",
    "base_plus_mean_motion",
)

PAIRS = (
    (CANDIDATE, BASELINE),
    (CANDIDATE, "base_plus_mean_motion"),
    (CANDIDATE, "base_plus_dual_contrast"),
    (CANDIDATE, "base_plus_local_grid"),
) + tuple(
    (CANDIDATE, m) for m in FEATURES
) + (
    (FIXED, CANDIDATE),
    (FIXED, "base_plus_dual_contrast"),
)


def load_inputs():
    bundle = grid.inputs.load_inputs()
    rows, labels, manifest, *_ = bundle

    previous = (
        base.PROJECT / "runs/spatial_grid_outer_v1"
    )
    cache = (
        base.PROJECT / "dataset/spatial_grid_3x2_v1"
    )

    assert (previous / "COMPLETE.json").is_file(), (
        "Previous spatial run incomplete"
    )

    cfg = json.loads(
        (previous / "config.json").read_text(
            encoding="utf-8"
        )
    )

    for name, module in (
        ("program", grid),
        ("base", base),
        ("utilities", util),
        ("inputs", grid.inputs),
        ("query", grid.mq),
        ("common", common),
    ):
        assert (
            cfg["sources"][name]
            == base.sha256_file(module.__file__)
        ), "Previous source changed: " + name

    assert cfg["dataset_sha256"] == base.sha256_file(
        base.CSV_PATH
    )
    assert cfg["fold_sha256"] == base.sha256_file(
        base.FOLD_PATH
    )
    assert cfg["cache_config_sha256"] == base.sha256_file(
        cache / "config.json"
    )

    complete = json.loads(
        (cache / "complete.json").read_text(
            encoding="utf-8"
        )
    )
    index = json.loads(
        (cache / "cache_index.json").read_text(
            encoding="utf-8"
        )
    )

    assert (
        cfg["cache_index_sha256"]
        == complete["index_sha256"]
        == base.sha256_file(cache / "cache_index.json")
    )
    assert set(index) == {
        r["sample_id"] for r in rows
    }

    raw = []

    for row in rows:
        sid = row["sample_id"]
        path = cache / (sid + ".npz")

        assert base.sha256_file(path) == index[sid], (
            "Grid cache changed: " + sid
        )

        with np.load(path, allow_pickle=False) as z:
            assert str(z["sample_id"].item()) == sid

            motion, _ = grid.region_motion(
                z["g_grid"], z["g_mean"]
            )
            raw.append(
                grid.region_statistics(motion).ravel()
            )

    all_blocks = grid.build_blocks(bundle, cache)

    keep = {
        "old",
        "global",
        "global_contrast",
        "local_contrast",
        "global_static",
        "global_time_shuffle",
        "global_position_shuffle",
        "global_dispersion",
    }

    blocks = {
        n: all_blocks[n] for n in keep
    }
    blocks["global_grid"] = np.stack(raw)

    assert all(
        np.isfinite(v).all()
        for v in blocks.values()
    )

    logfile = (
        base.PROJECT / "logs/spatial_grid_outer_v1.log"
    )

    if logfile.is_file():
        print(
            "PREVIOUS EXTRACTION DEVICE LOG:",
            flush=True,
        )

        for line in logfile.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines():
            if any(
                w in line
                for w in (
                    "ENCODER DEVICE:",
                    "VISIBLE GPU ",
                    "No visible GPU",
                )
            ):
                print(line, flush=True)

    print(
        "VERIFIED CACHES: CPU follow-up; "
        "no video decoding or CNN extraction",
        flush=True,
    )

    return bundle, blocks, previous, cache


def kernels(scaled, factor):
    a, b = common.matrix(
        scaled, ("old", "global"), factor
    )
    g, gv = common.matrix(
        scaled,
        ("global_contrast",),
        factor * grid.ETA,
    )

    kt = {
        BASELINE: a,
        CANDIDATE: a * g,
    }
    kv = {
        BASELINE: b,
        CANDIDATE: b * gv,
    }

    for mode, names in FEATURES.items():
        ar, br = common.matrix(
            scaled, names, factor * grid.ETA
        )
        kt[mode] = a * ar
        kv[mode] = b * br

    l, lv = common.matrix(
        scaled,
        ("local_contrast",),
        factor * grid.ETA,
    )


    kt[FIXED] = a * g * l
    kv[FIXED] = b * gv * lv

    return kt, kv


def predictions(
    frame, mode, rows, labels, folds
):
    s = frame[
        frame.model == mode
    ].sort_values("sample_index")

    assert s.sample_index.tolist() == list(range(220)), mode
    assert s.sample_id.tolist() == [
        r["sample_id"] for r in rows
    ], mode
    assert np.array_equal(
        s.label.to_numpy(int), labels
    ), mode
    assert np.array_equal(
        s.outer_fold.to_numpy(int), folds
    ), mode

    p = s.prediction.to_numpy(int)
    assert np.isin(p, [0, 1, 2]).all()

    return p


def make_report(root, previous, bundle):
    rows, labels, manifest, *_ = bundle

    fresh = pd.read_csv(
        root / "oof_predictions.csv"
    )
    old = pd.read_csv(
        previous / "oof_predictions.csv"
    )

    assert len(fresh) == 220 * len(MODES)
    assert not fresh.duplicated(
        ["model", "sample_index"]
    ).any()

    folds = np.empty(220, dtype=int)

    for o, f in enumerate(manifest["folds"]):
        folds[np.asarray(f["test"], dtype=int)] = o

    for mode in (BASELINE, CANDIDATE):
        np.testing.assert_array_equal(
            predictions(
                fresh, mode, rows, labels, folds
            ),
            predictions(
                old, mode, rows, labels, folds
            ),
            err_msg=(
                "Reference patient predictions changed: "
                + mode
            ),
        )

    combined = pd.concat(
        [
            fresh,
            old[old.model.isin(IMPORTED)],
        ],
        ignore_index=True,
    )

    assert not combined.duplicated(
        ["model", "sample_index"]
    ).any()

    combined.to_csv(
        root / "comparison_oof_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pp, points, metrics, confusions = {}, {}, [], {}

    for mode in MODES + IMPORTED:
        p = predictions(
            combined, mode, rows, labels, folds
        )
        pp[mode] = p

        s = util.fast_scores(labels, p)
        points[mode] = s

        confusions[mode] = base.calculate_metrics(
            labels, p
        )["confusion_matrix"]

        metrics.append(
            dict(
                model=mode,
                correct=int((p == labels).sum()),
                accuracy=s[0],
                macro_f1=s[1],
                balanced_accuracy=s[2],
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

    rng = np.random.default_rng(20261110)
    groups = [
        np.flatnonzero(labels == k)
        for k in range(3)
    ]
    samples = {m: [] for m in pp}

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

    by_class = []

    for label in range(3):
        mask = labels == label
        a = pp[CANDIDATE][mask] == labels[mask]
        b = pp[BASELINE][mask] == labels[mask]

        by_class.append(
            dict(
                label=label,
                n=int(mask.sum()),
                corrected=int((a & ~b).sum()),
                newly_wrong=int((~a & b).sum()),
                net=int(a.sum() - b.sum()),
            )
        )

    for name, values in (
        ("aggregate_results.csv", metrics),
        ("paired_bootstrap.csv", ci),
        ("patient_changes.csv", changes),
        ("candidate_class_changes.csv", by_class),
    ):
        util.save_csv(root / name, values)

    base.write_json(
        root / "confusion_matrices.json",
        confusions,
    )

    text = "\n".join(
        [
            "GLOBAL_GRID_CONTROLS_REPORT_BEGIN",
            f"Run: {root}",
            (
                "EXPLORATORY FOLLOW-UP: global contrast "
                "was discovered after inspecting previous "
                "outer OOF. Same patients; not independent "
                "confirmation."
            ),
            (
                "The original predeclared dual-contrast "
                "candidate failed; its OOF is retained "
                "as an imported reference."
            ),
            (
                "Baseline and global-contrast patient "
                "predictions reproduced exactly. Six new "
                "controls selected using inner folds only."
            ),
            (
                "All controls retain the original two-view "
                "base descriptor. Static/time/position "
                "controls affect the added global branch only."
            ),
            (
                "Fixed-global-plus-local uses "
                "base*Kglobal^0.25*Klocal^0.25. "
                "Global coefficient is preserved in the "
                "kernel formula; each model selects its "
                "own C/gamma."
            ),
            (
                "No CNN extraction, new pooling resolution, "
                "or outer-driven weight search."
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
            "\nCANDIDATE - BASELINE BY CLASS:",
            pd.DataFrame(by_class).to_string(index=False),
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
            "\nCANDIDATE CONFUSION MATRIX:",
            str(confusions[CANDIDATE]),
            "GLOBAL_GRID_CONTROLS_REPORT_END",
        ]
    )

    (root / "report.txt").write_text(
        text, encoding="utf-8"
    )
    print("\n" + text, flush=True)


def evaluate(
    root, bundle, blocks, previous, cache
):
    rows, labels, manifest, *_ = bundle

    cfg = dict(
        version="global_grid_controls_v1",
        models=MODES,
        new_controls=NEW_MODES,
        candidate=CANDIDATE,
        C_values=grid.C_VALUES,
        gamma_factors=grid.GAMMAS,
        eta=grid.ETA,
        dataset_sha256=base.sha256_file(base.CSV_PATH),
        fold_sha256=base.sha256_file(base.FOLD_PATH),
        cache_index_sha256=base.sha256_file(
            cache / "cache_index.json"
        ),
        previous_config_sha256=base.sha256_file(
            previous / "config.json"
        ),
        previous_oof_sha256=base.sha256_file(
            previous / "oof_predictions.csv"
        ),
        previous_selection_sha256=base.sha256_file(
            previous / "selected_parameters.csv"
        ),
        sources={
            n: base.sha256_file(p)
            for n, p in (
                ("program", __file__),
                ("spatial", grid.__file__),
                ("base", base.__file__),
                ("utilities", util.__file__),
                ("common", common.__file__),
                ("inputs", grid.inputs.__file__),
                ("query", grid.mq.__file__),
            )
        },
        numpy_version=np.__version__,
        sklearn_version=sklearn.__version__,
        python_version=sys.version,
        status=(
            "exploratory follow-up of posthoc "
            "global-spatial candidate; "
            "no independent confirmation"
        ),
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

    old_selected = pd.read_csv(
        previous / "selected_parameters.csv"
    )
    selected = []

    for outer in range(5):
        for mode in (BASELINE, CANDIDATE):
            s = old_selected[
                (old_selected.outer == outer)
                & (old_selected.model == mode)
            ]
            assert len(s) == 1
            r = s.iloc[0]

            selected.append(
                dict(
                    outer=outer,
                    model=mode,
                    C=float(r.C),
                    gamma_factor=float(r.gamma_factor),
                    mean_inner_macro_f1=float(
                        r.mean_inner_macro_f1
                    ),
                    selection_source=(
                        "previous_inner_unchanged"
                    ),
                )
            )

    records = []
    done_count = 0
    started = time.time()

    total = (
        5 * 3 * len(grid.C_VALUES)
        * len(grid.GAMMAS) * len(NEW_MODES)
        + 5 * len(MODES)
    )

    print(
        f"PLAN: {total} SVM fits including resumed fits; "
        "CPU, reuse grid cache",
        flush=True,
    )

    for outer, fold in enumerate(manifest["folds"]):
        for inner, sp in enumerate(fold["inner"]):
            tr = np.asarray(sp["train"], dtype=int)
            va = np.asarray(sp["val"], dtype=int)

            scaled, _ = common.prepare(
                blocks, tr, va
            )

            for factor in grid.GAMMAS:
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

                    for mode in NEW_MODES:
                        for c in grid.C_VALUES:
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
                    len(NEW_MODES)
                    * len(grid.C_VALUES)
                )

                records.extend(current)
                done_count += len(current)

                print(
                    f"INNER {done_count}/{total}: "
                    f"outer={outer} inner={inner} "
                    f"gamma={factor:g}",
                    flush=True,
                )

        for mode in NEW_MODES:
            options = []

            for c in grid.C_VALUES:
                for factor in grid.GAMMAS:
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
                    selection_source="new_inner_control",
                )
            )

    util.save_csv(
        root / "selected_parameters.csv",
        selected,
    )
    util.save_csv(
        root / "inner_results.csv",
        records,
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
    assert len(schedule) == 5 * len(MODES)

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
                    assets_sha256=asset_sha,
                    model_sha256=base.sha256_file(
                        dest / "model.joblib"
                    ),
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

            done_count += 1

            print(
                f"OUTER {done_count}/{total}: "
                f"outer={outer} {mode} "
                f"ACC={m['accuracy']:.4f} "
                f"F1={m['macro_f1']:.4f}",
                flush=True,
            )

    make_report(root, previous, bundle)
    assert done_count == total

    base.write_json(
        root / "COMPLETE.json",
        dict(
            fingerprint=cfg["fingerprint"],
            fits=done_count,
            seconds=time.time() - started,
            status="complete",
        ),
    )

    print(
        "全部全局分区对照和配对统计完成，程序结束。",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-root",
        default="runs/global_grid_controls_v1",
    )
    args = parser.parse_args()

    bundle, blocks, previous, cache = load_inputs()

    root = Path(args.run_root)
    if not root.is_absolute():
        root = base.PROJECT / root

    root.mkdir(parents=True, exist_ok=True)

    with (root / "worker.lock").open("a") as lock:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

        evaluate(
            root, bundle, blocks, previous, cache
        )


if __name__ == "__main__":
    main()

