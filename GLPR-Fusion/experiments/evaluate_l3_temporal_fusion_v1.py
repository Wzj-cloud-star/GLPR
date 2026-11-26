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
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import train_gl_interaction_v1_1 as base
import run_quality_fusion_v2_batch as util
import local_multistage_inner_v1 as early


MODES = (
    "g4_state", "l4_motion",
    "l3_fine", "l3_coarse", "l3_shuffle",
    "concat_l3_g4", "balanced_concat_l3_g4",
    "mix_l3_g4", "mix_l3_coarse_g4", "mix_l3_shuffle_g4",
)

NEW_MODES = (
    "concat_l3_g4", "balanced_concat_l3_g4",
    "mix_l3_coarse_g4", "mix_l3_shuffle_g4",
)

BASE_BLOCKS = (
    "g4_state", "l4_motion",
    "l3_fine", "l3_coarse", "l3_shuffle",
)

C_VALUES = (0.1, 1.0, 10.0, 100.0)
GAMMA_FACTORS = (0.0625, 0.25, 1.0, 4.0)

REFERENCE = "reference_state_kernel"

PAIRS = (
    ("mix_l3_g4", "l3_fine"),
    ("mix_l3_g4", "g4_state"),
    ("mix_l3_g4", "l4_motion"),
    ("mix_l3_g4", "concat_l3_g4"),
    ("mix_l3_g4", "balanced_concat_l3_g4"),
    ("l3_fine", "l3_coarse"),
    ("l3_fine", "l3_shuffle"),
    ("l3_fine", "l4_motion"),
    ("mix_l3_g4", "mix_l3_coarse_g4"),
    ("mix_l3_g4", "mix_l3_shuffle_g4"),
    ("mix_l3_g4", REFERENCE),
)


def prepare(blocks, train, val):
    scaled, scalers = {}, {}

    for name, x in blocks.items():
        scaler = StandardScaler().fit(x[train])
        a = scaler.transform(x[train])
        b = scaler.transform(x[val])

        variance = float(a.var())
        gamma = (
            1.0 / (a.shape[1] * variance)
            if variance > 0 else 1.0
        )

        scaled[name] = (a, b, gamma)
        scalers[name] = scaler

    return scaled, scalers


def kernels(scaled, factor):
    kt, kv = {}, {}

    for name, (a, b, gamma) in scaled.items():
        kt[name] = rbf_kernel(a, a, gamma=gamma * factor)
        kv[name] = rbf_kernel(b, a, gamma=gamma * factor)

    al, bl, gl = scaled["l3_fine"]
    ag, bg, gg = scaled["g4_state"]


    a = np.concatenate([al, ag], axis=1)
    b = np.concatenate([bl, bg], axis=1)

    variance = float(a.var())
    gamma = (
        1.0 / (a.shape[1] * variance)
        if variance > 0 else 1.0
    )

    kt["concat_l3_g4"] = rbf_kernel(
        a, a, gamma=gamma * factor
    )
    kv["concat_l3_g4"] = rbf_kernel(
        b, a, gamma=gamma * factor
    )


    a = np.concatenate([
        np.sqrt(0.8 * gl) * al,
        np.sqrt(0.2 * gg) * ag,
    ], axis=1)

    b = np.concatenate([
        np.sqrt(0.8 * gl) * bl,
        np.sqrt(0.2 * gg) * bg,
    ], axis=1)

    kt["balanced_concat_l3_g4"] = rbf_kernel(
        a, a, gamma=factor
    )
    kv["balanced_concat_l3_g4"] = rbf_kernel(
        b, a, gamma=factor
    )

    for values in (kt, kv):
        for local, name in (
            ("l3_fine", "mix_l3_g4"),
            ("l3_coarse", "mix_l3_coarse_g4"),
            ("l3_shuffle", "mix_l3_shuffle_g4"),
        ):
            values[name] = (
                0.8 * values[local]
                + 0.2 * values["g4_state"]
            )

    return kt, kv


def validate_inputs(cache, inner_root, rows, data):
    cache_config = json.loads(
        (cache / "config.json").read_text(encoding="utf-8")
    )
    complete = json.loads(
        (cache / "complete.json").read_text(encoding="utf-8")
    )
    inner_config = json.loads(
        (inner_root / "config.json").read_text(encoding="utf-8")
    )
    index = json.loads(
        (cache / "cache_index.json").read_text(encoding="utf-8")
    )
    old_index = json.loads(
        (base.FEATURE_ROOT / "cache_index.json").read_text(
            encoding="utf-8"
        )
    )

    assert (inner_root / "COMPLETE.json").is_file(), (
        "Previous inner run incomplete"
    )

    assert (
        cache_config["dataset_sha256"]
        == inner_config["dataset_sha256"]
        == base.sha256_file(base.CSV_PATH)
    )

    assert (
        inner_config["fold_sha256"]
        == base.sha256_file(base.FOLD_PATH)
    )

    assert (
        inner_config["program_sha256"]
        == base.sha256_file(early.__file__)
    ), "Previous descriptor code changed"

    assert (
        inner_config["cache_index_sha256"]
        == complete["index_sha256"]
        == base.sha256_file(cache / "cache_index.json")
    )

    assert (
        cache_config["old_cache_index_sha256"]
        == base.sha256_file(
            base.FEATURE_ROOT / "cache_index.json"
        )
    )

    assert set(index) == {
        row["sample_id"] for row in rows
    }

    for row, item in zip(rows, data):
        sid = row["sample_id"]
        path = cache / (sid + ".npz")

        assert base.sha256_file(path) == index[sid], (
            "Cache changed: " + sid
        )

        with np.load(path, allow_pickle=False) as z:
            assert (
                str(z["sample_id"].item()) == sid
                and str(z["signature"].item())
                == cache_config["signature"]
            )

            assert (
                str(z["source_feature_sha256"].item())
                == old_index[sid]
            )

            assert z["local_l3_tokens"].shape == (
                len(item["l"]), 4, 256
            )

            assert np.isfinite(
                z["local_l3_tokens"]
            ).all()

    print(
        "CACHE AND PREVIOUS INNER RESULTS VERIFIED: "
        "220 samples; no extraction",
        flush=True,
    )


def make_report(root, old_reference, rows, labels, manifest):
    fresh = pd.read_csv(root / "oof_predictions.csv")
    assert len(fresh) == 220 * len(MODES)

    old = pd.read_csv(old_reference)


    a = old[
        old.model == "local_motion"
    ].sort_values("sample_index")

    b = fresh[
        fresh.model == "l4_motion"
    ].sort_values("sample_index")

    assert (
        a.sample_index.tolist()
        == b.sample_index.tolist()
        == list(range(220))
    )

    assert (
        a.sample_id.tolist()
        == b.sample_id.tolist()
        == [row["sample_id"] for row in rows]
    )

    assert np.array_equal(a.label.to_numpy(), labels)
    assert np.array_equal(b.label.to_numpy(), labels)

    assert np.array_equal(
        a.prediction.to_numpy(),
        b.prediction.to_numpy(),
    ), (
        "L4 baseline reproduction changed; "
        "inspect before interpreting gains"
    )

    ref = old[
        old.model == "state_kernel"
    ].copy().sort_values("sample_index")

    assert ref.sample_index.tolist() == list(range(220))
    assert ref.sample_id.tolist() == [
        row["sample_id"] for row in rows
    ]
    assert np.array_equal(ref.label.to_numpy(), labels)

    fold_ids = np.empty(220, dtype=int)

    for outer, fold in enumerate(manifest["folds"]):
        fold_ids[
            np.asarray(fold["test"], dtype=int)
        ] = outer

    assert np.array_equal(
        ref.outer_fold.to_numpy(dtype=int),
        fold_ids,
    )

    ref["model"] = REFERENCE

    columns = [
        "sample_index", "sample_id", "label",
        "prediction", "outer_fold", "model",
    ]

    df = pd.concat(
        [fresh[columns], ref[columns]],
        ignore_index=True,
    )

    assert not df.duplicated(
        ["model", "sample_index"]
    ).any()

    util.save_csv(
        root / "comparison_oof_predictions.csv",
        df.to_dict("records"),
    )

    predictions = {}
    summaries = {}
    confusions = {}
    metric_rows = []

    for mode in MODES + (REFERENCE,):
        sub = df[
            df.model == mode
        ].sort_values("sample_index")

        assert sub.sample_index.tolist() == list(range(220))

        assert np.array_equal(
            sub.label.to_numpy(dtype=int),
            labels,
        )

        prediction = sub.prediction.to_numpy(dtype=int)
        predictions[mode] = prediction

        metrics = base.calculate_metrics(
            labels, prediction
        )

        confusions[mode] = metrics["confusion_matrix"]
        summaries[mode] = util.fast_scores(
            labels, prediction
        )

        metric_rows.append({
            "model": mode,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "recall0": float(
                (prediction[labels == 0] == 0).mean()
            ),
            "recall1": float(
                (prediction[labels == 1] == 1).mean()
            ),
            "recall2": float(
                (prediction[labels == 2] == 2).mean()
            ),
        })

    util.save_csv(
        root / "aggregate_results.csv", metric_rows
    )

    base.write_json(
        root / "confusion_matrices.json", confusions
    )

    rng = np.random.default_rng(20261110)
    groups = [
        np.flatnonzero(labels == k)
        for k in range(3)
    ]

    samples = {
        mode: [] for mode in predictions
    }

    for _ in range(2000):
        indices = np.concatenate([
            rng.choice(
                group, len(group), replace=True
            )
            for group in groups
        ])

        for mode, prediction in predictions.items():
            samples[mode].append(
                util.fast_scores(
                    labels[indices],
                    prediction[indices],
                )
            )

    intervals = []

    for model_a, model_b in PAIRS:
        point = (
            summaries[model_a]
            - summaries[model_b]
        )

        difference = (
            np.asarray(samples[model_a])
            - np.asarray(samples[model_b])
        )

        for j, metric in enumerate(
            ("accuracy", "macro_f1")
        ):
            low, high = np.percentile(
                difference[:, j], [2.5, 97.5]
            )

            intervals.append({
                "comparison": f"{model_a} - {model_b}",
                "metric": metric,
                "difference": point[j],
                "ci95_low": low,
                "ci95_high": high,
            })

    util.save_csv(
        root / "paired_bootstrap.csv", intervals
    )

    selected = pd.read_csv(
        root / "selected_parameters.csv"
    )

    text = "\n".join([
        "L3_TEMPORAL_FUSION_OUTER_REPORT_BEGIN",
        f"Run: {root}",
        (
            "DEVELOPMENT OOF: same previously inspected "
            "patients/folds; not independent confirmation."
        ),
        (
            "Primary candidate fixed before this evaluation: "
            "mix_l3_g4, with 80% local and 20% global kernel weights."
        ),
        (
            "Existing six models reuse their saved inner-selected "
            "C/gamma; four new controls use inner selection only."
        ),
        (
            "Weighted concatenation uses the same 80/20 "
            "normalized distances as the kernel-mixture candidate."
        ),
        (
            "L4 motion baseline exactly reproduces previous "
            "local_motion patient predictions."
        ),
        (
            "reference_state_kernel is imported from the "
            "previous OOF file, not retrained."
        ),
        "\nSELECTED PARAMETERS:",
        selected.to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}",
        ),
        "\nPOOLED OOF RESULTS:",
        pd.DataFrame(metric_rows).to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}",
        ),
        "\nDESCRIPTIVE PAIRED BOOTSTRAP:",
        pd.DataFrame(intervals).to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}",
        ),
        (
            "Intervals condition on fitted OOF predictions; "
            "they exclude retraining/search uncertainty "
            "and multiplicity correction."
        ),
        "\nPRIMARY CONFUSION MATRIX:",
        str(confusions["mix_l3_g4"]),
        "L3_TEMPORAL_FUSION_OUTER_REPORT_END",
    ])

    (root / "report.txt").write_text(
        text, encoding="utf-8"
    )

    print("\n" + text, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    args = parser.parse_args()

    root = Path(args.run_root)

    if not root.is_absolute():
        root = base.PROJECT / root

    cache = (
        base.PROJECT / "dataset/local_multistage_v1"
    )

    inner_root = (
        base.PROJECT / "runs/local_multistage_inner_v1"
    )

    reference = (
        base.PROJECT
        / "runs/region_motion_outer_v2_batch1"
        / "oof_predictions.csv"
    )

    assert reference.is_file(), (
        "Previous OOF reference missing"
    )

    rows, labels, data, manifest = base.load_assets()
    util.audit(rows, labels, data, manifest)

    validate_inputs(
        cache, inner_root, rows, data
    )

    config = {
        "version": "l3_temporal_fusion_outer_v1",
        "models": MODES,
        "new_controls": NEW_MODES,
        "primary_candidate": "mix_l3_g4",
        "kernel_weights": [0.8, 0.2],
        "C_values": C_VALUES,
        "gamma_factors": GAMMA_FACTORS,
        "dataset_sha256": base.sha256_file(base.CSV_PATH),
        "fold_sha256": base.sha256_file(base.FOLD_PATH),
        "cache_index_sha256": base.sha256_file(
            cache / "cache_index.json"
        ),
        "previous_inner_config_sha256": base.sha256_file(
            inner_root / "config.json"
        ),
        "previous_selection_sha256": base.sha256_file(
            inner_root / "selected_inner_results.csv"
        ),
        "previous_oof_sha256": base.sha256_file(reference),
        "source_hashes": {
            "program": base.sha256_file(__file__),
            "base": base.sha256_file(base.__file__),
            "utilities": base.sha256_file(util.__file__),
            "features": base.sha256_file(early.__file__),
        },
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "python_version": sys.version,
        "status": (
            "development OOF; primary candidate chosen "
            "from previous inner results"
        ),
    }

    config["fingerprint"] = base.config_hash(config)

    root.mkdir(parents=True, exist_ok=True)

    with (root / "worker.lock").open("a") as lock:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

        config_path = root / "config.json"

        if config_path.is_file():
            previous_config = json.loads(
                config_path.read_text(encoding="utf-8")
            )

            assert (
                previous_config["fingerprint"]
                == config["fingerprint"]
            ), "Resume mismatch; choose a NEW run-root"

        else:
            assert not [
                p for p in root.iterdir()
                if p.name != "worker.lock"
            ], "Unconfigured nonempty run-root"

            base.write_json(config_path, config)

            for name, module in (
                ("program", None),
                ("base", base),
                ("utilities", util),
                ("features", early),
            ):
                shutil.copyfile(
                    __file__
                    if module is None
                    else module.__file__,
                    root / f"source_{name}.py",
                )

        all_blocks = early.build_blocks(
            data, cache
        )

        blocks = {
            name: all_blocks[name]
            for name in BASE_BLOCKS
        }

        assert all(
            np.isfinite(values).all()
            for values in blocks.values()
        )

        old = pd.read_csv(
            inner_root / "selected_inner_results.csv"
        )

        selected = []


        for outer in range(5):
            for mode in MODES:
                if mode in NEW_MODES:
                    continue

                sub = old[
                    (old.outer == outer)
                    & (old.model == mode)
                ]

                assert len(sub) == 1
                row = sub.iloc[0]

                assert float(row.C) in C_VALUES
                assert float(row.gamma_factor) in GAMMA_FACTORS

                selected.append({
                    "outer": outer,
                    "model": mode,
                    "C": float(row.C),
                    "gamma_factor": float(row.gamma_factor),
                    "mean_inner_macro_f1": float(
                        row.mean_inner_macro_f1
                    ),
                    "selection_source": "previous_inner",
                })

        records = []
        oof = []
        fold_rows = []

        total = (
            5 * 3
            * len(GAMMA_FACTORS)
            * len(C_VALUES)
            * len(NEW_MODES)
            + 5 * len(MODES)
        )

        completed = 0
        started = time.time()

        print(
            "OUTPUT:", root,
            "PLAN:", total,
            "fits; CPU only; reuse feature cache",
            flush=True,
        )

        for outer, fold in enumerate(manifest["folds"]):
            for inner, split in enumerate(fold["inner"]):
                train = np.asarray(
                    split["train"], dtype=int
                )

                val = np.asarray(
                    split["val"], dtype=int
                )

                scaled, _ = prepare(
                    blocks, train, val
                )

                for factor in GAMMA_FACTORS:
                    done = (
                        root / "inner"
                        / f"outer_{outer}"
                        / f"inner_{inner}"
                        / f"gamma_{factor:g}"
                        / "results.json"
                    )

                    if done.is_file():
                        current = json.loads(
                            done.read_text(encoding="utf-8")
                        )["results"]

                        assert len(current) == (
                            len(NEW_MODES) * len(C_VALUES)
                        )

                    else:
                        kernel_train, kernel_val = kernels(
                            scaled, factor
                        )

                        current = []

                        for mode in NEW_MODES:
                            for c in C_VALUES:
                                model = SVC(
                                    C=c,
                                    kernel="precomputed",
                                ).fit(
                                    kernel_train[mode],
                                    labels[train],
                                )

                                prediction = model.predict(
                                    kernel_val[mode]
                                )

                                current.append({
                                    "outer": outer,
                                    "inner": inner,
                                    "model": mode,
                                    "C": c,
                                    "gamma_factor": factor,
                                    "macro_f1": float(
                                        f1_score(
                                            labels[val],
                                            prediction,
                                            average="macro",
                                            zero_division=0,
                                        )
                                    ),
                                })

                        base.write_json(
                            done, {"results": current}
                        )

                    records.extend(current)
                    completed += len(current)

                    print(
                        f"PROGRESS {completed}/{total}: "
                        f"inner outer={outer} inner={inner} "
                        f"gamma={factor:g}",
                        flush=True,
                    )

            for mode in NEW_MODES:
                options = []

                for factor in GAMMA_FACTORS:
                    for c in C_VALUES:
                        matching = [
                            record
                            for record in records
                            if record["outer"] == outer
                            and record["model"] == mode
                            and record["C"] == c
                            and record["gamma_factor"] == factor
                        ]

                        assert len(matching) == 3

                        score = float(np.mean([
                            record["macro_f1"]
                            for record in matching
                        ]))

                        options.append(
                            (score, c, factor)
                        )

                score, c, factor = sorted(
                    options,
                    key=lambda x: (-x[0], x[1], x[2]),
                )[0]

                selected.append({
                    "outer": outer,
                    "model": mode,
                    "C": c,
                    "gamma_factor": factor,
                    "mean_inner_macro_f1": score,
                    "selection_source": "new_inner",
                })

            util.save_csv(
                root / "selected_parameters.csv",
                selected,
            )

        util.save_csv(
            root / "new_control_inner_results.csv",
            records,
        )

        schedule = {
            (row["outer"], row["model"]): row
            for row in selected
        }

        assert len(schedule) == 50

        print(
            "PARAMETERS FROZEN. "
            "START OUTER DEVELOPMENT EVALUATION",
            flush=True,
        )

        for outer, fold in enumerate(manifest["folds"]):
            train = np.asarray(
                fold["trainval"], dtype=int
            )

            test = np.asarray(
                fold["test"], dtype=int
            )

            scaled, scalers = prepare(
                blocks, train, test
            )

            folder = root / f"outer_{outer}"
            folder.mkdir(parents=True, exist_ok=True)

            assets = folder / "feature_assets.joblib"

            if not assets.is_file():
                temporary = assets.with_suffix(".tmp")

                joblib.dump(
                    {
                        "scalers": scalers,
                        "scaled_train": {
                            name: value[0]
                            for name, value in scaled.items()
                        },
                        "base_gammas": {
                            name: value[2]
                            for name, value in scaled.items()
                        },
                        "train_indices": train.tolist(),
                        "config": config,
                    },
                    temporary,
                    compress=3,
                )

                temporary.replace(assets)

            by_factor = {}

            for mode in MODES:
                chosen = schedule[(outer, mode)]
                c = float(chosen["C"])
                factor = float(chosen["gamma_factor"])

                destination = folder / mode
                done = destination / "result.json"

                if done.is_file():
                    result = json.loads(
                        done.read_text(encoding="utf-8")
                    )

                else:
                    destination.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                    if factor not in by_factor:
                        by_factor[factor] = kernels(
                            scaled, factor
                        )

                    kernel_train, kernel_test = (
                        by_factor[factor]
                    )

                    model = SVC(
                        C=c,
                        kernel="precomputed",
                    ).fit(
                        kernel_train[mode],
                        labels[train],
                    )

                    prediction = model.predict(
                        kernel_test[mode]
                    ).astype(int)

                    predictions = [
                        {
                            "sample_index": int(i),
                            "sample_id": data[i]["sample_id"],
                            "label": int(labels[i]),
                            "prediction": int(p),
                            "outer_fold": outer,
                            "model": mode,
                        }
                        for i, p in zip(test, prediction)
                    ]

                    result = {
                        "outer": outer,
                        "model": mode,
                        "C": c,
                        "gamma_factor": factor,
                        "metrics": base.calculate_metrics(
                            labels[test], prediction
                        ),
                        "predictions": predictions,
                    }

                    joblib.dump(
                        {
                            "model": model,
                            "mode": mode,
                            "C": c,
                            "gamma_factor": factor,
                            "assets_file": str(assets),
                            "config": config,
                        },
                        destination / "model.joblib",
                        compress=3,
                    )

                    base.write_json(done, result)

                assert [
                    row["sample_index"]
                    for row in result["predictions"]
                ] == test.tolist()

                assert all(
                    row["sample_id"]
                    == data[row["sample_index"]]["sample_id"]
                    and row["label"]
                    == int(labels[row["sample_index"]])
                    for row in result["predictions"]
                )

                oof.extend(result["predictions"])
                metrics = result["metrics"]

                fold_rows.append({
                    "outer": outer,
                    "model": mode,
                    "C": c,
                    "gamma_factor": factor,
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                })

                util.save_csv(
                    root / "oof_predictions.csv", oof
                )

                util.save_csv(
                    root / "outer_fold_results.csv",
                    fold_rows,
                )

                completed += 1

                print(
                    f"PROGRESS {completed}/{total}: "
                    f"outer={outer} {mode} "
                    f"ACC={metrics['accuracy']:.4f} "
                    f"F1={metrics['macro_f1']:.4f}",
                    flush=True,
                )

        make_report(
            root, reference, rows, labels, manifest
        )

        base.write_json(
            root / "COMPLETE.json",
            {
                "fits": completed,
                "seconds": time.time() - started,
                "status": "complete",
            },
        )

        print(
            "全部外层开发评估完成。",
            flush=True,
        )


if __name__ == "__main__":
    main()

