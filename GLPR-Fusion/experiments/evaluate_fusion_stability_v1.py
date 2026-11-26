from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import shutil
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

import check_global_grid_controls_v1 as prior

grid = prior.grid
base, util, common = prior.base, prior.util, prior.common
BASE, FULL = prior.BASELINE, prior.CANDIDATE
MODES = (BASE, FULL)
SEEDS = (11001, 11002, 11003)
METRICS = ("accuracy", "macro_f1", "balanced_accuracy")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_inputs():
    bundle, blocks, _, cache = prior.load_inputs()
    previous = base.PROJECT / "runs/global_grid_controls_v1"
    assert (previous / "COMPLETE.json").is_file(), "Previous controls incomplete"
    cfg = read_json(previous / "config.json")

    for name, module in (
        ("program", prior), ("spatial", grid), ("base", base),
        ("utilities", util), ("common", common),
        ("inputs", grid.inputs), ("query", grid.mq),
    ):
        assert cfg["sources"][name] == base.sha256_file(module.__file__), name

    assert cfg["dataset_sha256"] == base.sha256_file(base.CSV_PATH)
    assert cfg["fold_sha256"] == base.sha256_file(base.FOLD_PATH)
    assert cfg["cache_index_sha256"] == base.sha256_file(cache / "cache_index.json")

    blocks = {n: blocks[n] for n in ("old", "global", "global_contrast")}
    rows, y, *_ = bundle

    assert len(rows) == len(y) == 220
    assert len({r["sample_id"] for r in rows}) == 220
    assert all(len(x) == 220 and np.isfinite(x).all() for x in blocks.values())

    print("VERIFIED: 220 unique patient IDs; reuse existing features; CPU", flush=True)
    return bundle, blocks, previous, cache


def partition(folds):
    return tuple(sorted(tuple(sorted(f["test"])) for f in folds))


def make_splits(y, old_manifest):
    repeats, used = [], {partition(old_manifest["folds"])}
    indices = np.arange(len(y))

    for repeat, seed in enumerate(SEEDS):
        folds = []
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)

        for outer, (tr, te) in enumerate(cv.split(indices, y)):
            inner = []
            icv = StratifiedKFold(
                3, shuffle=True, random_state=seed + 100 + outer
            )

            for a, b in icv.split(tr, y[tr]):
                train, val = tr[a], tr[b]
                assert not set(train) & set(val)
                assert set(train) | set(val) == set(tr)
                assert not (set(train) | set(val)) & set(te)
                assert set(y[train]) == set(y[val]) == {0, 1, 2}
                inner.append(dict(train=train.tolist(), val=val.tolist()))

            assert not set(tr) & set(te)
            assert set(tr) | set(te) == set(indices)
            folds.append(dict(
                trainval=tr.tolist(), test=te.tolist(), inner=inner
            ))

        assert sorted(i for f in folds for i in f["test"]) == indices.tolist()
        key = partition(folds)
        assert key not in used, "Repeated or original partition encountered"
        used.add(key)
        repeats.append(dict(repeat=repeat, seed=seed, folds=folds))

    return repeats


def kernels(scaled, factor):
    a, b = common.matrix(scaled, ("old", "global"), factor)
    g, gv = common.matrix(
        scaled, ("global_contrast",), factor * grid.ETA
    )
    return {BASE: a, FULL: a * g}, {BASE: b, FULL: b * gv}


def report(root, bundle, repeats, previous):
    rows, y, old_manifest, *_ = bundle
    frame = pd.read_csv(root / "oof_predictions.csv")

    assert len(frame) == len(SEEDS) * len(MODES) * 220
    assert not frame.duplicated(["repeat", "model", "sample_index"]).any()

    predictions = {m: [] for m in MODES}
    metrics, differences, matrices = [], [], {}

    for rep in repeats:
        r, seed = rep["repeat"], rep["seed"]
        folds = np.empty(220, int)

        for outer, f in enumerate(rep["folds"]):
            folds[np.asarray(f["test"], int)] = outer

        scores = {}
        for m in MODES:
            sub = frame[frame["repeat"] == r]
            assert (sub.seed == seed).all()
            p = prior.predictions(sub, m, rows, y, folds)
            predictions[m].append(p)
            scores[m] = util.fast_scores(y, p)
            metrics.append(dict(
                repeat=r, seed=seed, model=m,
                correct=int((p == y).sum()),
                **dict(zip(METRICS, scores[m])),
                **{
                    "recall" + str(k): float((p[y == k] == k).mean())
                    for k in range(3)
                },
            ))
            matrices[f"repeat_{r}/{m}"] = (
                base.calculate_metrics(y, p)["confusion_matrix"]
            )

        a = predictions[FULL][-1] == y
        b = predictions[BASE][-1] == y
        gained = int((a & ~b).sum())
        lost = int((~a & b).sum())

        differences.append(dict(
            repeat=r, seed=seed, corrected=gained,
            newly_wrong=lost, net=gained-lost,
            **dict(zip(METRICS, scores[FULL] - scores[BASE])),
        ))

    predictions = {m: np.stack(v) for m, v in predictions.items()}
    table = pd.DataFrame(metrics)
    delta = pd.DataFrame(differences)

    summary = []
    for m in MODES:
        values = table[table.model == m]
        summary.append(dict(
            model=m,
            **{
                f"{metric}_{kind}": float(
                    getattr(values[metric], kind)()
                )
                for metric in METRICS
                for kind in ("mean", "std")
            },
        ))


    groups = [np.flatnonzero(y == k) for k in range(3)]
    rng, samples = np.random.default_rng(20261110), []

    print(
        "BOOTSTRAP: 2000 patient resamples; same patients across all repeats",
        flush=True,
    )
    for _ in range(2000):
        ix = np.concatenate([
            rng.choice(g, len(g), replace=True) for g in groups
        ])
        samples.append(np.mean([
            util.fast_scores(y[ix], predictions[FULL][r, ix])
            - util.fast_scores(y[ix], predictions[BASE][r, ix])
            for r in range(len(SEEDS))
        ], axis=0))

    intervals = []
    for j, metric in enumerate(METRICS):
        lo, hi = np.percentile(
            np.asarray(samples)[:, j], [2.5, 97.5]
        )
        intervals.append(dict(
            metric=metric,
            mean_difference=float(delta[metric].mean()),
            ci95_low=lo, ci95_high=hi,
            positive_repeats=int((delta[metric] > 0).sum()),
            tied_repeats=int((delta[metric] == 0).sum()),
            negative_repeats=int((delta[metric] < 0).sum()),
        ))


    old = pd.read_csv(previous / "oof_predictions.csv")
    old_folds = np.empty(220, int)
    for outer, f in enumerate(old_manifest["folds"]):
        old_folds[np.asarray(f["test"], int)] = outer

    historical = []
    for m in MODES:
        p = prior.predictions(old, m, rows, y, old_folds)
        historical.append(dict(
            model=m, correct=int((p == y).sum()),
            **dict(zip(METRICS, util.fast_scores(y, p))),
        ))

    patients = []
    for i, row in enumerate(rows):
        a = int((predictions[FULL][:, i] == y[i]).sum())
        b = int((predictions[BASE][:, i] == y[i]).sum())
        patients.append(dict(
            sample_index=i, sample_id=row["sample_id"],
            label=int(y[i]), candidate_correct_repeats=a,
            baseline_correct_repeats=b, net=a-b,
        ))

    for name, values in (
        ("repeat_metrics.csv", metrics),
        ("paired_repeat_changes.csv", differences),
        ("summary.csv", summary),
        ("paired_patient_bootstrap.csv", intervals),
        ("patient_repeat_changes.csv", patients),
        ("historical_reference.csv", historical),
    ):
        util.save_csv(root / name, values)

    base.write_json(root / "confusion_matrices.json", matrices)

    show = lambda x: pd.DataFrame(x).to_string(
        index=False, float_format=lambda v: f"{v:.5f}"
    )
    text = "\n".join([
        "FUSION_STABILITY_REPORT_BEGIN",
        f"Run: {root}",
        "EXPLORATORY STABILITY CHECK: architectures were developed using these same patients.",
        "Three predeclared new patient partitions; five outer folds and three inner folds each.",
        "Each repeat contains 220 unique patients. Repeated predictions are not 660 independent patients.",
        "Only two fixed models; original descriptors, 0.25 added distance and hyperparameter grid unchanged.",
        "All selections frozen before any new outer evaluation. Original split excluded from repeat means.",
        "\nHISTORICAL ORIGINAL SPLIT (reference only):",
        show(historical),
        "\nPER-REPEAT OOF:",
        show(metrics),
        "\nCANDIDATE - BASELINE BY REPEAT:",
        show(differences),
        "\nMEAN AND SPLIT SD:",
        show(summary),
        "SD describes three split repetitions; they are not independent datasets.",
        "\nMEAN DIFFERENCE AND DESCRIPTIVE PATIENT BOOTSTRAP:",
        show(intervals),
        "The same sampled patient indices are used across repeats and models.",
        "Intervals condition on fitted predictions; exclude retraining/search uncertainty and multiplicity correction.",
        "New partitions of the same 220 patients do not provide independent confirmation.",
        "FUSION_STABILITY_REPORT_END",
    ])
    (root / "report.txt").write_text(text, encoding="utf-8")
    print("\n" + text, flush=True)


def evaluate(root, bundle, blocks, previous, cache):
    rows, y, old_manifest, *_ = bundle
    repeats = make_splits(y, old_manifest)

    cfg = dict(
        version="fusion_stability_v1",
        models=MODES, seeds=SEEDS,
        outer_folds=5, inner_folds=3,
        C_values=grid.C_VALUES,
        gamma_factors=grid.GAMMAS, eta=grid.ETA,
        dataset_sha256=base.sha256_file(base.CSV_PATH),
        original_fold_sha256=base.sha256_file(base.FOLD_PATH),
        cache_index_sha256=base.sha256_file(cache / "cache_index.json"),
        previous_files={
            n: base.sha256_file(previous / n)
            for n in ("config.json", "COMPLETE.json", "oof_predictions.csv")
        },
        sources={
            n: base.sha256_file(p)
            for n, p in (
                ("program", __file__),
                ("prior", prior.__file__),
                ("grid", grid.__file__),
                ("base", base.__file__),
                ("utilities", util.__file__),
                ("common", common.__file__),
                ("inputs", grid.inputs.__file__),
                ("query", grid.mq.__file__),
            )
        },
        feature_sha256={
            n: hashlib.sha256(
                np.ascontiguousarray(x).tobytes()
            ).hexdigest()
            for n, x in blocks.items()
        },
        feature_shapes={n: list(x.shape) for n, x in blocks.items()},
        splits_sha256=base.config_hash(repeats),
        sklearn_version=sklearn.__version__,
        numpy_version=np.__version__,
        python_version=sys.version,
        status="exploratory split sensitivity",
    )
    cfg["fingerprint"] = base.config_hash(cfg)

    cp = root / "config.json"
    if cp.is_file():
        assert (
            read_json(cp)["fingerprint"] == cfg["fingerprint"]
        ), "Resume mismatch; choose a new run-root"
    else:
        assert not [
            p for p in root.iterdir() if p.name != "worker.lock"
        ]
        base.write_json(cp, cfg)
        shutil.copyfile(__file__, root / "source_program.py")

    split_file = root / "new_splits.json"
    if split_file.is_file():
        assert (
            base.config_hash(read_json(split_file))
            == cfg["splits_sha256"]
        ), "Saved splits changed"
    else:
        base.write_json(split_file, repeats)

    util.save_csv(root / "patient_order.csv", [
        dict(
            sample_index=i,
            sample_id=r["sample_id"],
            label=int(y[i]),
        )
        for i, r in enumerate(rows)
    ])

    total = len(SEEDS) * 5 * (
        3 * len(grid.C_VALUES) * len(grid.GAMMAS) * len(MODES)
        + len(MODES)
    )
    records, selected, count, started = [], [], 0, time.time()
    print(
        f"PLAN: {total} SVM fits including resumed fits; CPU; foreground",
        flush=True,
    )


    for rep in repeats:
        r, seed = rep["repeat"], rep["seed"]

        for outer, fold in enumerate(rep["folds"]):
            for inner, sp in enumerate(fold["inner"]):
                tr = np.asarray(sp["train"], int)
                va = np.asarray(sp["val"], int)
                scaled, _ = common.prepare(blocks, tr, va)

                for factor in grid.GAMMAS:
                    done = root / (
                        f"repeat_{r}/inner/outer_{outer}/"
                        f"inner_{inner}/gamma_{factor:g}.json"
                    )
                    if done.is_file():
                        pack = read_json(done)
                        assert pack["fingerprint"] == cfg["fingerprint"]
                        current = pack["results"]
                    else:
                        kt, kv = kernels(scaled, factor)
                        current = []

                        for m in MODES:
                            for c in grid.C_VALUES:
                                p = SVC(
                                    C=c, kernel="precomputed"
                                ).fit(
                                    kt[m], y[tr]
                                ).predict(kv[m]).astype(int)

                                current.append(dict(
                                    repeat=r, seed=seed,
                                    outer=outer, inner=inner,
                                    model=m, C=c,
                                    gamma_factor=factor,
                                    macro_f1=float(f1_score(
                                        y[va], p,
                                        average="macro",
                                        zero_division=0,
                                    )),
                                ))

                        base.write_json(done, dict(
                            fingerprint=cfg["fingerprint"],
                            results=current,
                        ))

                    assert len(current) == len(MODES) * len(grid.C_VALUES)
                    records.extend(current)
                    count += len(current)

                    print(
                        f"INNER {count}/{total}: repeat={r+1}/3 "
                        f"outer={outer} inner={inner} gamma={factor:g}",
                        flush=True,
                    )

            for m in MODES:
                options = []
                for c in grid.C_VALUES:
                    for factor in grid.GAMMAS:
                        values = [
                            v["macro_f1"] for v in records
                            if v["repeat"] == r
                            and v["outer"] == outer
                            and v["model"] == m
                            and v["C"] == c
                            and v["gamma_factor"] == factor
                        ]
                        assert len(values) == 3
                        options.append((
                            float(np.mean(values)), c, factor
                        ))

                score, c, factor = sorted(
                    options, key=lambda v: (-v[0], v[1], v[2])
                )[0]
                selected.append(dict(
                    repeat=r, seed=seed, outer=outer,
                    model=m, C=c, gamma_factor=factor,
                    mean_inner_macro_f1=score,
                ))

    util.save_csv(root / "inner_results.csv", records)
    util.save_csv(root / "selected_parameters.csv", selected)
    base.write_json(root / "SELECTION_FROZEN.json", dict(
        fingerprint=cfg["fingerprint"], selected=selected
    ))

    schedule = {
        (v["repeat"], v["outer"], v["model"]): v
        for v in selected
    }
    assert len(schedule) == len(SEEDS) * 5 * len(MODES)
    print(
        "ALL PARAMETERS FROZEN. START OUTER DEVELOPMENT EVALUATION",
        flush=True,
    )

    oof, fold_results = [], []

    for rep in repeats:
        r, seed = rep["repeat"], rep["seed"]

        for outer, fold in enumerate(rep["folds"]):
            tr = np.asarray(fold["trainval"], int)
            te = np.asarray(fold["test"], int)
            scaled, scalers = common.prepare(blocks, tr, te)

            folder = root / f"repeat_{r}/outer_{outer}"
            folder.mkdir(parents=True, exist_ok=True)
            asset = folder / "feature_assets.joblib"

            if not asset.is_file():
                joblib.dump(dict(
                    scalers=scalers,
                    scaled_train={
                        n: v[0] for n, v in scaled.items()
                    },
                    train_indices=tr.tolist(),
                    config=cfg,
                ), asset.with_suffix(".tmp"), compress=3)
                asset.with_suffix(".tmp").replace(asset)

            asset_sha = base.sha256_file(asset)
            by_factor = {}

            for m in MODES:
                selection = schedule[(r, outer, m)]
                c = float(selection["C"])
                factor = float(selection["gamma_factor"])

                dest = folder / m
                dest.mkdir(parents=True, exist_ok=True)
                done = dest / "result.json"

                if done.is_file():
                    result = read_json(done)
                    assert result["fingerprint"] == cfg["fingerprint"]
                    assert result["assets_sha256"] == asset_sha
                    assert result["model_sha256"] == base.sha256_file(
                        dest / "model.joblib"
                    )
                else:
                    if factor not in by_factor:
                        by_factor[factor] = kernels(scaled, factor)
                    kt, kv = by_factor[factor]

                    model = SVC(
                        C=c, kernel="precomputed"
                    ).fit(kt[m], y[tr])
                    p = model.predict(kv[m]).astype(int)

                    tmp = dest / "model.joblib.tmp"
                    joblib.dump(dict(
                        model=model, mode=m,
                        C=c, gamma_factor=factor,
                        assets_file=str(asset),
                        assets_sha256=asset_sha,
                        config=cfg,
                    ), tmp, compress=3)
                    tmp.replace(dest / "model.joblib")

                    result = dict(
                        fingerprint=cfg["fingerprint"],
                        assets_sha256=asset_sha,
                        model_sha256=base.sha256_file(
                            dest / "model.joblib"
                        ),
                        C=c, gamma_factor=factor,
                        metrics=base.calculate_metrics(y[te], p),
                        predictions=[
                            dict(
                                repeat=r, seed=seed,
                                sample_index=int(i),
                                sample_id=rows[i]["sample_id"],
                                label=int(y[i]),
                                prediction=int(v),
                                outer_fold=outer,
                                model=m,
                            )
                            for i, v in zip(te, p)
                        ],
                    )
                    base.write_json(done, result)

                assert result["C"] == c
                assert result["gamma_factor"] == factor
                assert [
                    v["sample_index"]
                    for v in result["predictions"]
                ] == te.tolist()

                oof.extend(result["predictions"])
                s = result["metrics"]
                fold_results.append(dict(
                    repeat=r, seed=seed, outer=outer,
                    model=m, accuracy=s["accuracy"],
                    macro_f1=s["macro_f1"],
                ))

                util.save_csv(root / "oof_predictions.csv", oof)
                util.save_csv(
                    root / "outer_fold_results.csv", fold_results
                )
                count += 1

                print(
                    f"OUTER {count}/{total}: repeat={r+1}/3 "
                    f"outer={outer} {m} "
                    f"ACC={s['accuracy']:.4f} "
                    f"F1={s['macro_f1']:.4f}",
                    flush=True,
                )

    report(root, bundle, repeats, previous)
    assert count == total

    base.write_json(root / "COMPLETE.json", dict(
        fingerprint=cfg["fingerprint"],
        fits=count,
        seconds=time.time()-started,
        status="complete",
    ))
    print(
        "三组新划分的融合稳定性评估全部完成，程序结束。",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-root", default="runs/fusion_stability_3x5_v1"
    )
    args = parser.parse_args()

    bundle, blocks, previous, cache = load_inputs()
    root = Path(args.run_root)
    if not root.is_absolute():
        root = base.PROJECT / root
    root.mkdir(parents=True, exist_ok=True)

    with (root / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(
                lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB
            )
        except BlockingIOError:
            raise SystemExit(
                "这个结果目录已有程序运行，请查看正在运行的终端。"
            )
        evaluate(root, bundle, blocks, previous, cache)


if __name__ == "__main__":
    main()


