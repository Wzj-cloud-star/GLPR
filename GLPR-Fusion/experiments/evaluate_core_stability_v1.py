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
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC

import evaluate_fusion_stability_v1 as stability
import local_multistage_inner_v1 as early

prior, grid = stability.prior, stability.grid
base, util, common = stability.base, stability.util, stability.common
BASE = stability.BASE
NEW = ("global_state_only", "local_motion_only", "concat_local_state")
MODES = (BASE,) + NEW
METRICS = stability.METRICS


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def feature_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def load_inputs():
    bundle, original, _, cache = stability.load_inputs()
    rows, y, old_manifest, _, _, _, _, local, _ = bundle
    previous = base.PROJECT / "runs/fusion_stability_3x5_v1"
    cfg = read_json(previous / "config.json")

    assert (
        read_json(previous / "COMPLETE.json")["fingerprint"]
        == cfg["fingerprint"]
    )

    for name, module in (
        ("program", stability), ("prior", prior),
        ("grid", grid), ("base", base),
        ("utilities", util), ("common", common),
        ("inputs", grid.inputs), ("query", grid.mq),
    ):
        assert (
            cfg["sources"][name] == base.sha256_file(module.__file__)
        ), "Previous source changed: " + name

    assert cfg["dataset_sha256"] == base.sha256_file(base.CSV_PATH)
    assert cfg["original_fold_sha256"] == base.sha256_file(base.FOLD_PATH)
    assert cfg["cache_index_sha256"] == base.sha256_file(
        cache / "cache_index.json"
    )
    assert cfg["sklearn_version"] == sklearn.__version__
    assert cfg["numpy_version"] == np.__version__
    assert cfg["C_values"] == list(grid.C_VALUES)
    assert cfg["gamma_factors"] == list(grid.GAMMAS)

    for name, x in original.items():
        assert (
            cfg["feature_sha256"][name] == feature_hash(x)
        ), "Previous features changed: " + name

    repeats = read_json(previous / "new_splits.json")
    assert base.config_hash(repeats) == cfg["splits_sha256"]
    assert repeats == stability.make_splits(y, old_manifest)

    blocks = {n: original[n] for n in ("old", "global")}
    values = []

    for i, row in enumerate(rows):
        sid = row["sample_id"]
        with np.load(local / (sid + ".npz"), allow_pickle=False) as z:
            x = z["local_l3_tokens"].copy()

        np.testing.assert_allclose(
            early.motion_descriptor(x, sid),
            blocks["old"][i],
            rtol=1e-12,
            atol=1e-12,
        )
        values.append(early.pooled_state(x))

    blocks["local_state"] = np.stack(values)
    assert all(
        len(x) == 220 and np.isfinite(x).all()
        for x in blocks.values()
    )

    print(
        "VERIFIED: exact previous three partitions; no new sampling or CNN extraction",
        flush=True,
    )
    print(
        "FEATURES:",
        {n: list(x.shape) for n, x in blocks.items()},
        flush=True,
    )
    return bundle, blocks, repeats, previous, cache


def kernels(scaled, factor):
    a, b = common.matrix(scaled, ("old", "global"), factor)
    kt, kv = {BASE: a}, {BASE: b}

    kt[NEW[0]], kv[NEW[0]] = common.matrix(
        scaled, ("global",), factor
    )
    kt[NEW[1]], kv[NEW[1]] = common.matrix(
        scaled, ("old",), factor
    )



    original = np.concatenate(
        [scaled[n][0] for n in ("old", "global")], axis=1
    )
    gamma = factor / (
        original.shape[1] * float(original.var())
    )
    old_energy = float(
        scaled["old"][0].var(axis=0).sum()
    )

    x, v = scaled["local_state"]
    new_energy = float(x.var(axis=0).sum())
    assert gamma > 0 and old_energy > 0 and new_energy > 0

    adjusted = gamma * old_energy / new_energy
    g, gv = scaled["global"]

    kt[NEW[2]] = (
        rbf_kernel(x, x, gamma=adjusted)
        * rbf_kernel(g, g, gamma=gamma)
    )
    kv[NEW[2]] = (
        rbf_kernel(v, x, gamma=adjusted)
        * rbf_kernel(gv, g, gamma=gamma)
    )
    return kt, kv


def report(root, bundle, repeats, previous):
    rows, y, *_ = bundle
    frame = pd.read_csv(root / "oof_predictions.csv")
    old = pd.read_csv(previous / "oof_predictions.csv")

    assert len(frame) == len(repeats) * len(MODES) * 220
    assert not frame.duplicated(
        ["repeat", "model", "sample_index"]
    ).any()

    pp = {m: [] for m in MODES}
    metrics, changes, class_changes = [], [], []
    matrices, checks = {}, []

    for rep in repeats:
        r, seed = rep["repeat"], rep["seed"]
        folds = np.empty(220, int)

        for outer, fold in enumerate(rep["folds"]):
            folds[np.asarray(fold["test"], int)] = outer

        sub = frame[frame["repeat"] == r]
        assert (sub.seed == seed).all()
        scores = {}

        for m in MODES:
            p = prior.predictions(sub, m, rows, y, folds)
            pp[m].append(p)
            scores[m] = util.fast_scores(y, p)

            metrics.append(dict(
                repeat=r, seed=seed, model=m,
                correct=int((p == y).sum()),
                **dict(zip(METRICS, scores[m])),
                **{
                    "recall" + str(k): float(
                        (p[y == k] == k).mean()
                    )
                    for k in range(3)
                },
            ))
            matrices[f"repeat_{r}/{m}"] = (
                base.calculate_metrics(y, p)["confusion_matrix"]
            )

        reference = prior.predictions(
            old[old["repeat"] == r],
            BASE, rows, y, folds,
        )
        np.testing.assert_array_equal(
            pp[BASE][-1],
            reference,
            err_msg="Baseline patient predictions changed",
        )
        checks.append(dict(
            repeat=r, seed=seed, patients=220,
            mismatched=0,
            correct=int((reference == y).sum()),
        ))

        a = pp[BASE][-1] == y

        for m in NEW:
            b = pp[m][-1] == y
            gained = int((a & ~b).sum())
            lost = int((~a & b).sum())

            changes.append(dict(
                repeat=r, seed=seed,
                comparison=BASE + " - " + m,
                corrected=gained,
                newly_wrong=lost,
                net=gained-lost,
                **dict(zip(
                    METRICS, scores[BASE] - scores[m]
                )),
            ))

            for k in range(3):
                mask = y == k
                class_changes.append(dict(
                    repeat=r,
                    comparison=BASE + " - " + m,
                    label=k,
                    corrected=int((mask & a & ~b).sum()),
                    newly_wrong=int((mask & ~a & b).sum()),
                    net=int(a[mask].sum()-b[mask].sum()),
                ))

    pp = {m: np.stack(v) for m, v in pp.items()}
    table = pd.DataFrame(metrics)
    delta = pd.DataFrame(changes)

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

    rng = np.random.default_rng(20261110)
    groups = [np.flatnonzero(y == k) for k in range(3)]
    samples = {m: [] for m in MODES}

    print(
        "BOOTSTRAP: 2000 paired patient resamples shared across all repeats",
        flush=True,
    )

    for _ in range(2000):
        ix = np.concatenate([
            rng.choice(g, len(g), replace=True)
            for g in groups
        ])
        for m in MODES:
            samples[m].append(np.mean([
                util.fast_scores(y[ix], p[ix])
                for p in pp[m]
            ], axis=0))

    intervals = []
    for m in NEW:
        comparison = BASE + " - " + m
        differences = (
            np.asarray(samples[BASE])
            - np.asarray(samples[m])
        )
        dd = delta[delta.comparison == comparison]

        for j, metric in enumerate(METRICS):
            lo, hi = np.percentile(
                differences[:, j], [2.5, 97.5]
            )
            intervals.append(dict(
                comparison=comparison,
                metric=metric,
                mean_difference=float(dd[metric].mean()),
                ci95_low=lo,
                ci95_high=hi,
                positive_repeats=int((dd[metric] > 0).sum()),
                tied_repeats=int((dd[metric] == 0).sum()),
                negative_repeats=int((dd[metric] < 0).sum()),
            ))

    for name, values in (
        ("repeat_metrics.csv", metrics),
        ("summary.csv", summary),
        ("paired_repeat_changes.csv", changes),
        ("paired_patient_bootstrap.csv", intervals),
        ("class_changes.csv", class_changes),
        ("reference_replay_checks.csv", checks),
    ):
        util.save_csv(root / name, values)

    base.write_json(root / "confusion_matrices.json", matrices)

    show = lambda x: pd.DataFrame(x).to_string(
        index=False, float_format=lambda v: f"{v:.5f}"
    )
    text = "\n".join([
        "CORE_STABILITY_REPORT_BEGIN",
        f"Run: {root}",
        "EXPLORATORY: exact three previous partitions, same 220 patients; no independent confirmation.",
        "Main fusion is concat_l3_g4; the additional regional branch is absent from this study.",
        "global_state_only uses global L4; local_motion_only uses local L3 temporal differences.",
        "concat_local_state replaces local differences with pooled local L3 CNN features.",
        "Replacement distance energy is matched to the original local contribution using training patients only.",
        "CNN features remain temporal; state does not mean removing all video motion information.",
        "Baseline parameters reused unchanged. Three controls select C/gamma using inner folds only.",
        "\nBASELINE PATIENT REPLAY CHECK:",
        show(checks),
        "\nPER-REPEAT OOF:",
        show(metrics),
        "\nMAIN FUSION - CONTROL BY REPEAT:",
        show(changes),
        "\nMEAN AND SPLIT SD:",
        show(summary),
        "\nMEAN DIFFERENCES AND DESCRIPTIVE PATIENT BOOTSTRAP:",
        show(intervals),
        "The same patient indices are sampled across all repeats and models; repeated predictions are not independent patients.",
        "Intervals condition on fitted predictions; exclude retraining/search uncertainty and multiplicity correction.",
        "CORE_STABILITY_REPORT_END",
    ])

    (root / "report.txt").write_text(text, encoding="utf-8")
    print("\n" + text, flush=True)


def evaluate(root, bundle, blocks, repeats, previous, cache):
    rows, y, *_ = bundle

    cfg = dict(
        version="core_stability_v1",
        models=MODES,
        new_controls=NEW,
        C_values=grid.C_VALUES,
        gamma_factors=grid.GAMMAS,
        dataset_sha256=base.sha256_file(base.CSV_PATH),
        original_fold_sha256=base.sha256_file(base.FOLD_PATH),
        cache_index_sha256=base.sha256_file(
            cache / "cache_index.json"
        ),
        previous_files={
            n: base.sha256_file(previous / n)
            for n in (
                "config.json", "COMPLETE.json",
                "new_splits.json", "selected_parameters.csv",
                "oof_predictions.csv",
            )
        },
        sources={
            n: base.sha256_file(p)
            for n, p in (
                ("program", __file__),
                ("stability", stability.__file__),
                ("early", early.__file__),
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
            n: feature_hash(x) for n, x in blocks.items()
        },
        feature_shapes={
            n: list(x.shape) for n, x in blocks.items()
        },
        splits_sha256=base.config_hash(repeats),
        replacement_rule="gamma_original*sum_var_original_local/sum_var_state; training only",
        sklearn_version=sklearn.__version__,
        numpy_version=np.__version__,
        python_version=sys.version,
        status="exploratory core ablation across previous three partitions",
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

    sp = root / "reference_splits.json"
    if sp.is_file():
        assert (
            base.config_hash(read_json(sp))
            == cfg["splits_sha256"]
        ), "Saved splits changed"
    else:
        shutil.copyfile(previous / "new_splits.json", sp)

    old = pd.read_csv(previous / "selected_parameters.csv")
    records, selected, count, started = [], [], 0, time.time()

    total = len(repeats) * 5 * (
        3 * len(grid.C_VALUES) * len(grid.GAMMAS) * len(NEW)
        + len(MODES)
    )
    print(
        f"PLAN: {total} SVM fits including resumed fits; CPU; foreground",
        flush=True,
    )

    for rep in repeats:
        r, seed = rep["repeat"], rep["seed"]

        for outer, fold in enumerate(rep["folds"]):
            previous_selection = old[
                (old["repeat"] == r)
                & (old.outer == outer)
                & (old.model == BASE)
            ]
            assert len(previous_selection) == 1
            v = previous_selection.iloc[0]

            selected.append(dict(
                repeat=r, seed=seed, outer=outer,
                model=BASE, C=float(v.C),
                gamma_factor=float(v.gamma_factor),
                mean_inner_macro_f1=float(v.mean_inner_macro_f1),
                source="previous_inner_unchanged",
            ))

            for inner, split in enumerate(fold["inner"]):
                tr = np.asarray(split["train"], int)
                va = np.asarray(split["val"], int)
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

                        for m in NEW:
                            for c in grid.C_VALUES:
                                p = SVC(
                                    C=c, kernel="precomputed"
                                ).fit(
                                    kt[m], y[tr]
                                ).predict(kv[m])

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

                    assert len(current) == len(NEW) * len(grid.C_VALUES)
                    records.extend(current)
                    count += len(current)

                    print(
                        f"INNER {count}/{total}: repeat={r+1}/3 "
                        f"outer={outer} inner={inner} gamma={factor:g}",
                        flush=True,
                    )

            for m in NEW:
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
                    source="new_inner_control",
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
    assert len(schedule) == len(repeats) * 5 * len(MODES)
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
        "三组划分的核心融合与时间差分消融全部完成，程序结束。",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-root", default="runs/core_stability_3x5_v1"
    )
    args = parser.parse_args()

    bundle, blocks, repeats, previous, cache = load_inputs()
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
        evaluate(root, bundle, blocks, repeats, previous, cache)


if __name__ == "__main__":
    main()


