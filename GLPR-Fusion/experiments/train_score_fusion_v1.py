
from pathlib import Path
import fcntl
import shutil
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import SVC

import train_weighted_kernel_fusion_v1 as w
import train_pose_motion_mkl_v1 as pose

ROOT = Path.cwd()
SOURCE = ROOT/"runs/weighted_kernel_fusion_v1_e196e924a504"
POSE_SOURCE = ROOT/"runs/pose_motion_mkl_v1_884e662fbee1"

CAL = "calibrated_video"
PSVM = "pose_probability_svm"
TREE = "pose_extra_trees"
VS = "score_video_pose_svm"
VT = "score_video_pose_trees"
VB = "score_video_both_pose_models"

NEW = (VS, VT, VB)
ALL = (w.MIXED, CAL, PSVM, TREE)+NEW

CS = (.1, 1., 10., 100.)
GAMMAS = (.0625, .25, 1., 4.)

FORESTS = (
    (8, "sqrt"), (8, .5),
    (4, "sqrt"), (4, .5),
    (2, "sqrt"), (2, .5),
)

N_TREES = 256
N_JOBS = 4
WEIGHTS = (.05, .1, .2, .3, .4, .5)


def svm_specs():
    return [(g, c) for g in GAMMAS for c in CS]


def fusion_specs():
    return [
        ("hard_video", 0.),
        ("linear", 0.),
    ] + [
        (kind, alpha)
        for kind in ("linear", "log")
        for alpha in WEIGHTS
    ]


def probability(model, x):
    result = np.zeros((len(x), 3))
    result[:, model.classes_.astype(int)] = model.predict_proba(x)
    return result


def forest(spec, seed):
    leaf, features = spec
    return ExtraTreesClassifier(
        n_estimators=N_TREES,
        min_samples_leaf=leaf,
        max_features=features,
        random_state=seed,
        n_jobs=N_JOBS,
    )


def blend_prediction(hard, video, auxiliary, kind, alpha):
    if kind == "hard_video":
        return np.asarray(hard, int)

    if kind == "linear":
        score = (1-alpha)*video+alpha*auxiliary
    else:
        score = (
            (1-alpha)*np.log(np.clip(video, 1e-8, 1.))
            + alpha*np.log(np.clip(auxiliary, 1e-8, 1.))
        )

    return np.argmax(score, axis=1).astype(int)


def choose(options):
    return min(
        options,
        key=lambda z: tuple(
            -round(float(v), 12) for v in z[0]
        )+(z[1],),
    )


def select(records, mode):
    svm_options, tree_options = [], []

    for i, _ in enumerate(svm_specs()):
        value = np.mean([
            w.scores(
                r["y"], r["svm"][i].argmax(1)
            )[:2]
            for r in records
        ], axis=0)
        svm_options.append((value, i))

    for i, _ in enumerate(FORESTS):
        value = np.mean([
            w.scores(
                r["y"], r["tree"][i].argmax(1)
            )[:2]
            for r in records
        ], axis=0)
        tree_options.append((value, i))

    _, si = choose(svm_options)
    _, ti = choose(tree_options)

    options = []

    for i, (kind, alpha) in enumerate(fusion_specs()):
        values = []

        for r in records:
            if mode == VS:
                extra = r["svm"][si]
            elif mode == VT:
                extra = r["tree"][ti]
            else:
                extra = (
                    r["svm"][si]+r["tree"][ti]
                )/2

            p = blend_prediction(
                r["hard"], r["video"],
                extra, kind, alpha,
            )
            values.append(w.scores(r["y"], p)[:2])

        options.append((
            np.mean(values, axis=0), i
        ))

    value, i = choose(options)
    kind, alpha = fusion_specs()[i]

    g, c = svm_specs()[si]
    leaf, mf = FORESTS[ti]

    return dict(
        model=mode,
        fusion=kind,
        pose_weight=alpha,
        pose_gamma=g,
        pose_C=c,
        tree_min_leaf=leaf,
        tree_max_features=mf,
        mean_inner_accuracy=float(value[0]),
        mean_inner_macro_f1=float(value[1]),
    )


def train_inner(
    blocks, features, y, tr, va,
    settings, seed, label
):
    video = w.prepare(blocks, tr, va)
    kt, kv = pose.base_kernel(video, settings)

    model = SVC(
        C=settings["C"],
        kernel="precomputed",
        probability=True,
        random_state=seed,
    ).fit(kt, y[tr])

    record = dict(
        y=y[va],
        hard=model.predict(kv).astype(int),
        video=probability(model, kv),
        svm=[],
        tree=[],
    )

    assets = pose.prepare_pose(features, tr, va)
    dt, dv = assets["distances"]["all"]

    for i, (g, c) in enumerate(svm_specs()):
        model = SVC(
            C=c,
            kernel="precomputed",
            probability=True,
            random_state=seed,
        ).fit(np.exp(-g*dt), y[tr])

        record["svm"].append(
            probability(model, np.exp(-g*dv))
        )

        if (i+1) % 4 == 0:
            print(
                f"  {label}: pose SVM "
                f"{i+1}/{len(svm_specs())}",
                flush=True,
            )

    a, b = assets["data"]["all"]

    for i, spec in enumerate(FORESTS):
        model = forest(spec, seed).fit(a, y[tr])
        record["tree"].append(probability(model, b))

        print(
            f"  {label}: ExtraTrees "
            f"{i+1}/{len(FORESTS)}",
            flush=True,
        )

    return record


def predictions_from_components(
    hard, vp, sp, tp, selections
):
    result = {
        w.MIXED: hard,
        CAL: vp.argmax(1),
        PSVM: sp.argmax(1),
        TREE: tp.argmax(1),
    }

    for mode in NEW:
        s = selections[mode]

        if mode == VS:
            extra = sp
        elif mode == VT:
            extra = tp
        else:
            extra = (sp+tp)/2

        result[mode] = blend_prediction(
            hard, vp, extra,
            s["fusion"], s["pose_weight"],
        )

    return result


def train_outer(
    blocks, features, y, tr, te,
    settings, selections, seed
):
    video = w.prepare(blocks, tr, te)
    kt, kv = pose.base_kernel(video, settings)

    vm = SVC(
        C=settings["C"],
        kernel="precomputed",
        probability=True,
        random_state=seed,
    ).fit(kt, y[tr])

    assets = pose.prepare_pose(features, tr, te)
    s = selections[VS]
    g, c = s["pose_gamma"], s["pose_C"]
    dt, dv = assets["distances"]["all"]

    sm = SVC(
        C=c,
        kernel="precomputed",
        probability=True,
        random_state=seed,
    ).fit(np.exp(-g*dt), y[tr])

    tm = forest(
        (
            s["tree_min_leaf"],
            s["tree_max_features"],
        ),
        seed,
    ).fit(assets["data"]["all"][0], y[tr])

    hard = vm.predict(kv).astype(int)
    vp = probability(vm, kv)
    sp = probability(sm, np.exp(-g*dv))
    tp = probability(
        tm, assets["data"]["all"][1]
    )

    predictions = predictions_from_components(
        hard, vp, sp, tp, selections
    )

    bundle = dict(
        video_model=vm,
        pose_model=sm,
        tree_model=tm,
        settings=settings,
        selections=selections,
        video=dict(
            scalers=video["scalers"],
            energy=video["energy"],
            native=video["native"],
            training={
                n: pair[0]
                for n, pair in video["data"].items()
            },
        ),
        pose=dict(
            scaler=assets["scalers"]["all"],
            median=assets["medians"]["all"],
            energy=assets["energy"]["all"],
            training=assets["data"]["all"][0],
        ),
        training_indices=tr.tolist(),
    )

    return predictions, bundle


def predict_saved(bundle, blocks, features):
    video = bundle["video"]
    p = bundle["pose"]
    distances = {}

    for n, training in video["training"].items():
        x = video["scalers"][n].transform(blocks[n])
        distances[n] = (
            np.maximum(
                w.euclidean_distances(
                    x, training, squared=True
                ),
                0.,
            )/video["energy"][n],
        )

    kernel = pose.base_kernel(
        dict(
            distances=distances,
            native=video["native"],
        ),
        bundle["settings"],
    )[0]

    x = np.where(
        np.isfinite(features["all"]),
        features["all"],
        p["median"],
    )
    x = p["scaler"].transform(x)

    gamma = bundle["selections"][VS]["pose_gamma"]

    pk = np.exp(
        -gamma*np.maximum(
            w.euclidean_distances(
                x, p["training"], squared=True
            ),
            0.,
        )/p["energy"]
    )

    hard = bundle["video_model"].predict(
        kernel
    ).astype(int)

    vp = probability(bundle["video_model"], kernel)
    sp = probability(bundle["pose_model"], pk)
    tp = probability(bundle["tree_model"], x)

    return predictions_from_components(
        hard, vp, sp, tp, bundle["selections"]
    )


def report(
    root, y, repeats, predictions, selections
):
    metrics, changes = [], []

    for mode in ALL:
        for rep in repeats:
            r = rep["repeat"]
            p = predictions[mode][r]
            ss = w.scores(y, p)

            metrics.append(dict(
                model=mode,
                repeat=r,
                seed=rep["seed"],
                correct=int((p == y).sum()),
                accuracy=float(ss[0]),
                macro_f1=float(ss[1]),
                balanced_accuracy=float(ss[2]),
                **{
                    "recall"+str(k): float(
                        (p[y == k] == k).mean()
                    )
                    for k in range(3)
                },
            ))

    frame = pd.DataFrame(metrics)

    summary = [
        dict(
            model=mode,
            **{
                metric+"_"+stat: float(
                    getattr(
                        frame[
                            frame.model == mode
                        ][metric],
                        stat,
                    )()
                )
                for metric in (
                    "accuracy", "macro_f1",
                    "balanced_accuracy"
                )
                for stat in ("mean", "std")
            },
        )
        for mode in ALL
    ]

    for mode in (CAL,)+NEW:
        for r in range(3):
            a = predictions[mode][r] == y
            b = predictions[w.MIXED][r] == y

            changes.append(dict(
                model=mode,
                repeat=r,
                corrected=int((a & ~b).sum()),
                newly_wrong=int((~a & b).sum()),
                net=int(a.sum()-b.sum()),
            ))

    for name, value in (
        ("repeat_metrics.csv", metrics),
        ("summary.csv", summary),
        ("paired_changes.csv", changes),
    ):
        w.save(root/name, value)

    def show(value):
        return pd.DataFrame(value).to_string(
            index=False,
            float_format=lambda v: f"{v:.5f}",
        )

    text = "\n".join([
        "SCORE_FUSION_REPORT_BEGIN",
        f"Run: {root}",
        (
            "Performance experiment: video mixed-kernel "
            "SVM, pose SVM, and pose ExtraTrees; "
            "existing features only."
        ),
        (
            "SVM probabilities use internal training-data "
            "calibration. Calibrated-video accuracy is "
            "reported separately from hard SVM predictions."
        ),
        (
            "Pose classifiers selected by their own inner "
            "accuracy; fusion then selects linear/log "
            "probability pooling and pose weight by inner "
            "accuracy, macro-F1 breaking ties."
        ),
        (
            "Three-source pooling gives equal shares to "
            "the two pose classifiers within the selected "
            "total pose weight. Hard-video fallback is included."
        ),
        (
            "Training-only feature imputation/scaling; "
            "all settings frozen before outer evaluation. "
            "Same 220 subjects in three repeated "
            "nested partitions."
        ),
        "\nPER-REPEAT OOF:",
        show(metrics),
        "\nMEAN AND SPLIT SD:",
        show(summary),
        "\nCHANGES AGAINST THE VIDEO MODEL:",
        show(changes),
        "\nSELECTED SETTINGS:",
        show(selections),
        "Exploratory development results.",
        "SCORE_FUSION_REPORT_END",
    ])

    (root/"report.txt").write_text(
        text, encoding="utf-8"
    )
    print("\n"+text, flush=True)


def main():
    rows, y, blocks, repeats, _ = w.load_data()

    with np.load(
        POSE_SOURCE/"pose_features.npz",
        allow_pickle=False,
    ) as z:
        order = {
            str(s): i
            for i, s in enumerate(z["sample_id"])
        }
        features = dict(
            all=z["all"][
                [
                    order[row["sample_id"]]
                    for row in rows
                ]
            ].astype(float)
        )

    previous = pd.read_csv(
        SOURCE/"selected_parameters.csv"
    )

    cfg = dict(
        version="score_fusion_v1",
        source=w.sha(__file__),
        implementation=w.sha(w.__file__),
        pose_implementation=w.sha(pose.__file__),
        dataset=w.sha(
            ROOT/"metadata/dataset_v1.csv"
        ),
        splits=w.hash_config(repeats),
        features={
            n: w.hashlib.sha256(
                np.ascontiguousarray(x).tobytes()
            ).hexdigest()
            for n, x in {
                **blocks,
                "pose": features["all"],
            }.items()
        },
        previous=w.sha(
            SOURCE/"selected_parameters.csv"
        ),
        svm=svm_specs(),
        forests=FORESTS,
        n_trees=N_TREES,
        fusion=fusion_specs(),
        sklearn=w.sklearn.__version__,
    )

    cfg["fingerprint"] = w.hash_config(cfg)

    root = ROOT/"runs"/(
        "score_fusion_v1_"
        + cfg["fingerprint"][:12]
    )
    root.mkdir(parents=True, exist_ok=True)

    with (root/"worker.lock").open("a") as lock:
        try:
            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
        except BlockingIOError:
            raise SystemExit(
                "这个训练任务已经运行，请勿重复启动。"
            )

        print("RUN:", root, flush=True)

        if (root/"COMPLETE.json").is_file():
            print(
                (root/"report.txt").read_text(
                    encoding="utf-8"
                ),
                flush=True,
            )
            return

        w.write(root/"config.json", cfg)
        shutil.copyfile(
            __file__, root/"source_program.py"
        )

        selected = []
        count = 0
        started = time.time()

        inner_fits = (
            1+len(svm_specs())+len(FORESTS)
        )
        total = inner_fits*45+45

        print(
            f"PLAN: {total} classifier fits including "
            "resumed fits; SVM calibration adds "
            "internal fits; CPU; foreground",
            flush=True,
        )

        for rep in repeats:
            r = rep["repeat"]

            for outer, fold in enumerate(rep["folds"]):
                settings = pose.foundation(
                    previous, r, outer
                )
                records = []

                for inner, split in enumerate(fold["inner"]):
                    dest = root/(
                        f"repeat_{r}/inner/"
                        f"outer_{outer}/"
                        f"inner_{inner}.joblib"
                    )

                    if dest.is_file():
                        record = joblib.load(dest)
                    else:
                        record = train_inner(
                            blocks,
                            features,
                            y,
                            np.asarray(split["train"], int),
                            np.asarray(split["val"], int),
                            settings,
                            rep["seed"]+100*outer+inner,
                            (
                                f"repeat={r+1}/3 "
                                f"outer={outer} inner={inner}"
                            ),
                        )

                        dest.parent.mkdir(
                            parents=True,
                            exist_ok=True,
                        )
                        w.dump(record, dest)

                    records.append(record)
                    count += inner_fits

                    print(
                        f"INNER {count}/{total} "
                        f"repeat={r+1}/3 outer={outer} "
                        f"inner={inner} "
                        f"elapsed="
                        f"{(time.time()-started)/60:.1f}min",
                        flush=True,
                    )

                selected.extend(
                    dict(
                        repeat=r,
                        outer=outer,
                        **select(records, mode),
                    )
                    for mode in NEW
                )

        w.save(
            root/"selected_parameters.csv",
            selected,
        )
        w.write(
            root/"SELECTION_FROZEN.json",
            dict(selected=selected),
        )

        schedule = {
            (
                s["repeat"],
                s["outer"],
                s["model"],
            ): s
            for s in selected
        }

        print(
            "PARAMETERS FROZEN. START OUTER EVALUATION",
            flush=True,
        )

        predictions = {
            mode: np.full((3, len(y)), -1, int)
            for mode in ALL
        }
        oof = []

        for rep in repeats:
            r = rep["repeat"]
            fold_ids = np.empty(len(y), int)

            for outer, fold in enumerate(rep["folds"]):
                fold_ids[
                    np.asarray(fold["test"], int)
                ] = outer

            for outer, fold in enumerate(rep["folds"]):
                tr = np.asarray(fold["trainval"], int)
                te = np.asarray(fold["test"], int)

                folder = root/(
                    f"repeat_{r}/outer_{outer}"
                )
                folder.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                dest = folder/"predictions.json"

                choices = {
                    mode: schedule[r, outer, mode]
                    for mode in NEW
                }

                if dest.is_file():
                    result = {
                        mode: np.asarray(p, int)
                        for mode, p in w.read(dest)[
                            "predictions"
                        ].items()
                    }
                else:
                    print(
                        f"OUTER TRAIN repeat={r+1}/3 "
                        f"outer={outer}: video SVM, "
                        "pose SVM, ExtraTrees",
                        flush=True,
                    )

                    result, bundle = train_outer(
                        blocks,
                        features,
                        y,
                        tr,
                        te,
                        pose.foundation(previous, r, outer),
                        choices,
                        rep["seed"]+100*outer+99,
                    )

                    w.dump(
                        bundle,
                        folder/"models.joblib",
                    )
                    w.write(
                        dest,
                        dict(
                            predictions={
                                mode: p.tolist()
                                for mode, p in result.items()
                            },
                            test_indices=te.tolist(),
                        ),
                    )

                count += 3

                for mode in ALL:
                    p = result[mode]
                    predictions[mode][r, te] = p
                    ss = w.scores(y[te], p)

                    print(
                        f"OUTER {count}/{total} "
                        f"repeat={r+1}/3 outer={outer} "
                        f"{mode} ACC={ss[0]:.4f} "
                        f"F1={ss[1]:.4f}",
                        flush=True,
                    )

            for mode in ALL:
                oof.extend(
                    dict(
                        repeat=r,
                        seed=rep["seed"],
                        outer_fold=int(fold_ids[i]),
                        model=mode,
                        sample_index=i,
                        sample_id=rows[i]["sample_id"],
                        label=int(y[i]),
                        prediction=int(
                            predictions[mode][r, i]
                        ),
                    )
                    for i in range(len(y))
                )

            w.save(
                root/"oof_predictions.csv", oof
            )

        report(
            root, y, repeats, predictions, selected
        )
        w.write(
            root/"COMPLETE.json",
            dict(
                fits=count,
                seconds=time.time()-started,
            ),
        )

        print(
            "预测分数融合与骨架树模型训练全部完成，程序结束。",
            flush=True,
        )


if __name__ == "__main__":
    main()


