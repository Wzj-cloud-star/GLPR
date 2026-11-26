
from pathlib import Path
import fcntl
import shutil
import time

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

import train_weighted_kernel_fusion_v1 as w
import train_score_fusion_v1 as score

ROOT = Path.cwd()
SOURCE = None

STRENGTHS = (.03, .1, .3, 1.)
HEADS = tuple(
    "residual_score_r"+str(v).replace(".", "p")
    for v in STRENGTHS
)

ENSEMBLE = "residual_score_ensemble"
NEW = HEADS+(ENSEMBLE,)
ALL = (w.MIXED, score.VB)+NEW


def find_source():
    if SOURCE is not None:
        return Path(SOURCE)

    paths = [
        p for p in (ROOT/"runs").glob("score_fusion_v1_*")
        if (p/"COMPLETE.json").is_file()
        and (p/"repeat_0/outer_0/models.joblib").is_file()
    ]

    if not paths:
        raise FileNotFoundError(
            "没有找到已完成的 train_score_fusion_v1.py 结果目录。"
        )

    return max(
        paths,
        key=lambda p: (
            p/"COMPLETE.json"
        ).stat().st_mtime_ns,
    )


def prior_probability(hard, vp, sp, tp, selection):
    kind = selection["fusion"]
    alpha = selection["pose_weight"]

    if kind == "hard_video":
        p = vp.copy()
        rows = np.arange(len(p))
        top = p.argmax(1)

        old_hard = p[rows, hard].copy()
        old_top = p[rows, top].copy()

        p[rows, hard] = old_top
        p[rows, top] = old_hard
        p[rows, hard] += 1e-9

    elif kind == "linear":
        p = (1-alpha)*vp+alpha*(sp+tp)/2

    else:
        p = softmax(
            (1-alpha)*np.log(
                np.clip(vp, 1e-8, 1.)
            )
            + alpha*np.log(
                np.clip((sp+tp)/2, 1e-8, 1.)
            ),
            axis=1,
        )

    p = np.clip(p, 1e-8, 1.)
    return p/p.sum(axis=1, keepdims=True)


def meta_features(prior, vp, sp, tp):
    def logcenter(p):
        value = np.log(np.clip(p, 1e-8, 1.))
        return value-value.mean(axis=1, keepdims=True)

    def entropy(p):
        return -(
            p*np.log(np.clip(p, 1e-8, 1.))
        ).sum(axis=1, keepdims=True)

    reference = logcenter(prior)

    return np.concatenate([
        prior,
        logcenter(vp)-reference,
        logcenter(sp)-reference,
        logcenter(tp)-reference,
        entropy(vp),
        entropy(sp),
        entropy(tp),
    ], axis=1)


def objective(flat, x, offset, y, strength):
    weights = flat.reshape(x.shape[1], 3)
    logits = offset+x@weights

    loss = np.mean(
        logsumexp(logits, axis=1)
        - logits[np.arange(len(y)), y]
    )
    loss += .5*strength*np.sum(weights**2)

    error = softmax(logits, axis=1)
    error[np.arange(len(y)), y] -= 1.

    gradient = (
        x.T@error/len(y)+strength*weights
    )

    return float(loss), gradient.ravel()


def fit_head(features, prior, y, strength):
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), .05)

    x = np.column_stack([
        np.ones(len(features)),
        np.clip((features-mean)/scale, -5., 5.),
    ])

    offset = np.log(
        np.clip(prior, 1e-8, 1.)
    )

    result = minimize(
        objective,
        np.zeros(x.shape[1]*3),
        args=(x, offset, y, strength),
        method="L-BFGS-B",
        jac=True,
        options=dict(
            maxiter=200,
            ftol=1e-10,
            gtol=1e-7,
        ),
    )

    return dict(
        weights=result.x.reshape(x.shape[1], 3),
        mean=mean,
        scale=scale,
        strength=strength,
        iterations=int(result.nit),
        loss=float(result.fun),
        optimizer_success=bool(result.success),
    )


def head_probability(head, features, prior):
    x = np.column_stack([
        np.ones(len(features)),
        np.clip(
            (features-head["mean"])/head["scale"],
            -5., 5.,
        ),
    ])

    return softmax(
        np.log(np.clip(prior, 1e-8, 1.))
        + x@head["weights"],
        axis=1,
    )


def component_probabilities(
    bundle, blocks, pose_features
):
    video = bundle["video"]
    pose = bundle["pose"]
    distances = {}

    for name, training in video["training"].items():
        x = video["scalers"][name].transform(
            blocks[name]
        )
        distances[name] = (
            np.maximum(
                w.euclidean_distances(
                    x, training, squared=True
                ),
                0.,
            )/video["energy"][name],
        )

    kernel = score.pose.base_kernel(
        dict(
            distances=distances,
            native=video["native"],
        ),
        bundle["settings"],
    )[0]

    x = np.where(
        np.isfinite(pose_features),
        pose_features,
        pose["median"],
    )
    x = pose["scaler"].transform(x)

    gamma = bundle["selections"][score.VS]["pose_gamma"]

    pk = np.exp(
        -gamma*np.maximum(
            w.euclidean_distances(
                x, pose["training"], squared=True
            ),
            0.,
        )/pose["energy"]
    )

    hard = bundle["video_model"].predict(
        kernel
    ).astype(int)

    return (
        hard,
        score.probability(
            bundle["video_model"], kernel
        ),
        score.probability(
            bundle["pose_model"], pk
        ),
        score.probability(
            bundle["tree_model"], x
        ),
    )


def training_features(
    source, configuration, bundle, r, outer
):
    selection = bundle["selections"][score.VB]

    si = next(
        i for i, (g, c) in enumerate(configuration["svm"])
        if float(g) == selection["pose_gamma"]
        and float(c) == selection["pose_C"]
    )

    ti = next(
        i for i, (leaf, mf) in enumerate(
            configuration["forests"]
        )
        if int(leaf) == selection["tree_min_leaf"]
        and mf == selection["tree_max_features"]
    )

    xx, pp, yy = [], [], []

    for inner in range(3):
        path = source/(
            f"repeat_{r}/inner/"
            f"outer_{outer}/inner_{inner}.joblib"
        )
        record = joblib.load(path)

        vp = record["video"]
        sp = record["svm"][si]
        tp = record["tree"][ti]

        prior = prior_probability(
            record["hard"], vp, sp, tp, selection
        )

        xx.append(meta_features(prior, vp, sp, tp))
        pp.append(prior)
        yy.append(record["y"])

    return (
        np.concatenate(xx),
        np.concatenate(pp),
        np.concatenate(yy).astype(int),
    )


def predict_saved(bundle, blocks, pose_features):
    original = joblib.load(
        bundle["source_models_file"]
    )

    hard, vp, sp, tp = component_probabilities(
        original, blocks, pose_features
    )

    prior = prior_probability(
        hard, vp, sp, tp,
        original["selections"][score.VB],
    )

    features = meta_features(prior, vp, sp, tp)

    probabilities = {
        mode: head_probability(
            head, features, prior
        )
        for mode, head in bundle["heads"].items()
    }

    probabilities[ENSEMBLE] = (
        prior
        + probabilities[HEADS[1]]
        + probabilities[HEADS[2]]
    )/3

    return {
        w.MIXED: hard,
        score.VB: prior.argmax(1),
        **{
            mode: p.argmax(1)
            for mode, p in probabilities.items()
        },
    }


def report(root, y, repeats, predictions):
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
                    "accuracy",
                    "macro_f1",
                    "balanced_accuracy",
                )
                for stat in ("mean", "std")
            },
        )
        for mode in ALL
    ]

    for mode in NEW:
        for r in range(3):
            a = predictions[mode][r] == y
            b = predictions[score.VB][r] == y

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
        "RESIDUAL_SCORE_REPORT_BEGIN",
        f"Run: {root}",
        (
            "Performance training: a small regularized "
            "residual score layer fitted to previous "
            "inner held-out predictions."
        ),
        (
            "Previous score-fusion probabilities act as "
            "the logit offset. Existing video/pose "
            "classifiers are reused."
        ),
        (
            "Hard-video branches use a label-free score "
            "permutation preserving their original "
            "predicted class; these scores are not "
            "claimed calibrated."
        ),
        (
            "Four regularization strengths and the fixed "
            "ensemble rule declared before outer evaluation; "
            "no outer labels select settings."
        ),
        (
            "Ensemble averages the original score fusion "
            "and residual heads with strengths 0.1 and 0.3."
        ),
        (
            "No new video extraction or CNN training. "
            "Same 220 subjects and previous three "
            "nested partitions."
        ),
        "\nPER-REPEAT OOF:",
        show(metrics),
        "\nMEAN AND SPLIT SD:",
        show(summary),
        "\nCHANGES AGAINST PREVIOUS SCORE FUSION:",
        show(changes),
        "Exploratory development results.",
        "RESIDUAL_SCORE_REPORT_END",
    ])

    (root/"report.txt").write_text(
        text, encoding="utf-8"
    )
    print("\n"+text, flush=True)


def main():
    rows, y, blocks, repeats, _ = w.load_data()
    source = find_source()
    configuration = w.read(source/"config.json")

    with np.load(
        score.POSE_SOURCE/"pose_features.npz",
        allow_pickle=False,
    ) as z:
        order = {
            str(s): i
            for i, s in enumerate(z["sample_id"])
        }
        pose_features = z["all"][
            [
                order[row["sample_id"]]
                for row in rows
            ]
        ].astype(float)

    cfg = dict(
        version="residual_score_fusion_v1",
        source=w.sha(__file__),
        previous_config=w.sha(
            source/"config.json"
        ),
        previous_selection=w.sha(
            source/"selected_parameters.csv"
        ),
        previous_source=str(source),
        dataset=w.sha(
            ROOT/"metadata/dataset_v1.csv"
        ),
        splits=w.hash_config(repeats),
        strengths=STRENGTHS,
        features={
            name: w.hashlib.sha256(
                np.ascontiguousarray(x).tobytes()
            ).hexdigest()
            for name, x in {
                **blocks,
                "pose": pose_features,
            }.items()
        },
        implementation=w.sha(score.__file__),
        ensemble=(
            "equal average of prior and heads 0.1/0.3"
        ),
    )

    cfg["fingerprint"] = w.hash_config(cfg)

    root = ROOT/"runs"/(
        "residual_score_fusion_v1_"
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

        print("REUSE:", source, flush=True)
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

        started = time.time()
        count = 0

        predictions = {
            mode: np.full((3, len(y)), -1, int)
            for mode in ALL
        }
        oof = []

        print(
            "PLAN: 60 small score-layer fits; "
            "CPU; foreground; reuse previous classifiers",
            flush=True,
        )

        for rep in repeats:
            r = rep["repeat"]
            fold_ids = np.empty(len(y), int)

            for outer, fold in enumerate(rep["folds"]):
                fold_ids[
                    np.asarray(fold["test"], int)
                ] = outer

            for outer, fold in enumerate(rep["folds"]):
                te = np.asarray(fold["test"], int)

                source_file = source/(
                    f"repeat_{r}/outer_{outer}/"
                    "models.joblib"
                )
                original = joblib.load(source_file)

                folder = root/(
                    f"repeat_{r}/outer_{outer}"
                )
                folder.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                path = folder/"heads.joblib"

                if path.is_file():
                    bundle = joblib.load(path)
                else:
                    x, prior, target = training_features(
                        source,
                        configuration,
                        original,
                        r,
                        outer,
                    )

                    heads = {}

                    for mode, strength in zip(
                        HEADS, STRENGTHS
                    ):
                        print(
                            f"TRAIN repeat={r+1}/3 "
                            f"outer={outer} {mode}",
                            flush=True,
                        )

                        head = fit_head(
                            x, prior, target, strength
                        )
                        heads[mode] = head

                        print(
                            f"  iterations="
                            f"{head['iterations']} "
                            f"loss={head['loss']:.5f}",
                            flush=True,
                        )

                    bundle = dict(
                        heads=heads,
                        source_models_file=str(source_file),
                        training_indices=fold["trainval"],
                        source_selection=original[
                            "selections"
                        ][score.VB],
                    )
                    w.dump(bundle, path)

                result = predict_saved(
                    bundle,
                    {
                        name: x[te]
                        for name, x in blocks.items()
                    },
                    pose_features[te],
                )

                count += len(HEADS)

                for mode in ALL:
                    p = np.asarray(result[mode], int)
                    predictions[mode][r, te] = p
                    ss = w.scores(y[te], p)

                    print(
                        f"OUTER {count}/60 "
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
                root/"oof_predictions.csv",
                oof,
            )

        report(root, y, repeats, predictions)

        w.write(
            root/"COMPLETE.json",
            dict(
                fits=count,
                seconds=time.time()-started,
            ),
        )

        print(
            "可学习分数修正层训练全部完成，程序结束。",
            flush=True,
        )


if __name__ == "__main__":
    main()


