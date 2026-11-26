
from pathlib import Path
import fcntl
import shutil
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.svm import SVC

import train_residual_score_fusion_v1 as old

w, score = old.w, old.score
ROOT = Path.cwd()
SOURCE = None

FULL = "residual_score_r1p0"
NO_RESIDUAL = "without_residual"
NO_POSE = "without_pose_statistics"
STATE = "local_state_instead_of_delta"
CONCAT = "concat_rbf_instead_of_mkl"

NEW = (NO_POSE, STATE, CONCAT)
VIDEO_MODES = (STATE, CONCAT)
ALL = (FULL, NO_RESIDUAL)+NEW
HEAD_STRENGTH = 1.


def find_source():
    if SOURCE is not None:
        return Path(SOURCE)

    preferred = ROOT/"runs/residual_score_fusion_v1_39d5ce3ba2a7"
    if (preferred/"COMPLETE.json").is_file():
        return preferred

    candidates = [
        p for p in (ROOT/"runs").glob("residual_score_fusion_v1_*")
        if (p/"COMPLETE.json").is_file()
        and (p/"repeat_0/outer_0/heads.joblib").is_file()
    ]
    if not candidates:
        raise FileNotFoundError("没有找到已完成的76.67%模型结果目录。")

    return max(
        candidates,
        key=lambda p:(p/"COMPLETE.json").stat().st_mtime_ns,
    )


def load_local_state(rows):
    values = []
    for row in rows:
        path = ROOT/"dataset/local_multistage_v1"/(
            row["sample_id"]+".npz"
        )
        with np.load(path, allow_pickle=False) as z:
            values.append(
                w.early.pooled_state(z["local_l3_tokens"])
            )
    return np.stack(values)


def video_specs(mode):
    if mode == CONCAT:
        return [
            dict(C=c, gamma_factor=g)
            for g in w.GAMMAS for c in w.CS
        ]

    return [
        dict(
            C=c,
            gamma_global=gg,
            gamma_local=gl,
            global_weight=a,
            joint_fraction=b,
        )
        for c, gg, gl, a, b in w.candidates()
    ]


def prepare_video(mode, blocks, states, tr, va):
    reference = w.prepare(blocks, tr, va)

    if mode != STATE:
        return reference

    asset = w.prepare(
        dict(local=states, glob=blocks["glob"]),
        tr, va,
    )


    asset["native"] = reference["native"]
    return asset


def kernel(asset, settings):
    if "gamma_factor" in settings:
        return w.baseline_kernel(
            asset, settings["gamma_factor"]
        )
    return score.pose.base_kernel(asset, settings)


def search_video(mode, blocks, states, y, tr, va, label):
    asset = prepare_video(mode, blocks, states, tr, va)
    values, last, kt, kv = [], None, None, None
    specs = video_specs(mode)

    for i, setting in enumerate(specs):
        key = tuple(
            (k, v) for k, v in setting.items() if k != "C"
        )
        if key != last:
            kt, kv = kernel(asset, setting)
            last = key

        prediction = SVC(
            C=setting["C"],
            kernel="precomputed",
        ).fit(kt, y[tr]).predict(kv).astype(int)

        values.append(
            float(w.scores(y[va], prediction)[1])
        )

        if (i+1) % 64 == 0 or i+1 == len(specs):
            print(
                f"  {label} {mode}: "
                f"{i+1}/{len(specs)} candidates",
                flush=True,
            )

    return dict(f1=values)


def select_video(records, mode):
    means = np.mean(
        [record["f1"] for record in records],
        axis=0,
    )
    i = min(
        range(len(means)),
        key=lambda j:(-float(means[j]), j),
    )
    return dict(
        **video_specs(mode)[i],
        mean_inner_macro_f1=float(means[i]),
    )


def pose_records(source, configuration, original, r, outer):
    selection = original["selections"][score.VB]

    si = next(
        i for i, (g, c) in enumerate(configuration["svm"])
        if float(g) == selection["pose_gamma"]
        and float(c) == selection["pose_C"]
    )
    ti = next(
        i for i, (leaf, mf) in enumerate(configuration["forests"])
        if int(leaf) == selection["tree_min_leaf"]
        and mf == selection["tree_max_features"]
    )

    result = []
    for inner in range(3):
        record = joblib.load(
            source/(
                f"repeat_{r}/inner/outer_{outer}/"
                f"inner_{inner}.joblib"
            )
        )
        result.append(dict(
            y=record["y"],
            hard=record["hard"],
            video=record["video"],
            sp=record["svm"][si],
            tp=record["tree"][ti],
        ))
    return result


def select_fusion(records, candidates, with_pose):
    options = []

    for i, (kind, alpha) in enumerate(candidates):
        values = []

        for record in records:
            if with_pose:
                auxiliary = (record["sp"]+record["tp"])/2
            else:
                auxiliary = np.full_like(
                    record["video"], 1/3
                )

            p = score.blend_prediction(
                record["hard"],
                record["video"],
                auxiliary,
                kind,
                alpha,
            )
            values.append(
                w.scores(record["y"], p)[:2]
            )

        options.append((
            np.mean(values, axis=0), i
        ))

    value, i = score.choose(options)
    kind, alpha = candidates[i]

    return dict(
        fusion=kind,
        pose_weight=float(alpha),
        mean_inner_accuracy=float(value[0]),
        mean_inner_macro_f1=float(value[1]),
    )


def score_features(hard, vp, sp, tp, selection, with_pose):
    if not with_pose:
        sp = tp = np.full_like(vp, 1/3)

    prior = old.prior_probability(
        hard, vp, sp, tp, selection
    )

    if with_pose:
        return old.meta_features(prior, vp, sp, tp), prior

    a = np.log(np.clip(vp, 1e-8, 1.))
    b = np.log(np.clip(prior, 1e-8, 1.))

    difference = (
        a-a.mean(axis=1, keepdims=True)
    )-(
        b-b.mean(axis=1, keepdims=True)
    )

    entropy = -(
        vp*np.log(np.clip(vp, 1e-8, 1.))
    ).sum(axis=1, keepdims=True)

    return np.concatenate(
        [prior, difference, entropy], axis=1
    ), prior


def train_head(records, selection, with_pose):
    xx, pp, yy = [], [], []

    for record in records:
        x, p = score_features(
            record["hard"], record["video"],
            record["sp"], record["tp"],
            selection, with_pose,
        )
        xx.append(x)
        pp.append(p)
        yy.append(record["y"])

    return old.fit_head(
        np.concatenate(xx),
        np.concatenate(pp),
        np.concatenate(yy).astype(int),
        HEAD_STRENGTH,
    )


def pool_asset(asset):
    return dict(
        scalers=asset["scalers"],
        energy=asset["energy"],
        native=asset["native"],
        original_energy=asset["original_energy"],
        training={
            n:pair[0]
            for n, pair in asset["data"].items()
        },
    )


def video_output(model, pool, blocks, settings):
    scaled = {
        n:pool["scalers"][n].transform(blocks[n])
        for n in pool["training"]
    }

    if "gamma_factor" in settings:
        a = np.concatenate([
            pool["training"][n]
            for n in ("local", "glob")
        ], axis=1)
        b = np.concatenate([
            scaled[n]
            for n in ("local", "glob")
        ], axis=1)

        cross = w.rbf_kernel(
            b, a,
            gamma=(
                settings["gamma_factor"]
                / pool["original_energy"]
            ),
        )
    else:
        distances = {
            n:(
                np.maximum(
                    w.euclidean_distances(
                        scaled[n], a, squared=True
                    ),
                    0.,
                )/pool["energy"][n],
            )
            for n, a in pool["training"].items()
        }

        cross = score.pose.base_kernel(
            dict(
                distances=distances,
                native=pool["native"],
            ),
            settings,
        )[0]

    return (
        model.predict(cross).astype(int),
        score.probability(model, cross),
    )


def pose_output(original, features):
    pose = original["pose"]

    x = pose["scaler"].transform(
        np.where(
            np.isfinite(features),
            features,
            pose["median"],
        )
    )

    gamma = original["selections"][score.VS]["pose_gamma"]

    cross = np.exp(
        -gamma*np.maximum(
            w.euclidean_distances(
                x, pose["training"], squared=True
            ),
            0.,
        )/pose["energy"]
    )

    return (
        score.probability(original["pose_model"], cross),
        score.probability(original["tree_model"], x),
    )


def predict_saved(bundle, blocks, states, pose_features):
    mode = bundle["mode"]
    original = joblib.load(
        bundle["source_models_file"]
    )

    if mode == NO_POSE:
        hard, vp = video_output(
            original["video_model"],
            original["video"],
            blocks,
            original["settings"],
        )
        sp = tp = np.full_like(vp, 1/3)
    else:
        if mode == STATE:
            current = dict(
                local=states,
                glob=blocks["glob"],
            )
        else:
            current = blocks

        hard, vp = video_output(
            bundle["video_model"],
            bundle["pool"],
            current,
            bundle["video_settings"],
        )
        sp, tp = pose_output(
            original, pose_features
        )

    x, prior = score_features(
        hard, vp, sp, tp,
        bundle["fusion"],
        mode != NO_POSE,
    )

    return old.head_probability(
        bundle["head"], x, prior
    ).argmax(1).astype(int)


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
                    "accuracy", "macro_f1",
                    "balanced_accuracy",
                )
                for stat in ("mean", "std")
            },
        )
        for mode in ALL
    ]

    for mode in ALL[1:]:
        for r in range(3):
            a = predictions[FULL][r] == y
            b = predictions[mode][r] == y

            changes.append(dict(
                comparison=FULL+" - "+mode,
                repeat=r,
                corrected=int((a & ~b).sum()),
                newly_wrong=int((~a & b).sum()),
                net=int(a.sum()-b.sum()),
            ))

    summary_frame = pd.DataFrame(
        summary
    ).set_index("model")

    differences = [
        dict(
            comparison=FULL+" - "+mode,
            accuracy_difference=float(
                summary_frame.loc[FULL, "accuracy_mean"]
                - summary_frame.loc[mode, "accuracy_mean"]
            ),
            macro_f1_difference=float(
                summary_frame.loc[FULL, "macro_f1_mean"]
                - summary_frame.loc[mode, "macro_f1_mean"]
            ),
        )
        for mode in ALL[1:]
    ]

    for name, value in (
        ("repeat_metrics.csv", metrics),
        ("summary.csv", summary),
        ("paired_changes.csv", changes),
        ("mean_differences.csv", differences),
    ):
        w.save(root/name, value)

    def show(value):
        return pd.DataFrame(value).to_string(
            index=False,
            float_format=lambda v:f"{v:.5f}",
        )

    text = "\n".join([
        "FINAL_ABLATION_REPORT_BEGIN",
        f"Run: {root}",
        (
            "Final-model ablations on the exact previous "
            "three outer-5/inner-3 partitions; same 220 subjects."
        ),
        (
            "Full and without-residual predictions reuse "
            "the original fitted pipeline."
        ),
        (
            "Without pose statistics retains pose-guided "
            "ROI and the original video SVM; removes both "
            "pose classifiers and refits a 24-parameter "
            "video-only residual head."
        ),
        (
            "Local-state replacement uses pooled local L3 "
            "state (512-D) instead of local L3 differences "
            "(768-D). The CNN still encodes temporal information."
        ),
        (
            "State replacement preserves the reference "
            "motion branch's native mixing weight while "
            "separately normalizing each branch's feature distance."
        ),
        (
            "Concat replacement uses one RBF kernel over "
            "standardized 1792-D video features. Pose "
            "classifiers are identical cached same-fold classifiers."
        ),
        (
            "Changed video models select their own parameters "
            "by inner macro-F1 using the original search grids; "
            "initial fusion is reselected by inner accuracy "
            "with macro-F1 tie-breaking."
        ),
        (
            "All new residual heads are refitted on inner "
            "held-out scores with strength 1.0. Full/state/"
            "concat heads have 48 parameters; without-pose "
            "head has 24."
        ),
        (
            "All selections and residual heads saved before "
            "new outer evaluation. Original result files unchanged."
        ),
        "\nPER-REPEAT OOF:",
        show(metrics),
        "\nMEAN AND SPLIT SD:",
        show(summary),
        "\nFULL MINUS ABLATION (fractions):",
        show(differences),
        "\nPAIRED PATIENT CHANGES:",
        show(changes),
        (
            "Conditional development ablations of a previously "
            "selected model; not independent external confirmation."
        ),
        "FINAL_ABLATION_REPORT_END",
    ])

    (root/"report.txt").write_text(
        text, encoding="utf-8"
    )
    print("\n"+text, flush=True)


def main():
    rows, y, blocks, repeats, _ = w.load_data()
    states = load_local_state(rows)

    source = find_source()
    score_root = Path(
        w.read(source/"config.json")["previous_source"]
    )
    configuration = w.read(
        score_root/"config.json"
    )

    with np.load(
        score.POSE_SOURCE/"pose_features.npz",
        allow_pickle=False,
    ) as z:
        order = {
            str(s):i
            for i, s in enumerate(z["sample_id"])
        }
        pose_features = z["all"][
            [
                order[row["sample_id"]]
                for row in rows
            ]
        ].astype(float)

    cfg = dict(
        version="final_model_ablation_v1",
        source=w.sha(__file__),
        previous_config=w.sha(
            source/"config.json"
        ),
        previous_source=str(source),
        implementation={
            "residual":w.sha(old.__file__),
            "video":w.sha(w.__file__),
        },
        dataset=w.sha(
            ROOT/"metadata/dataset_v1.csv"
        ),
        splits=w.hash_config(repeats),
        head_strength=HEAD_STRENGTH,
        grids={
            mode:video_specs(mode)
            for mode in VIDEO_MODES
        },
        fusion_candidates=configuration["fusion"],
        features={
            name:w.hashlib.sha256(
                np.ascontiguousarray(x).tobytes()
            ).hexdigest()
            for name, x in {
                **blocks,
                "state":states,
                "pose":pose_features,
            }.items()
        },
    )
    cfg["fingerprint"] = w.hash_config(cfg)

    root = ROOT/"runs"/(
        "final_model_ablation_v1_"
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
                "这批消融实验正在运行，请勿重复启动。"
            )

        print("REFERENCE:", source, flush=True)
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
        selected = []

        grid_fits = sum(
            len(video_specs(mode))
            for mode in VIDEO_MODES
        )*45

        total_svm = grid_fits+90+30
        total = total_svm+45

        print(
            f"PLAN: {total_svm} SVM fits + "
            "45 residual-head fits including resumed fits; "
            "CPU; foreground",
            flush=True,
        )
        print(
            "FEATURES: "
            f"local difference={blocks['local'].shape[1]}, "
            f"local state={states.shape[1]}, "
            f"global={blocks['glob'].shape[1]}",
            flush=True,
        )


        for rep in repeats:
            r = rep["repeat"]

            for outer, fold in enumerate(rep["folds"]):
                previous = joblib.load(
                    source/(
                        f"repeat_{r}/outer_{outer}/"
                        "heads.joblib"
                    )
                )
                original = joblib.load(
                    previous["source_models_file"]
                )

                pose_cache = pose_records(
                    score_root,
                    configuration,
                    original,
                    r,
                    outer,
                )

                folder = root/(
                    f"repeat_{r}/outer_{outer}"
                )
                folder.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                settings = {}

                for mode in VIDEO_MODES:
                    search_records = []

                    for inner, split in enumerate(fold["inner"]):
                        path = folder/(
                            f"{mode}_search_{inner}.json"
                        )

                        if path.is_file():
                            record = w.read(path)
                        else:
                            record = search_video(
                                mode,
                                blocks,
                                states,
                                y,
                                np.asarray(split["train"], int),
                                np.asarray(split["val"], int),
                                (
                                    f"repeat={r+1}/3 "
                                    f"outer={outer} inner={inner}"
                                ),
                            )
                            w.write(path, record)

                        search_records.append(record)
                        count += len(video_specs(mode))

                        print(
                            f"SEARCH {count}/{total} "
                            f"repeat={r+1}/3 outer={outer} "
                            f"{mode} inner={inner} "
                            f"elapsed="
                            f"{(time.time()-started)/60:.1f}min",
                            flush=True,
                        )

                    settings[mode] = select_video(
                        search_records, mode
                    )

                records_by_mode = {
                    NO_POSE:pose_cache
                }

                for mode in VIDEO_MODES:
                    records_by_mode[mode] = []

                    for inner, split in enumerate(fold["inner"]):
                        path = folder/(
                            f"{mode}_scores_{inner}.joblib"
                        )

                        if path.is_file():
                            record = joblib.load(path)
                        else:
                            tr = np.asarray(
                                split["train"], int
                            )
                            va = np.asarray(
                                split["val"], int
                            )

                            asset = prepare_video(
                                mode, blocks, states,
                                tr, va,
                            )
                            kt, kv = kernel(
                                asset, settings[mode]
                            )

                            model = SVC(
                                C=settings[mode]["C"],
                                kernel="precomputed",
                                probability=True,
                                random_state=(
                                    rep["seed"]
                                    + 100*outer
                                    + inner
                                ),
                            ).fit(kt, y[tr])

                            record = dict(
                                y=y[va],
                                hard=model.predict(kv).astype(int),
                                video=score.probability(model, kv),
                                sp=pose_cache[inner]["sp"],
                                tp=pose_cache[inner]["tp"],
                            )
                            w.dump(record, path)

                        records_by_mode[mode].append(record)
                        count += 1

                for mode in NEW:
                    path = folder/(
                        f"{mode}_head.joblib"
                    )

                    if path.is_file():
                        trained = joblib.load(path)
                    else:
                        if mode != NO_POSE:
                            candidates = configuration["fusion"]
                        else:
                            candidates = [
                                p for p in configuration["fusion"]
                                if p[1] == 0.
                                and p[0] in ("hard_video", "linear")
                            ]

                        selection = select_fusion(
                            records_by_mode[mode],
                            candidates,
                            mode != NO_POSE,
                        )
                        head = train_head(
                            records_by_mode[mode],
                            selection,
                            mode != NO_POSE,
                        )
                        trained = dict(
                            fusion=selection,
                            head=head,
                        )
                        w.dump(trained, path)

                    selected.append(dict(
                        repeat=r,
                        outer=outer,
                        model=mode,
                        **settings.get(
                            mode, original["settings"]
                        ),
                        fusion=trained["fusion"]["fusion"],
                        pose_weight=trained["fusion"]["pose_weight"],
                        mean_inner_accuracy=trained[
                            "fusion"
                        ]["mean_inner_accuracy"],
                        head_parameters=trained[
                            "head"
                        ]["weights"].size,
                    ))

                    count += 1
                    print(
                        f"HEAD {count}/{total} "
                        f"repeat={r+1}/3 outer={outer} "
                        f"{mode} parameters="
                        f"{trained['head']['weights'].size}",
                        flush=True,
                    )

        w.save(
            root/"selected_parameters.csv",
            selected,
        )
        w.write(
            root/"SELECTION_FROZEN.json",
            dict(selected=selected),
        )

        print(
            "SELECTIONS AND HEADS FROZEN. "
            "START OUTER EVALUATION",
            flush=True,
        )


        predictions = {
            mode:np.full((3, len(y)), -1, int)
            for mode in ALL
        }
        oof = []

        schedule = {
            (
                s["repeat"],
                s["outer"],
                s["model"],
            ):s
            for s in selected
        }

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

                previous = joblib.load(
                    source/(
                        f"repeat_{r}/outer_{outer}/"
                        "heads.joblib"
                    )
                )

                reference = old.predict_saved(
                    previous,
                    {
                        name:x[te]
                        for name, x in blocks.items()
                    },
                    pose_features[te],
                )

                predictions[FULL][r, te] = reference[FULL]
                predictions[NO_RESIDUAL][r, te] = reference[
                    score.VB
                ]

                folder = root/(
                    f"repeat_{r}/outer_{outer}"
                )

                for mode in NEW:
                    path = folder/(
                        f"{mode}_model.joblib"
                    )

                    if path.is_file():
                        bundle = joblib.load(path)
                    else:
                        trained = joblib.load(
                            folder/(
                                f"{mode}_head.joblib"
                            )
                        )

                        bundle = dict(
                            mode=mode,
                            head=trained["head"],
                            fusion=trained["fusion"],
                            source_models_file=previous[
                                "source_models_file"
                            ],
                            training_indices=tr.tolist(),
                        )

                        if mode != NO_POSE:
                            s = schedule[
                                r, outer, mode
                            ]
                            settings = {
                                key:s[key]
                                for key in video_specs(mode)[0]
                            }

                            asset = prepare_video(
                                mode, blocks, states,
                                tr, te,
                            )
                            kt, _ = kernel(
                                asset, settings
                            )

                            model = SVC(
                                C=settings["C"],
                                kernel="precomputed",
                                probability=True,
                                random_state=(
                                    rep["seed"]
                                    + 100*outer
                                    + 99
                                ),
                            ).fit(kt, y[tr])

                            bundle.update(
                                video_model=model,
                                video_settings=settings,
                                pool=pool_asset(asset),
                            )

                        w.dump(bundle, path)

                    if mode != NO_POSE:
                        count += 1

                    p = predict_saved(
                        bundle,
                        {
                            name:x[te]
                            for name, x in blocks.items()
                        },
                        states[te],
                        pose_features[te],
                    )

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
            "最终模型的三组五折消融实验全部完成，程序结束。",
            flush=True,
        )


if __name__ == "__main__":
    main()


