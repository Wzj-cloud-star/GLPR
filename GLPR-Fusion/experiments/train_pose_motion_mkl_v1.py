
from pathlib import Path
import fcntl
import shutil
import time

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import train_weighted_kernel_fusion_v1 as w

ROOT = Path.cwd()
SOURCE = ROOT / "runs/weighted_kernel_fusion_v1_e196e924a504"
POSE_ROOT = ROOT / "dataset/pose_mp_full_v1"

ONLY = "pose_motion_only"
MOTION = "mkl_plus_pose_motion"
FULL = "mkl_plus_pose_state_motion"

NEW = (ONLY, MOTION, FULL)
ALL = (w.MIXED,) + NEW

CS = (.1, 1., 10., 100.)
GAMMAS = (.0625, .25, 1., 4.)
RHOS = (.1, .25, .5)

JOINTS = (
    11, 12, 13, 14, 15, 16,
    23, 24, 25, 26, 27, 28, 31, 32
)
RATE = 15.


def correlation(a, b):
    a, b = a-a.mean(), b-b.mean()
    den = np.linalg.norm(a)*np.linalg.norm(b)
    if den <= 1e-10:
        return 0.
    return float(np.clip(np.dot(a, b)/den, -1., 1.))


def channel_features(v):
    if not np.isfinite(v).all():
        return np.full(5, np.nan), np.full(21, np.nan)

    velocity = np.gradient(v)*RATE
    acceleration = np.gradient(velocity)*RATE

    t = np.linspace(-1., 1., len(v))
    design = np.column_stack([np.ones(len(v)), t])
    residual = v-design @ np.linalg.lstsq(
        design, v, rcond=None
    )[0]

    state = [
        v.mean(), v.std(),
        *np.percentile(v, [10, 50, 90])
    ]

    motion = [
        v.std(),
        float(np.ptp(np.percentile(v, [10, 90]))),
        float(np.sqrt(np.mean(residual**2))),
        np.abs(velocity).mean(),
        velocity.std(),
        np.percentile(np.abs(velocity), 90),
        np.abs(acceleration).mean(),
        np.percentile(np.abs(acceleration), 90),
    ]

    if len(v) >= 24:
        freq = np.fft.rfftfreq(len(v), d=1/RATE)
        power = np.abs(
            np.fft.rfft(residual*np.hanning(len(v)))
        )**2

        active = (freq >= .3) & (freq < 6.)
        total = float(power[active].sum())

        if total > 1e-12:
            bands = (
                (.3, .8), (.8, 1.5), (1.5, 2.5),
                (2.5, 4.), (4., 6.)
            )
            fractions = [
                float(
                    power[(freq >= lo) & (freq < hi)].sum()
                    / total
                )
                for lo, hi in bands
            ]

            q = power[active]/total
            entropy = float(
                -(q*np.log(q+1e-15)).sum()
                / np.log(max(len(q), 2))
            )
            centroid = float(
                (freq[active]*q).sum()/6.
            )
            peak = float(
                freq[active][np.argmax(power[active])]/6.
            )
            motion.extend(
                fractions+[entropy, centroid, peak]
            )
        else:
            motion.extend([0.]*8)

        for lag in (3, 6, 9, 12, 15):
            motion.append(
                correlation(
                    residual[:-lag],
                    residual[lag:]
                )
            )
    else:
        motion.extend([np.nan]*13)

    return np.asarray(state), np.asarray(motion)


def pose_descriptor(row):
    path = POSE_ROOT/(row["sample_id"]+".npz")

    with np.load(path, allow_pickle=False) as z:
        xy = z["landmarks"][:, JOINTS, :2].astype(float)
        quality = z["confidence"][:, JOINTS].astype(float)
        detected = z["detected"].astype(bool)
        times = z["timestamps_s"].astype(float)

    xy *= np.array([
        float(row["width"]), float(row["height"])
    ])

    if len(times) < 4 or times[-1] <= times[0]:
        return np.full(140, np.nan), np.full(672, np.nan)

    grid = times[0] + np.arange(
        int(np.floor((times[-1]-times[0])*RATE))+1
    )/RATE

    if len(grid) < 4:
        return np.full(140, np.nan), np.full(672, np.nan)

    sampled = np.full(
        (len(grid), len(JOINTS), 2), np.nan
    )

    valid = (
        detected[:, None]
        & (quality >= .5)
        & np.isfinite(xy).all(axis=-1)
    )

    for j in range(len(JOINTS)):
        observed = valid[:, j]

        if observed.sum() >= max(
            4, int(np.ceil(.1*len(times)))
        ):
            for axis in range(2):
                sampled[:, j, axis] = np.interp(
                    grid,
                    times[observed],
                    xy[observed, j, axis],
                )

    core = (0, 1, 6, 7)
    if not np.isfinite(sampled[:, core]).all():
        return np.full(140, np.nan), np.full(672, np.nan)

    sampled = median_filter(
        sampled, size=(3, 1, 1), mode="nearest"
    )

    shoulders = sampled[:, [0, 1]].mean(axis=1)
    hips = sampled[:, [6, 7]].mean(axis=1)
    scale = np.linalg.norm(shoulders-hips, axis=1)
    typical = float(np.median(scale))

    if typical <= 1e-6:
        return np.full(140, np.nan), np.full(672, np.nan)

    scale = np.clip(
        scale, .35*typical, 3.*typical
    )

    normalized = np.clip(
        (sampled-hips[:, None, :])/scale[:, None, None],
        -6., 6.
    )

    signals = normalized.reshape(len(grid), -1)
    state, motion = [], []

    for v in signals.T:
        a, b = channel_features(v)
        state.extend(a)
        motion.extend(b)

    for j in range(0, len(JOINTS), 2):
        for axis in range(2):
            a = normalized[:, j, axis]
            b = normalized[:, j+1, axis]

            if (
                not np.isfinite(a).all()
                or not np.isfinite(b).all()
            ):
                motion.extend([np.nan]*6)
                continue

            da = np.gradient(a)*RATE
            db = np.gradient(b)*RATE

            amplitudes = (
                np.abs(da).mean(),
                np.abs(db).mean(),
            )
            asymmetry = (
                amplitudes[0]-amplitudes[1]
            )/(sum(amplitudes)+1e-8)

            lags = [0] + [
                v
                for k in range(
                    1, min(7, len(a)//3)+1
                )
                for v in (k, -k)
            ]

            correlations = [
                correlation(a, b)
                if lag == 0 else
                correlation(a[:-lag], b[lag:])
                if lag > 0 else
                correlation(a[-lag:], b[:lag])
                for lag in lags
            ]

            lag = lags[
                int(np.argmax(np.abs(correlations)))
            ]/RATE

            motion.extend([
                correlation(a, b),
                correlation(da, db),
                asymmetry,
                max(correlations),
                min(correlations),
                lag,
            ])

    return np.asarray(state), np.asarray(motion)


def load_pose(rows):
    states, movements = [], []

    for i, row in enumerate(rows):
        a, b = pose_descriptor(row)
        states.append(a)
        movements.append(b)

        if (i+1) % 20 == 0:
            print(
                f"POSE FEATURES {i+1}/{len(rows)}",
                flush=True,
            )

    state = np.stack(states)
    motion = np.stack(movements)

    result = dict(
        motion=motion,
        all=np.concatenate([state, motion], axis=1),
    )

    print(
        "POSE FEATURES:",
        {n: list(x.shape) for n, x in result.items()},
        flush=True,
    )
    return result


def prepare_pose(features, tr, va):
    data, distances = {}, {}
    scalers, medians, energies = {}, {}, {}

    for name, x in features.items():
        a, b = x[tr].copy(), x[va].copy()

        median = np.array([
            np.median(v[np.isfinite(v)])
            if np.isfinite(v).any() else 0.
            for v in a.T
        ])

        a = np.where(np.isfinite(a), a, median)
        b = np.where(np.isfinite(b), b, median)

        scaler = StandardScaler().fit(a)
        a = scaler.transform(a)
        b = scaler.transform(b)

        e = max(
            float(a.var(axis=0).sum()), 1e-12
        )

        data[name] = (a, b)
        scalers[name] = scaler
        medians[name] = median
        energies[name] = e

        distances[name] = tuple(
            np.maximum(d, 0.)/e
            for d in (
                euclidean_distances(a, a, squared=True),
                euclidean_distances(b, a, squared=True),
            )
        )

    return dict(
        data=data,
        distances=distances,
        scalers=scalers,
        medians=medians,
        energy=energies,
    )


def foundation(frame, r, outer):
    v = frame[
        (frame["repeat"] == r)
        & (frame.outer == outer)
        & (frame.model == w.MIXED)
    ].iloc[0]

    return dict(
        C=float(v.C),
        gamma_global=float(v.gamma_global),
        gamma_local=float(v.gamma_local),
        global_weight=(
            "native"
            if v.global_weight == "native"
            else float(v.global_weight)
        ),
        joint_fraction=float(v.joint_fraction),
    )


def base_kernel(asset, s):
    return w.make_kernel(
        asset,
        s["gamma_global"],
        s["gamma_local"],
        s["global_weight"],
        s["joint_fraction"],
    )


def specs():
    return [
        ("motion", "only", 1., g, c)
        for g in GAMMAS for c in CS
    ] + [
        (source, "none", 0., 1., c)
        for source in ("motion", "all")
        for c in CS
    ] + [
        (source, kind, rho, g, c)
        for source in ("motion", "all")
        for kind in ("add", "product")
        for rho in RHOS
        for g in GAMMAS
        for c in CS
    ]


def make_kernel(base, pose, param):
    source, kind, rho, gamma, _ = param

    if kind == "none":
        return base

    extra = tuple(
        np.exp(-gamma*d)
        for d in pose["distances"][source]
    )

    if kind == "only":
        return extra

    if kind == "add":
        return tuple(
            (1-rho)*a+rho*b
            for a, b in zip(base, extra)
        )

    return tuple(
        a*((1-rho)+rho*b)
        for a, b in zip(base, extra)
    )


def inner_search(
    blocks, pose_features, y, tr, va, s, progress
):
    base = base_kernel(
        w.prepare(blocks, tr, va), s
    )
    pose = prepare_pose(pose_features, tr, va)

    values, last, current = [], None, None
    params = specs()

    for i, param in enumerate(params):
        if param[:-1] != last:
            current = make_kernel(base, pose, param)
            last = param[:-1]

        p = SVC(
            C=param[-1], kernel="precomputed"
        ).fit(
            current[0], y[tr]
        ).predict(
            current[1]
        ).astype(int)

        values.append(
            w.scores(y[va], p)[:2].tolist()
        )

        if (i+1) % 60 == 0:
            print(
                f"  {progress}: "
                f"{i+1}/{len(params)} candidates",
                flush=True,
            )

    return values


def select(records, mode):
    options = []

    for i, param in enumerate(specs()):
        source, kind, _, _, _ = param

        if mode == ONLY and kind != "only":
            continue

        if mode == MOTION and (
            source != "motion" or kind == "only"
        ):
            continue

        if mode == FULL and source != "all":
            continue

        value = np.mean(
            [record["scores"][i] for record in records],
            axis=0,
        )

        key = tuple(
            -round(float(v), 12) for v in value
        ) + (i,)

        options.append((key, param, value))

    _, param, value = min(
        options, key=lambda z: z[0]
    )

    source, kind, rho, gamma, c = param

    return dict(
        model=mode,
        pose_source=source,
        fusion=kind,
        pose_weight=rho,
        pose_gamma=gamma,
        C=c,
        mean_inner_accuracy=float(value[0]),
        mean_inner_macro_f1=float(value[1]),
    )


def choice_param(choice):
    return (
        choice["pose_source"],
        choice["fusion"],
        choice["pose_weight"],
        choice["pose_gamma"],
        choice["C"],
    )


def fit_outer(
    blocks, pose_features, y, tr, te, s, choice
):
    video = w.prepare(blocks, tr, te)
    pose = prepare_pose(pose_features, tr, te)

    kt, kv = make_kernel(
        base_kernel(video, s),
        pose,
        choice_param(choice),
    )

    model = SVC(
        C=choice["C"], kernel="precomputed"
    ).fit(kt, y[tr])

    bundle = dict(
        model=model,
        selection=choice,
        foundation=s,
        training_indices=tr.tolist(),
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
            scalers=pose["scalers"],
            medians=pose["medians"],
            energy=pose["energy"],
            training={
                n: pair[0]
                for n, pair in pose["data"].items()
            },
        ),
    )

    return model.predict(kv).astype(int), bundle


def predict_saved(bundle, blocks, features):
    video, pose = bundle["video"], bundle["pose"]
    vd, pdist = {}, {}

    for name, training in video["training"].items():
        x = video["scalers"][name].transform(
            blocks[name]
        )
        vd[name] = (
            np.maximum(
                euclidean_distances(
                    x, training, squared=True
                ), 0.
            )/video["energy"][name],
        )

    for name, training in pose["training"].items():
        x = np.where(
            np.isfinite(features[name]),
            features[name],
            pose["medians"][name],
        )
        x = pose["scalers"][name].transform(x)

        pdist[name] = (
            np.maximum(
                euclidean_distances(
                    x, training, squared=True
                ), 0.
            )/pose["energy"][name],
        )

    base = base_kernel(
        dict(
            distances=vd,
            native=video["native"],
        ),
        bundle["foundation"],
    )

    kernel = make_kernel(
        base,
        dict(distances=pdist),
        choice_param(bundle["selection"]),
    )[0]

    return bundle["model"].predict(
        kernel
    ).astype(int)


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

    for mode in NEW:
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
        "POSE_MOTION_MKL_REPORT_BEGIN",
        f"Run: {root}",
        (
            "Performance training using existing full-video "
            "pose caches and the same three nested partitions."
        ),
        (
            "2D joint trajectories are centered on hips and "
            "normalized by per-frame torso scale; statistics "
            "describe image-space movement, not physical "
            "gait measurements."
        ),
        (
            "Motion includes coordinate changes, derivatives, "
            "spectral summaries and bilateral correlations; "
            "full pose adds position statistics."
        ),
        (
            "Short sequences have unavailable spectral "
            "features. Missing feature values use training "
            "medians only."
        ),
        (
            "All scalers, medians and model settings use "
            "training/inner data only. Inner accuracy selects "
            "parameters; macro-F1 breaks ties."
        ),
        (
            "Previous video-kernel settings retained; "
            "original-kernel fallback included. "
            "No outer labels choose parameters."
        ),
        "\nPER-REPEAT OOF:",
        show(metrics),
        "\nMEAN AND SPLIT SD:",
        show(summary),
        "\nCHANGES AGAINST THE 75% MODEL:",
        show(changes),
        "\nSELECTED SETTINGS:",
        show(selections),
        (
            "Exploratory repeated evaluation "
            "of the same 220 subjects."
        ),
        "POSE_MOTION_MKL_REPORT_END",
    ])

    (root/"report.txt").write_text(
        text, encoding="utf-8"
    )
    print("\n"+text, flush=True)


def main():
    rows, y, blocks, repeats, _ = w.load_data()
    pose_features = load_pose(rows)

    previous = pd.read_csv(
        SOURCE/"selected_parameters.csv"
    )
    old_oof = pd.read_csv(
        SOURCE/"oof_predictions.csv"
    )

    combined_features = dict(blocks)
    combined_features.update({
        "pose_"+k: v
        for k, v in pose_features.items()
    })

    cfg = dict(
        version="pose_motion_mkl_v1",
        source=w.sha(__file__),
        dataset=w.sha(ROOT/"metadata/dataset_v1.csv"),
        splits=w.hash_config(repeats),
        features={
            n: w.hashlib.sha256(
                np.ascontiguousarray(x).tobytes()
            ).hexdigest()
            for n, x in combined_features.items()
        },
        previous={
            n: w.sha(SOURCE/n)
            for n in (
                "selected_parameters.csv",
                "oof_predictions.csv",
            )
        },
        implementation=w.sha(w.__file__),
        specs=specs(),
        sklearn=w.sklearn.__version__,
    )
    cfg["fingerprint"] = w.hash_config(cfg)

    root = ROOT/"runs"/(
        "pose_motion_mkl_v1_"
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

        np.savez_compressed(
            root/"pose_features.npz",
            **pose_features,
            sample_id=np.array([
                row["sample_id"] for row in rows
            ]),
        )

        selected = []
        count = 0
        started = time.time()
        total = len(specs())*45 + len(NEW)*15

        print(
            f"PLAN: {total} SVM fits including "
            "resumed fits; CPU; foreground",
            flush=True,
        )

        for rep in repeats:
            r = rep["repeat"]

            for outer, fold in enumerate(rep["folds"]):
                s = foundation(previous, r, outer)
                records = []

                for inner, split in enumerate(fold["inner"]):
                    dest = root/(
                        f"repeat_{r}/inner/"
                        f"outer_{outer}/inner_{inner}.json"
                    )

                    if dest.is_file():
                        record = w.read(dest)
                    else:
                        values = inner_search(
                            blocks,
                            pose_features,
                            y,
                            np.asarray(split["train"], int),
                            np.asarray(split["val"], int),
                            s,
                            (
                                f"repeat={r+1}/3 "
                                f"outer={outer} inner={inner}"
                            ),
                        )
                        record = dict(scores=values)
                        w.write(dest, record)

                    records.append(record)
                    count += len(specs())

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

            predictions[w.MIXED][r] = (
                w.reference_predictions(
                    old_oof,
                    w.MIXED,
                    r,
                    rows,
                    y,
                    fold_ids,
                )
            )

            for outer, fold in enumerate(rep["folds"]):
                tr = np.asarray(fold["trainval"], int)
                te = np.asarray(fold["test"], int)
                s = foundation(previous, r, outer)

                folder = root/f"repeat_{r}/outer_{outer}"
                folder.mkdir(parents=True, exist_ok=True)

                for mode in NEW:
                    choice = schedule[r, outer, mode]
                    dest = folder/(mode+".json")

                    if dest.is_file():
                        p = np.asarray(
                            w.read(dest)["prediction"],
                            int,
                        )
                    else:
                        p, bundle = fit_outer(
                            blocks,
                            pose_features,
                            y,
                            tr,
                            te,
                            s,
                            choice,
                        )
                        w.dump(
                            bundle,
                            folder/(mode+".joblib"),
                        )
                        w.write(
                            dest,
                            dict(
                                prediction=p.tolist(),
                                test_indices=te.tolist(),
                            ),
                        )

                    predictions[mode][r, te] = p
                    count += 1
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
            "骨架运动与视频核融合训练全部完成，程序结束。",
            flush=True,
        )


if __name__ == "__main__":
    main()


