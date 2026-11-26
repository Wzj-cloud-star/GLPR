import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import rgb_tail_core as core

old = core.old
torch = core.torch
ROOT = old.ROOT

C_VALUES = [0.01, 0.1, 1.0, 10.0, 100.0]
GAMMAS = ["scale", 0.0005, 0.008]
POOL_RUN = "20261104_152732_040374"
NAMES = ["rate_15", "rate_7p5", "rate_30", "multirate"]


def indices_for(frame_count, fps, rate):
    if (
        frame_count < 1
        or not np.isfinite(fps)
        or fps <= 0
        or rate <= 0
    ):
        raise ValueError("Invalid frame count/FPS/rate")

    offsets = np.rint(
        np.arange(16) * fps / rate
    ).astype(np.int64)

    last_start = max(
        0, frame_count - 1 - int(offsets[-1])
    )
    starts = np.unique(
        np.rint(
            np.linspace(0, last_start, 5)
        ).astype(np.int64)
    )
    return np.minimum(
        starts[:, None] + offsets,
        frame_count - 1,
    )


def cache_dir(root, rate):
    suffix = "7p5" if rate == 7.5 else "30"
    return (
        root / "dataset/features"
        / f"rgb_multirate_v1_{suffix}"
    )


def spec_for(hashes, rate):
    spec = {
        **hashes,
        "rate": rate,
        "clip_length": 16,
        "max_clips": 5,
        "weights": "R2Plus1D_18_Weights.KINETICS400_V1",
        "transform": str(
            core.R2Plus1D_18_Weights
            .KINETICS400_V1.transforms()
        ),
        "torch": str(torch.__version__),
        "torchvision": str(core.torchvision.__version__),
        "source_sha256": old.sha256(Path(__file__)),
        "core_sha256": old.sha256(Path(core.__file__)),
        "short_video_rule":
            "repeat final frame; keep every patient",
        "encoder":
            "frozen pretrained; eval; float32; batch=2",
    }
    signature = hashlib.sha256(
        json.dumps(spec, sort_keys=True).encode()
    ).hexdigest()
    return {**spec, "signature": signature}


def original(root, row, reference_mean, audit):
    path = (
        root / "dataset/features/rgb_r2plus1d18"
        / f"{row.sample_id}.npz"
    )
    digest = old.sha256(path)

    if digest != audit.loc[row.sample_id, "rgb_sha256"]:
        raise ValueError(
            f"Original RGB cache changed: {row.sample_id}"
        )

    with np.load(path, allow_pickle=False) as z:
        if (
            z["sample_id"].item() != row.sample_id
            or int(z["label"]) != row.label
            or int(z["fold"]) != row.fold
            or z["weights_name"].item()
            != "R2Plus1D_18_Weights.KINETICS400_V1"
            or not np.array_equal(
                z["video_feature"], reference_mean
            )
        ):
            raise ValueError(
                "Original RGB identities/weights/mean mismatch"
            )

        indices = z["sample_frame_indices"].astype(np.int64)
        clips = z["clip_features"].astype(np.float32)
        frames = int(z["decoded_frames"])
        fps = float(z["fps"])

    if (
        not np.array_equal(
            indices, indices_for(frames, fps, 15.0)
        )
        or clips.shape != (len(indices), 512)
        or not np.isfinite(clips).all()
    ):
        raise ValueError(
            "Original sampling/features do not match "
            "the recorded protocol"
        )

    return digest, indices, clips, frames, fps


def extract(
    model, transform, row, indices, count, fps, device
):
    frames = core.selected_frames(
        row.video_path, indices, count, fps
    )
    result = []

    with torch.inference_mode():
        for start in range(0, len(indices), 2):
            batch = [
                transform(
                    torch.from_numpy(
                        np.stack([
                            frames[int(j)] for j in ix
                        ])
                    ).permute(0, 3, 1, 2)
                )
                for ix in indices[start:start + 2]
            ]
            result.append(
                model(
                    torch.stack(batch).to(device)
                ).cpu().numpy().copy()
            )

    return np.concatenate(result).astype(np.float32)


def check_file(
    path, row, config, digest, indices, video_stat
):
    with np.load(path, allow_pickle=False) as z:
        if (
            z["signature"].item() != config["signature"]
            or z["source_sha256"].item() != digest
            or z["sample_id"].item() != row.sample_id
            or int(z["label"]) != row.label
            or int(z["fold"]) != row.fold
            or not np.array_equal(z["indices"], indices)
            or int(z["video_size"]) != video_stat.st_size
            or int(z["video_mtime_ns"])
            != video_stat.st_mtime_ns
        ):
            raise ValueError(
                f"Cached input/configuration changed: {path}"
            )
        clips = z["clip_features"].copy()

    if (
        clips.shape != (len(indices), 512)
        or clips.dtype != np.float32
        or not np.isfinite(clips).all()
    ):
        raise ValueError(f"Invalid cached features: {path}")

    return clips


def prepare(root, rate, device):
    meta, rows, means, _, hashes, audit = core.context(root)

    directory = cache_dir(root, rate)
    directory.mkdir(parents=True, exist_ok=True)
    config = spec_for(hashes, rate)

    if (directory / "config.json").exists():
        if old.read_json(directory / "config.json") != config:
            raise ValueError(
                "Cache configuration changed; "
                "keep the existing cache for review"
            )
    else:
        if any(directory.glob("*.npz")):
            raise ValueError(
                "Feature files exist without configuration"
            )
        old.write_json(directory / "config.json", config)

    core.seed_all(42)
    model = core.pretrained(root)
    model.fc = torch.nn.Identity()
    model = model.eval().to(device)

    transform = (
        core.R2Plus1D_18_Weights
        .KINETICS400_V1.transforms()
    )

    first = next(rows.itertuples(index=False))
    _, ix, reference, count, fps = original(
        root, first, means[0], audit
    )
    replay = extract(
        model, transform, first, ix, count, fps, device
    )
    absolute = float(
        np.abs(replay.astype(float) - reference).max()
    )
    relative = float(
        np.max(
            np.linalg.norm(replay - reference, axis=1)
            / np.maximum(
                np.linalg.norm(reference, axis=1), 1e-12
            )
        )
    )

    if absolute > 0.005 or relative > 0.001:
        raise ValueError(
            "15 FPS baseline feature replay failed: "
            f"abs={absolute}, relative={relative}"
        )

    print(
        "BASELINE REPLAY PASSED: "
        f"abs={absolute:.8g}, relative={relative:.8g}",
        flush=True,
    )

    records = []

    for i, row in enumerate(rows.itertuples(index=False)):
        digest, _, _, count, fps = original(
            root, row, means[i], audit
        )
        indices = indices_for(count, fps, rate)
        path = directory / f"{row.sample_id}.npz"
        video_stat = Path(row.video_path).stat()
        reused = path.exists()

        if not reused:
            clips = extract(
                model, transform, row,
                indices, count, fps, device
            )
            if (
                clips.shape != (len(indices), 512)
                or not np.isfinite(clips).all()
            ):
                raise ValueError(
                    "Nonfinite or incorrectly shaped "
                    "encoder output"
                )

            temporary = path.with_suffix(".npz.tmp")
            with temporary.open("wb") as f:
                np.savez_compressed(
                    f,
                    sample_id=row.sample_id,
                    label=row.label,
                    fold=row.fold,
                    clip_features=clips,
                    indices=indices,
                    signature=config["signature"],
                    source_sha256=digest,
                    video_size=video_stat.st_size,
                    video_mtime_ns=video_stat.st_mtime_ns,
                )
            temporary.replace(path)

        check_file(
            path, row, config, digest, indices, video_stat
        )

        repeated = max(
            16 - len(np.unique(ix)) for ix in indices
        )
        records.append({
            "sample_id": row.sample_id,
            "label": row.label,
            "fold": row.fold,
            "clips": len(indices),
            "max_repeated_frames": repeated,
            "feature_sha256": old.sha256(path),
        })

        if (i + 1) % 10 == 0 or i + 1 == len(rows):
            print(
                f"RATE={rate:g} {i + 1}/{len(rows)}; "
                f"clips={len(indices)}; reused={reused}",
                flush=True,
            )

    pd.DataFrame(records).to_csv(
        directory / "index.csv", index=False
    )
    shutil.copy2(
        Path(__file__), directory / "source_snapshot.py"
    )
    old.write_json(directory / "complete.json", {
        "complete": True,
        "samples": len(meta),
        "index_sha256": old.sha256(directory / "index.csv"),
        "baseline_replay_max_abs": absolute,
        "baseline_replay_max_relative_l2": relative,
    })
    print("PREPARE COMPLETE:", directory, flush=True)


def load_rate(root, rate, rows, means, audit, hashes):
    directory = cache_dir(root, rate)
    config = spec_for(hashes, rate)
    done = old.read_json(directory / "complete.json")

    if (
        old.read_json(directory / "config.json") != config
        or not done.get("complete")
        or done["samples"] != len(rows)
        or done["index_sha256"]
        != old.sha256(directory / "index.csv")
    ):
        raise ValueError(
            f"Rate {rate} cache changed or incomplete"
        )

    index = pd.read_csv(
        directory / "index.csv",
        dtype={"sample_id": str},
    )
    if (
        not np.array_equal(index.sample_id, rows.sample_id)
        or not np.array_equal(index.label, rows.label)
        or not np.array_equal(index.fold, rows.fold)
    ):
        raise ValueError("Rate cache index identities mismatch")

    features = []

    for i, row in enumerate(rows.itertuples(index=False)):
        digest, _, _, count, fps = original(
            root, row, means[i], audit
        )
        path = directory / f"{row.sample_id}.npz"

        if old.sha256(path) != index.iloc[i].feature_sha256:
            raise ValueError(
                f"Rate cache file changed: {path}"
            )

        clips = check_file(
            path, row, config, digest,
            indices_for(count, fps, rate),
            Path(row.video_path).stat(),
        ).astype(float)

        features.append(
            np.concatenate([
                clips.mean(axis=0),
                clips.std(axis=0, ddof=0),
            ])
        )

    return np.asarray(features), config, done


def inner(root):
    meta, rows, means, splits, hashes, audit = core.context(root)

    origin = (
        root / "results/rgb_pooling_inner_study"
        / POOL_RUN
    )
    config = old.read_json(origin / "config.json")

    if (
        not old.read_json(
            origin / "inner_complete.json"
        ).get("complete")
        or any(
            config[k] != hashes[k]
            for k in [
                "manifest_sha256", "inner_splits_sha256"
            ]
        )
        or config["reference_features_sha256"]
        != hashes["features_sha256"]
        or config["features_sha256"]
        != old.sha256(origin / "features.npz")
        or config["selection_sha256"]
        != old.sha256(origin / "selected_by_outer.json")
        or config["C_values"] != C_VALUES
        or config["gammas"] != GAMMAS
        or config["sklearn_version"] != sklearn.__version__
    ):
        raise ValueError(
            "Baseline inner records, inputs "
            "or environment changed"
        )

    with np.load(
        origin / "features.npz", allow_pickle=False
    ) as z:
        if (
            not np.array_equal(
                z["sample_id"].astype(str), meta.sample_id
            )
            or not np.array_equal(z["label"], meta.label)
            or not np.array_equal(z["fold"], meta.fold)
            or not np.array_equal(z["mean"], means)
        ):
            raise ValueError(
                "Baseline feature identities mismatch"
            )

        base = np.concatenate([
            z["mean"], z["std"]
        ], axis=1).astype(float)

    slow, slow_cfg, slow_done = load_rate(
        root, 7.5, rows, means, audit, hashes
    )
    fast, fast_cfg, fast_done = load_rate(
        root, 30.0, rows, means, audit, hashes
    )

    representations = {
        "rate_15": base,
        "rate_7p5": slow,
        "rate_30": fast,
        "multirate": np.concatenate(
            [slow, base, fast], axis=1
        ),
    }

    if any(
        x.shape != (
            len(meta),
            3072 if name == "multirate" else 1024,
        )
        or not np.isfinite(x).all()
        for name, x in representations.items()
    ):
        raise ValueError("Invalid feature representation")

    out = (
        root / "results/rgb_multirate_inner_study"
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    out.mkdir(parents=True, exist_ok=False)

    shutil.copy2(
        Path(__file__), out / "source_snapshot.py"
    )
    shutil.copy2(
        Path(core.__file__), out / "core_snapshot.py"
    )
    shutil.copy2(
        Path(old.__file__),
        out / "evaluation_helper_snapshot.py",
    )
    shutil.copy2(
        root / "results/rgb_pose_inner3/inner_cv_splits.csv",
        out / "inner_cv_splits.csv",
    )

    np.savez_compressed(
        out / "features.npz",
        sample_id=meta.sample_id.to_numpy(dtype=str),
        label=meta.label.to_numpy(),
        fold=meta.fold.to_numpy(),
        **representations,
    )

    old.write_json(out / "config.json", {
        **hashes,
        "slow_config": slow_cfg,
        "fast_config": fast_cfg,
        "slow_completion": slow_done,
        "fast_completion": fast_done,
        "features_sha256": old.sha256(out / "features.npz"),
        "C_values": C_VALUES,
        "gammas": GAMMAS,
        "sklearn_version": sklearn.__version__,
        "selection":
            "mean inner macro-F1, accuracy, "
            "prefer 15 FPS, lower C, gamma order",
        "outer_test_evaluated": False,
        "protocol":
            "exploratory fixed folds; "
            "standardizer fit on train only",
    })

    print("OUTPUT:", out, flush=True)

    selected, all_scores, report = [], [], []
    y = meta.label.to_numpy()

    for outer in range(5):
        for name in NAMES:
            x = representations[name]
            scores = {
                (c, gi): []
                for c in C_VALUES
                for gi in range(len(GAMMAS))
            }

            for inner_fold in range(3):
                tr, va = splits[outer, inner_fold]

                scaler = StandardScaler().fit(x[tr])
                xt = scaler.transform(x[tr])
                xv = scaler.transform(x[va])

                if name == "multirate":
                    xt = xt / np.sqrt(3)
                    xv = xv / np.sqrt(3)

                for (c, gi), values in scores.items():
                    model = SVC(
                        C=c,
                        gamma=GAMMAS[gi],
                        kernel="rbf",
                        class_weight="balanced",
                        cache_size=512,
                    )
                    model.fit(xt, y[tr])
                    pred = model.predict(xv)

                    values.append([
                        f1_score(
                            y[va], pred,
                            labels=[0, 1, 2],
                            average="macro",
                            zero_division=0,
                        ),
                        accuracy_score(y[va], pred),
                    ])

                print(
                    f"outer={outer} inner={inner_fold}: "
                    f"{name} completed",
                    flush=True,
                )

            candidates = []

            for (c, gi), values in scores.items():
                f1, acc = np.mean(values, axis=0)

                candidates.append({
                    "outer": outer,
                    "representation": name,
                    "C": c,
                    "gamma": GAMMAS[gi],
                    "mean_inner_F1": float(f1),
                    "mean_inner_acc": float(acc),
                })

            best = max(
                candidates,
                key=lambda r: (
                    round(r["mean_inner_F1"], 12),
                    round(r["mean_inner_acc"], 12),
                    -r["C"],
                    -GAMMAS.index(r["gamma"]),
                ),
            )

            if name == "rate_15":
                reference = old.read_json(
                    origin / "selected_by_outer.json"
                )["mean_std"][outer]

                if (
                    best["C"] != reference["C"]
                    or best["gamma"]
                    != old.gamma_value(reference["gamma"])
                    or not np.allclose(
                        [
                            best["mean_inner_F1"],
                            best["mean_inner_acc"],
                        ],
                        [
                            reference["mean_inner_F1"],
                            reference["mean_inner_acc"],
                        ],
                        atol=1e-10,
                        rtol=0,
                    )
                ):
                    raise ValueError(
                        "15 FPS inner baseline "
                        "did not reproduce"
                    )

            selected.append(best)
            all_scores.extend(candidates)

            print("SELECTED:", best, flush=True)

        part = [
            r for r in selected if r["outer"] == outer
        ]
        choice = max(
            part,
            key=lambda r: (
                round(r["mean_inner_F1"], 12),
                round(r["mean_inner_acc"], 12),
                -NAMES.index(r["representation"]),
            ),
        )
        baseline = next(
            r for r in part
            if r["representation"] == "rate_15"
        )

        for r in part:
            report.append({
                **r,
                "difference_from_15_F1":
                    r["mean_inner_F1"]
                    - baseline["mean_inner_F1"],
            })

        old.write_json(
            out / "selected_by_outer.json", selected
        )
        pd.DataFrame(all_scores).to_csv(
            out / "all_inner_scores.csv", index=False
        )
        old.write_json(
            out / f"outer_{outer}_frozen_choice.json",
            choice,
        )

    summary = pd.DataFrame(report)
    summary.to_csv(
        out / "inner_summary.csv", index=False
    )
    old.write_json(out / "complete.json", {
        "complete": True,
        "outer_test_evaluated": False,
        "selection_sha256": old.sha256(
            out / "selected_by_outer.json"
        ),
    })

    print("\nMULTIRATE INNER SUMMARY", flush=True)
    print(
        summary[[
            "outer",
            "representation",
            "mean_inner_F1",
            "mean_inner_acc",
            "difference_from_15_F1",
        ]].to_string(index=False),
        flush=True,
    )
    print(
        "\n各表示的内层F1均值（仅描述）：",
        flush=True,
    )
    print(
        summary.groupby("representation")
        .mean_inner_F1.mean().to_string(),
        flush=True,
    )
    print(
        "INNER COMPLETE：没有计算新的外层测试结果。"
        "OUTPUT:",
        out,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["prepare", "inner"],
        required=True,
    )
    parser.add_argument(
        "--rate",
        type=float,
        choices=[7.5, 30.0],
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda",
    )
    args = parser.parse_args()

    if args.stage == "prepare":
        if args.rate is None:
            parser.error(
                "--stage prepare requires --rate 7.5 or 30"
            )

        if (
            args.device == "cuda"
            and not torch.cuda.is_available()
        ):
            raise RuntimeError(
                "CUDA requested but unavailable"
            )

        device = torch.device(
            "cuda:0" if args.device == "cuda" else "cpu"
        )
        print(
            "Device:", device,
            "; rate:", args.rate,
            flush=True,
        )
        prepare(ROOT, args.rate, device)
    else:
        inner(ROOT)