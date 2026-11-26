import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

import rgb_tail_core as core
import study_rgb_multirate as previous
import prepare_lowerbody_roi as roi

ROOT = core.old.ROOT
old = core.old
ROI_RUN = "20261104_221226_553078"

SHAPES = {
    "lower_tall": (224, 112),
    "lower_square": (112, 112),
    "full_tall": (224, 112),
}
MEAN = [0.43216, 0.394666, 0.37645]
STD = [0.22803, 0.22145, 0.216989]


def box_for(row, view):
    if (
        view == "full_tall"
        or str(row["fallback"]).lower() in ["true", "1"]
    ):
        return (
            0, 0,
            int(row["width"]),
            int(row["height"]),
        )

    base = tuple(int(row[k]) for k in [
        "crop_left", "crop_top",
        "crop_right", "crop_bottom",
    ])
    left, top, right, bottom = roi.retained_bounds(base)
    cx, cy = (left + right) / 2, (top + bottom) / 2
    ww, hh = (right - left) * 1.25, (bottom - top) * 1.25

    return (
        int(np.floor(cx - ww / 2)),
        int(np.floor(cy - hh / 2)),
        int(np.ceil(cx + ww / 2)),
        int(np.ceil(cy + hh / 2)),
    )


def crop_rgb(frame, box):
    x1, y1, x2, y2 = box
    h, w = frame.shape[:2]

    if x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid ROI geometry")

    fill = np.rint(
        np.array(MEAN) * 255
    ).astype(np.uint8)
    result = np.full(
        (y2 - y1, x2 - x1, 3), fill, np.uint8
    )
    l, t = max(0, x1), max(0, y1)
    r, b = min(w, x2), min(h, y2)

    if r > l and b > t:
        result[
            t - y1:b - y1,
            l - x1:r - x1,
        ] = frame[t:b, l:r]

    return result


def layout(height, width, view):
    th, tw = SHAPES[view]

    if view == "lower_square":
        return th, tw, 0, 0

    scale = min(th / height, tw / width)
    h = max(1, min(th, round(height * scale)))
    w = max(1, min(tw, round(width * scale)))

    return h, w, (th - h) // 2, (tw - w) // 2


def preprocess(frames, view):
    array = np.stack(frames)
    video = torch.from_numpy(array).permute(0, 3, 1, 2)
    h, w, top, left = layout(
        array.shape[1], array.shape[2], view
    )

    video = TF.resize(
        video, [h, w],
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )
    video = TF.convert_image_dtype(
        video, torch.float32
    )

    th, tw = SHAPES[view]
    mean = torch.tensor(
        MEAN, dtype=torch.float32
    ).view(1, 3, 1, 1)
    std = torch.tensor(
        STD, dtype=torch.float32
    ).view(1, 3, 1, 1)

    canvas = mean.expand(
        len(frames), 3, th, tw
    ).clone()
    canvas[:, :, top:top + h, left:left + w] = video

    return (
        ((canvas - mean) / std)
        .permute(1, 0, 2, 3)
        .contiguous()
    )


def encode(model, frames, indices, box, view, device):
    outputs = []

    with torch.inference_mode():
        for start in range(0, len(indices), 2):
            batch = [
                preprocess([
                    crop_rgb(frames[int(j)], box)
                    for j in ix
                ], view)
                for ix in indices[start:start + 2]
            ]
            inputs = torch.stack(batch)

            if tuple(inputs.shape[1:]) != (
                3, 16, *SHAPES[view]
            ):
                raise ValueError(
                    "Unexpected network input shape"
                )

            result = model(inputs.to(device))
            outputs.append(
                result.cpu().numpy().copy()
            )

    output = np.concatenate(outputs).astype(np.float32)
    if (
        output.shape != (len(indices), 512)
        or not np.isfinite(output).all()
    ):
        raise ValueError(
            "Expected finite 512-dimensional clip features"
        )

    return output


def preview(frames, indices, box, view, path):
    import cv2

    unique = np.unique(indices)
    wanted = unique[[0, len(unique) // 2, -1]]

    tensor = preprocess([
        crop_rgb(frames[int(j)], box)
        for j in wanted
    ], view)

    values = tensor.permute(1, 2, 3, 0).numpy()
    values = np.clip(
        (values * np.array(STD) + np.array(MEAN)) * 255,
        0, 255,
    ).round().astype(np.uint8)

    tiles = []

    for frame_index, value in zip(wanted, values):
        image = cv2.cvtColor(
            value, cv2.COLOR_RGB2BGR
        )
        image = cv2.resize(
            image,
            (image.shape[1] * 2, image.shape[0] * 2),
            interpolation=cv2.INTER_NEAREST,
        )
        image = cv2.copyMakeBorder(
            image, 24, 0, 0, 0,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )
        cv2.putText(
            image,
            f"{view} f={frame_index}",
            (4, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4, (255, 255, 255), 1,
        )
        tiles.append(image)

    if not cv2.imwrite(
        str(path), np.concatenate(tiles, axis=1)
    ):
        raise RuntimeError(
            "Could not write exact-input preview"
        )


def cached(
    path, row, indices, box,
    spec, digest, pose_digest, stat,
):
    with np.load(path, allow_pickle=False) as z:
        if (
            z["signature"].item() != spec["signature"]
            or z["sample_id"].item() != row.sample_id
            or int(z["label"]) != row.label
            or int(z["fold"]) != row.fold
            or z["source_sha256"].item() != digest
            or z["pose_sha256"].item() != pose_digest
            or not np.array_equal(
                z["sample_frame_indices"], indices
            )
            or not np.array_equal(z["crop_box"], box)
            or int(z["video_size"]) != stat.st_size
            or int(z["video_mtime_ns"]) != stat.st_mtime_ns
        ):
            raise ValueError(
                f"Existing feature cache changed: {path}"
            )

        clips = z["clip_features"].copy()
        mean = z["video_feature"].copy()

    if (
        clips.shape != (len(indices), 512)
        or clips.dtype != np.float32
        or not np.isfinite(clips).all()
        or mean.shape != (512,)
        or not np.allclose(
            mean, clips.mean(axis=0),
            rtol=1e-6, atol=1e-6,
        )
    ):
        raise ValueError(
            "Invalid cached feature array"
        )

    return clips


def run(args):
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
    torch.set_num_threads(4)
    core.seed_all(42)

    meta, rows, means, _, hashes, audit = (
        core.context(ROOT)
    )
    origin = (
        ROOT / "dataset/quality_check/rgb_lowerbody_roi_v1"
        / ROI_RUN
    )
    cfg = old.read_json(origin / "config.json")

    if (
        old.sha256(origin / "roi_manifest.csv")
        != cfg["roi_manifest_sha256"]
        or old.sha256(Path(roi.__file__))
        != old.sha256(origin / "source_snapshot.py")
        or cfg["folds_sha256"] != hashes["folds_sha256"]
        or cfg["manifest_sha256"]
        != hashes["manifest_sha256"]
    ):
        raise ValueError(
            "Original ROI source/data changed"
        )

    boxes = pd.read_csv(
        origin / "roi_manifest.csv",
        dtype={"sample_id": str},
    )

    if (
        len(boxes) != len(meta)
        or boxes.sample_id.duplicated().any()
        or set(boxes.sample_id) != set(meta.sample_id)
    ):
        raise ValueError(
            "ROI patient identities mismatch"
        )

    boxes = boxes.set_index(
        "sample_id"
    ).loc[meta.sample_id]

    if (
        not np.array_equal(boxes.label, meta.label)
        or not np.array_equal(boxes.fold, meta.fold)
    ):
        raise ValueError(
            "ROI labels/folds mismatch"
        )

    preview_ids = sorted(
        p.stem
        for p in (origin / "previews").glob("*.jpg")
    )
    if (
        len(preview_ids) != 6
        or not set(preview_ids).issubset(
            set(meta.sample_id)
        )
    ):
        raise ValueError(
            "Expected original six preview patients"
        )

    specification = {
        **hashes,
        "view": args.view,
        "input_height_width": list(SHAPES[args.view]),
        "roi_manifest_sha256":
            cfg["roi_manifest_sha256"],
        "roi_expansion_factor": 1.25,
        "mean": MEAN,
        "std": STD,
        "interpolation": "bilinear; antialias=True",
        "padding":
            "aspect-preserving canvas filled with RGB "
            "mean; lower_square uses direct resize",
        "temporal_indices":
            "unchanged saved 15-FPS 16-frame RGB clip indices",
        "torch": str(torch.__version__),
        "torchvision": str(core.torchvision.__version__),
        "device_type": args.device,
        "batch_size": 2,
        "source_sha256": old.sha256(Path(__file__)),
        "core_sha256": old.sha256(Path(core.__file__)),
        "previous_helper_sha256":
            old.sha256(Path(previous.__file__)),
        "roi_helper_sha256":
            old.sha256(Path(roi.__file__)),
    }
    signature = hashlib.sha256(
        json.dumps(
            specification, sort_keys=True
        ).encode()
    ).hexdigest()
    specification["signature"] = signature

    directory = (
        ROOT / "dataset/features/rgb_views_v3"
        / args.view
    )
    directory.mkdir(
        parents=True, exist_ok=True
    )
    config_path = directory / "config.json"

    if config_path.exists():
        if old.read_json(config_path) != specification:
            raise ValueError(
                "Existing view configuration differs; "
                "do not overwrite the cache"
            )
    else:
        if any(directory.glob("*.npz")):
            raise ValueError(
                "Feature files exist without configuration"
            )
        old.write_json(config_path, specification)

    previews = directory / "previews"
    previews.mkdir(exist_ok=True)
    shutil.copy2(
        Path(__file__),
        directory / "source_snapshot.py",
    )

    model = core.pretrained(ROOT)
    model.fc = torch.nn.Identity()
    model = model.eval().to(device)

    first = next(rows.itertuples(index=False))
    _, ix, reference, count, fps = previous.original(
        ROOT, first, means[0], audit
    )
    transform = (
        core.R2Plus1D_18_Weights
        .KINETICS400_V1.transforms()
    )
    replay = previous.extract(
        model, transform, first,
        ix, count, fps, device,
    )

    absolute = float(
        np.abs(
            replay.astype(float) - reference
        ).max()
    )
    relative = float(np.max(
        np.linalg.norm(
            replay - reference, axis=1
        )
        / np.maximum(
            np.linalg.norm(reference, axis=1),
            1e-12,
        )
    ))

    if absolute > 0.005 or relative > 0.001:
        raise ValueError(
            "Original RGB feature replay failed: "
            f"{absolute}, {relative}"
        )

    print(
        "BASELINE REPLAY PASSED: "
        f"abs={absolute:.8g}, relative={relative:.8g}",
        flush=True,
    )
    print(
        "Device:", device,
        "; view:", args.view,
        "; input H/W:", SHAPES[args.view],
        flush=True,
    )

    records = []

    for i, row in enumerate(
        rows.itertuples(index=False)
    ):
        if (
            args.stage == "smoke"
            and row.sample_id not in preview_ids
        ):
            continue

        saved = boxes.loc[
            row.sample_id
        ].to_dict()

        if str(saved["video_path"]) != str(row.video_path):
            raise ValueError(
                "Video path differs from original ROI audit"
            )

        stat = Path(row.video_path).stat()
        pose = (
            ROOT / "dataset/skeleton/raw"
            / f"{row.sample_id}.npz"
        )
        pose_digest = old.sha256(pose)

        if (
            pose_digest != saved["pose_sha256"]
            or stat.st_size != saved["video_size"]
            or stat.st_mtime_ns
            != saved["video_mtime_ns"]
        ):
            raise ValueError(
                "Pose/video changed after ROI audit"
            )

        digest, indices, _, count, fps = previous.original(
            ROOT, row, means[i], audit
        )
        box = box_for(saved, args.view)
        path = directory / f"{row.sample_id}.npz"
        reused = path.exists()
        frames = None

        if not reused:
            frames = core.selected_frames(
                row.video_path, indices, count, fps
            )
            if any(
                frame.shape[:2] != (
                    int(saved["height"]),
                    int(saved["width"]),
                )
                for frame in frames.values()
            ):
                raise ValueError(
                    "Video resolution differs from ROI audit"
                )

            clips = encode(
                model, frames, indices,
                box, args.view, device,
            )
            temporary = path.with_suffix(".npz.tmp")

            with temporary.open("wb") as f:
                np.savez_compressed(
                    f,
                    sample_id=row.sample_id,
                    label=row.label,
                    fold=row.fold,
                    clip_features=clips,
                    video_feature=clips.mean(axis=0),
                    sample_frame_indices=indices,
                    crop_box=np.array(box),
                    view=args.view,
                    signature=signature,
                    source_sha256=digest,
                    pose_sha256=pose_digest,
                    decoded_frames=count,
                    fps=fps,
                    video_size=stat.st_size,
                    video_mtime_ns=stat.st_mtime_ns,
                )
            temporary.replace(path)

        clips = cached(
            path, row, indices, box,
            specification, digest,
            pose_digest, stat,
        )

        preview_path = (
            previews / f"{row.sample_id}.jpg"
        )
        if (
            row.sample_id in preview_ids
            and (
                not reused
                or not preview_path.exists()
            )
        ):
            if frames is None:
                frames = core.selected_frames(
                    row.video_path,
                    indices, count, fps,
                )
            preview(
                frames, indices, box,
                args.view, preview_path,
            )

        del frames

        h, w, _, _ = layout(
            box[3] - box[1],
            box[2] - box[0],
            args.view,
        )
        th, tw = SHAPES[args.view]
        records.append({
            "sample_id": row.sample_id,
            "label": row.label,
            "fold": row.fold,
            "clips": len(clips),
            "crop_width": box[2] - box[0],
            "crop_height": box[3] - box[1],
            "canvas_padding_fraction":
                1 - h * w / (th * tw),
            "cache_sha256": old.sha256(path),
        })

        print(
            f"{len(records)}: {row.sample_id}; "
            f"clips={len(clips)}; reused={reused}",
            flush=True,
        )

    expected = (
        6 if args.stage == "smoke" else len(meta)
    )
    if len(records) != expected:
        raise ValueError(
            "Incomplete patient coverage"
        )

    index_path = (
        directory / (args.stage + "_index.csv")
    )
    pd.DataFrame(records).to_csv(
        index_path, index=False
    )

    counts = (
        pd.Series([r["clips"] for r in records])
        .value_counts().sort_index()
    )
    summary = {
        "stage": args.stage,
        "view": args.view,
        "samples": len(records),
        "input_height_width": list(SHAPES[args.view]),
        "feature_dimension": 512,
        "baseline_replay_max_abs": absolute,
        "baseline_replay_max_relative_l2": relative,
        "clip_counts": {
            str(int(k)): int(v)
            for k, v in counts.items()
        },
        "mean_canvas_padding_fraction": float(np.mean([
            r["canvas_padding_fraction"]
            for r in records
        ])),
        "complete": True,
        "all_patients_complete":
            args.stage == "extract",
        "index_sha256": old.sha256(index_path),
        "classifier_trained": False,
        "outer_test_evaluated": False,
    }

    old.write_json(
        directory / (args.stage + "_complete.json"),
        summary,
    )
    if args.stage == "extract":
        old.write_json(
            directory / "complete.json", summary
        )

    print("\nRGB VIEW SUMMARY", flush=True)
    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    print("PREVIEWS:", previews, flush=True)
    print("OUTPUT:", directory, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["smoke", "extract"],
        default="smoke",
    )
    parser.add_argument(
        "--view",
        choices=list(SHAPES),
        default="lower_tall",
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda",
    )
    run(parser.parse_args())