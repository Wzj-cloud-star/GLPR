from datetime import datetime
import hashlib
import json
from pathlib import Path
import os
import shutil

import cv2
import numpy as np
import pandas as pd

ROOT = (Path(os.environ.get("GLPR_CODE_ROOT", str(Path(__file__).resolve().parents[2]))).expanduser().resolve() / 'Parkinson_Gait_Second')
LEGS = list(range(23, 33))
FEET = list(range(27, 33))
FILL_BGR = np.rint(
    np.array([0.37645, 0.394666, 0.43216]) * 255
).astype(np.uint8)

SPEC = {
    "quality_threshold": 0.5,
    "x_quantiles": [0.005, 0.995],
    "hip_top_quantile": 0.01,
    "foot_bottom_quantile": 0.995,
    "core_margin_of_image": 0.02,
    "context_width_factor": 1.65,
    "context_height_factor": 1.25,
    "min_usable_frame_fraction": 0.1,
    "min_usable_frames": 3,
    "min_core_width": 0.02,
    "min_core_height": 0.1,
    "resize_width_height": [171, 128],
    "center_crop_left_top_size": [30, 8, 112],
    "crop_policy":
        "one fixed padded crop per video; all frames "
        "retain original temporal indices",
    "fallback":
        "original full frame if pose support/geometry "
        "is insufficient; patient retained",
    "scope":
        "Unsupervised geometry preparation only; "
        "no classifier training or prediction evaluation.",
}


def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def choose_box(xy, valid, width, height):
    usable = (
        valid[:, 23]
        & valid[:, 24]
        & (valid[:, FEET].sum(axis=1) >= 2)
    )
    minimum = max(
        SPEC["min_usable_frames"],
        int(np.ceil(
            len(xy)
            * SPEC["min_usable_frame_fraction"]
        )),
    )
    fallback = int(usable.sum()) < minimum

    if not fallback:
        xx = xy[usable][:, LEGS, 0][
            valid[usable][:, LEGS]
        ]
        hips = xy[usable][:, [23, 24], 1].ravel()
        feet = xy[usable][:, FEET, 1][
            valid[usable][:, FEET]
        ]

        left, right = np.quantile(
            xx, SPEC["x_quantiles"]
        )
        top = np.quantile(
            hips, SPEC["hip_top_quantile"]
        )
        bottom = np.quantile(
            feet, SPEC["foot_bottom_quantile"]
        )

        margin = SPEC["core_margin_of_image"]
        left = max(0.0, left - margin)
        right = min(1.0, right + margin)
        top = max(0.0, top - margin)
        bottom = min(1.0, bottom + margin)

        fallback = (
            right - left < SPEC["min_core_width"]
            or bottom - top < SPEC["min_core_height"]
        )

    if fallback:
        return (
            (0, 0, width, height),
            True,
            int(usable.sum()),
        )

    cx = (left + right) * width / 2
    cy = (top + bottom) * height / 2
    ww = (
        (right - left)
        * width
        * SPEC["context_width_factor"]
    )
    hh = (
        (bottom - top)
        * height
        * SPEC["context_height_factor"]
    )

    box = (
        int(np.floor(cx - ww / 2)),
        int(np.floor(cy - hh / 2)),
        int(np.ceil(cx + ww / 2)),
        int(np.ceil(cy + hh / 2)),
    )
    return box, False, int(usable.sum())


def retained_bounds(box):
    left, top, right, bottom = box
    ww = right - left
    hh = bottom - top

    return (
        left + ww * 30 / 171,
        top + hh * 8 / 128,
        left + ww * 142 / 171,
        top + hh * 120 / 128,
    )


def crop_frame(frame, box):
    x1, y1, x2, y2 = box

    if x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid crop dimensions")

    h, w = frame.shape[:2]
    result = np.full(
        (y2 - y1, x2 - x1, 3),
        FILL_BGR,
        dtype=np.uint8,
    )

    sx1, sy1 = max(0, x1), max(0, y1)
    sx2, sy2 = min(w, x2), min(h, y2)

    if sx2 > sx1 and sy2 > sy1:
        result[
            sy1 - y1:sy2 - y1,
            sx1 - x1:sx2 - x1,
        ] = frame[sy1:sy2, sx1:sx2]

    return result


def outside_fraction(
    xy, valid, bounds, width, height
):
    points = xy[:, FEET] * np.array([width, height])
    eligible = valid[:, FEET].any(axis=1)
    x1, y1, x2, y2 = bounds

    inside = (
        (points[..., 0] >= x1)
        & (points[..., 0] < x2)
        & (points[..., 1] >= y1)
        & (points[..., 1] < y2)
    )
    outside = (
        valid[:, FEET] & ~inside
    ).any(axis=1)

    return (
        float(outside[eligible].mean())
        if eligible.any()
        else None
    )


def make_preview(row, directory):
    if row["fallback"]:
        return

    rgb_path = (
        ROOT / "dataset/features/rgb_r2plus1d18"
        / f'{row["sample_id"]}.npz'
    )
    with np.load(
        rgb_path, allow_pickle=False
    ) as z:
        indices = np.unique(
            z["sample_frame_indices"].astype(int)
        )

    wanted = sorted(set(
        indices[
            [0, len(indices) // 2, -1]
        ].tolist()
    ))
    cap = cv2.VideoCapture(row["video_path"])
    tiles, number = [], 0
    box = tuple(
        int(row[k])
        for k in [
            "crop_left", "crop_top",
            "crop_right", "crop_bottom",
        ]
    )

    try:
        if not cap.isOpened():
            raise RuntimeError(
                "Cannot open preview video"
            )

        while number <= wanted[-1]:
            ok, frame = cap.read()
            if not ok:
                break

            if number in wanted:
                if frame.shape[:2] != (
                    row["height"], row["width"]
                ):
                    raise ValueError(
                        "Video resolution changed "
                        "within a video"
                    )

                crop = crop_frame(frame, box)
                resized = cv2.resize(
                    crop, (171, 128),
                    interpolation=cv2.INTER_LINEAR,
                )
                tile = cv2.resize(
                    resized[8:120, 30:142],
                    (224, 224),
                    interpolation=cv2.INTER_NEAREST,
                )
                tile = cv2.copyMakeBorder(
                    tile, 24, 0, 0, 0,
                    cv2.BORDER_CONSTANT,
                    value=(0, 0, 0),
                )
                cv2.putText(
                    tile,
                    f"frame {number}",
                    (6, 17),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                )
                tiles.append(tile)

            number += 1

    finally:
        cap.release()

    if len(tiles) != len(wanted):
        raise ValueError(
            "Could not decode all requested "
            "preview frames"
        )

    target = (
        directory / f'{row["sample_id"]}.jpg'
    )
    if not cv2.imwrite(
        str(target),
        np.concatenate(tiles, axis=1),
    ):
        raise RuntimeError(
            f"Could not write preview: {target}"
        )


def main():
    folds = ROOT / "dataset/metadata/folds.csv"
    manifest = (
        ROOT / "dataset/metadata"
        / "quality_gait_v1_manifest.csv"
    )
    meta = (
        pd.read_csv(
            folds, dtype={"sample_id": str}
        )
        .sort_values("sample_id")
        .reset_index(drop=True)
    )
    reference = (
        pd.read_csv(
            manifest, dtype={"sample_id": str}
        )
        .sort_values("sample_id")
        .reset_index(drop=True)
    )

    if (
        len(meta) != 211
        or len(reference) != 211
        or meta.sample_id.isna().any()
        or reference.sample_id.isna().any()
        or meta.sample_id.duplicated().any()
        or reference.sample_id.duplicated().any()
        or not meta[
            ["sample_id", "label", "fold"]
        ].equals(
            reference[
                ["sample_id", "label", "fold"]
            ]
        )
        or meta.label.value_counts()
        .sort_index().tolist()
        != [42, 80, 89]
    ):
        raise ValueError(
            "Expected original 211 unique patients "
            "and unchanged labels/folds"
        )

    audit_path = (
        ROOT / "dataset/features/rgb_coord_v1"
        / "input_audit.csv"
    )
    audit = pd.read_csv(
        audit_path,
        dtype={"sample_id": str},
    ).set_index("sample_id")

    if (
        audit.index.duplicated().any()
        or set(audit.index) != set(meta.sample_id)
    ):
        raise ValueError(
            "Original RGB source audit IDs mismatch"
        )

    records = []

    for i, row in enumerate(
        meta.itertuples(index=False)
    ):
        rgb = (
            ROOT / "dataset/features/rgb_r2plus1d18"
            / f"{row.sample_id}.npz"
        )
        raw = (
            ROOT / "dataset/skeleton/raw"
            / f"{row.sample_id}.npz"
        )
        digest = sha(rgb)

        if (
            digest
            != audit.loc[row.sample_id, "rgb_sha256"]
        ):
            raise ValueError(
                "Original RGB source changed: "
                f"{row.sample_id}"
            )

        with np.load(
            rgb, allow_pickle=False
        ) as z:
            if (
                z["sample_id"].item() != row.sample_id
                or int(z["label"]) != row.label
                or int(z["fold"]) != row.fold
            ):
                raise ValueError(
                    "RGB identity mismatch"
                )

            indices = np.unique(
                z["sample_frame_indices"].astype(int)
            )
            n = int(z["decoded_frames"])
            fps = float(z["fps"])

        if (
            indices.min() < 0
            or indices.max() >= n
        ):
            raise ValueError(
                "Invalid original sampling indices"
            )

        with np.load(
            raw, allow_pickle=False
        ) as z:
            if (
                not np.array_equal(
                    z["frame_index"], np.arange(n)
                )
                or not np.isclose(
                    float(z["fps"]), fps
                )
            ):
                raise ValueError(
                    "Pose and RGB frames are not aligned"
                )

            fields = (
                z["landmark_fields"]
                .astype(str).reshape(-1).tolist()
            )
            points = z["image_landmarks"].astype(float)

            if (
                points.shape != (n, 33, len(fields))
                or z["pose_detected"].shape != (n,)
            ):
                raise ValueError(
                    "Unexpected raw pose shape"
                )

            xy = points[
                ..., [
                    fields.index("x"),
                    fields.index("y"),
                ]
            ]
            quality = np.minimum(
                points[
                    ..., fields.index("visibility")
                ],
                points[
                    ..., fields.index("presence")
                ],
            )
            valid = (
                z["pose_detected"].astype(bool)[:, None]
                & np.isfinite(xy).all(axis=2)
                & np.isfinite(quality)
                & (
                    quality
                    >= SPEC["quality_threshold"]
                )
                & (xy >= 0).all(axis=2)
                & (xy <= 1).all(axis=2)
            )

        cap = cv2.VideoCapture(
            str(row.video_path)
        )
        try:
            actual_fps = float(
                cap.get(cv2.CAP_PROP_FPS)
            )
            ok, frame = cap.read()

            if (
                not ok
                or not np.isclose(
                    actual_fps, fps
                )
            ):
                raise ValueError(
                    "Video missing or FPS changed: "
                    f"{row.sample_id}"
                )

            height, width = frame.shape[:2]

        finally:
            cap.release()

        box, fallback, usable = choose_box(
            xy, valid, width, height
        )
        bounds = retained_bounds(box)
        base_bounds = retained_bounds(
            (0, 0, width, height)
        )

        x1, y1, x2, y2 = box
        intersection = (
            max(
                0,
                min(width, x2) - max(0, x1),
            )
            * max(
                0,
                min(height, y2) - max(0, y1),
            )
        )
        size = Path(row.video_path).stat()

        records.append({
            "sample_id": row.sample_id,
            "label": row.label,
            "fold": row.fold,
            "video_path": str(row.video_path),
            "width": width,
            "height": height,
            "crop_left": x1,
            "crop_top": y1,
            "crop_right": x2,
            "crop_bottom": y2,
            "fallback": fallback,
            "usable_frames": usable,
            "total_frames": n,
            "baseline_foot_outside_fraction":
                outside_fraction(
                    xy[indices], valid[indices],
                    base_bounds, width, height,
                ),
            "roi_foot_outside_fraction":
                outside_fraction(
                    xy[indices], valid[indices],
                    bounds, width, height,
                ),
            "crop_area_ratio":
                (x2 - x1) * (y2 - y1)
                / (width * height),
            "padding_area_fraction":
                1 - intersection
                / ((x2 - x1) * (y2 - y1)),
            "rgb_sha256": digest,
            "pose_sha256": sha(raw),
            "video_size": size.st_size,
            "video_mtime_ns": size.st_mtime_ns,
        })

        if (
            (i + 1) % 20 == 0
            or i + 1 == len(meta)
        ):
            print(
                f"ROI {i + 1}/{len(meta)}",
                flush=True,
            )

    table = pd.DataFrame(records)
    out = (
        ROOT / "dataset/quality_check/rgb_lowerbody_roi_v1"
        / datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )
    out.mkdir(
        parents=True, exist_ok=False
    )

    table.to_csv(
        out / "roi_manifest.csv", index=False
    )
    shutil.copy2(
        Path(__file__),
        out / "source_snapshot.py",
    )

    preview = out / "previews"
    preview.mkdir()

    fixed = table.groupby(
        "label", sort=True
    ).head(1)
    worst = table.sort_values(
        [
            "roi_foot_outside_fraction",
            "sample_id",
        ],
        ascending=[False, True],
    ).head(3)

    chosen = pd.concat(
        [fixed, worst]
    ).drop_duplicates("sample_id")

    for item in chosen.to_dict("records"):
        make_preview(item, preview)

    base_mean = (
        float(
            table.baseline_foot_outside_fraction.mean()
        )
        if table.baseline_foot_outside_fraction
        .notna().any()
        else None
    )
    roi_mean = (
        float(
            table.roi_foot_outside_fraction.mean()
        )
        if table.roi_foot_outside_fraction
        .notna().any()
        else None
    )

    summary = {
        "samples": len(table),
        "fallback_videos":
            int(table.fallback.sum()),
        "videos_without_valid_sampled_feet":
            int(
                table.roi_foot_outside_fraction
                .isna().sum()
            ),
        "baseline_videos_with_feet_outside":
            int(
                table.baseline_foot_outside_fraction
                .gt(0).sum()
            ),
        "roi_videos_with_feet_outside":
            int(
                table.roi_foot_outside_fraction
                .gt(0).sum()
            ),
        "baseline_mean_foot_outside_fraction":
            base_mean,
        "roi_mean_foot_outside_fraction":
            roi_mean,
        "median_crop_area_ratio":
            float(table.crop_area_ratio.median()),
        "max_padding_area_fraction":
            float(
                table.padding_area_fraction.max()
            ),
        "preview_count":
            len(list(preview.glob("*.jpg"))),
        "note":
            "Geometric landmark audit; preview "
            "interpolation is approximate. "
            "No new model performance evaluated.",
    }

    config = {
        "spec": SPEC,
        "folds_sha256": sha(folds),
        "manifest_sha256": sha(manifest),
        "rgb_audit_sha256": sha(audit_path),
        "roi_manifest_sha256":
            sha(out / "roi_manifest.csv"),
    }

    for name, value in [
        ("summary.json", summary),
        ("config.json", config),
    ]:
        (out / name).write_text(
            json.dumps(
                value,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

    print(
        "\nLOWERBODY ROI AUDIT SUMMARY",
        flush=True,
    )
    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    print("PREVIEWS:", preview, flush=True)
    print("OUTPUT:", out, flush=True)


if __name__ == "__main__":
    main()