from pathlib import Path
import os
import argparse
import csv
import hashlib
import importlib.metadata
import json
import shutil
import time
import urllib.request
import zipfile
import numpy as np
import pandas as pd
import mediapipe as mp
from decord import VideoReader, cpu
from PIL import Image, ImageDraw

BASE = Path(os.environ.get("GLPR_CODE_ROOT", str(Path(__file__).resolve().parents[2]))).expanduser().resolve()
PROJECT = Path(os.environ.get("GLPR_PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))).expanduser().resolve()
OLD = BASE / "Parkinson_Gait_Second"
CACHE = PROJECT / "dataset/pose_mp_full_v1"

MODEL_SHA = "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/1/"
    "pose_landmarker_full.task"
)

CORE = [11, 12, 23, 24]
WRISTS = [15, 16]
ANKLES = [27, 28]
EDGES = [
    (11,12), (11,23), (12,24), (23,24),
    (11,13), (13,15), (12,14), (14,16),
    (23,25), (25,27), (24,26), (26,28),
    (27,29), (29,31), (27,31),
    (28,30), (30,32), (28,32),
]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, obj):
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def prepare_model():
    target = PROJECT / "weights/pose_landmarker_full.task"
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.is_file():
        if digest(target) != MODEL_SHA:
            raise RuntimeError(
                f"已有姿态权重与固定版本不符：{target}"
            )
        return target

    print("查找可复用的MediaPipe模型资源……", flush=True)
    candidates = [
        BASE / "pose_landmarker_full.task",
        BASE / "models/pose_landmarker_full.task",
    ]
    if OLD.is_dir():
        candidates += sorted(
            OLD.rglob("pose_landmarker_full.task")
        )

    for path in candidates:
        if path.is_file() and digest(path) == MODEL_SHA:
            shutil.copy2(path, target)
            print("已复用模型：", path, flush=True)
            return target

    print("下载官方Pose Landmarker full模型……", flush=True)
    partial = target.with_suffix(".task.part")
    with urllib.request.urlopen(
        MODEL_URL, timeout=60
    ) as response, partial.open("wb") as output:
        shutil.copyfileobj(
            response, output, length=1024*1024
        )

    if digest(partial) != MODEL_SHA:
        raise RuntimeError(
            "姿态模型SHA256校验失败，未使用该文件"
        )
    with zipfile.ZipFile(partial) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("姿态模型压缩包损坏")

    partial.replace(target)
    print("模型下载完成，SHA256校验通过。", flush=True)
    return target


def make_options(model):
    return mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(model),
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )


def extract(row, model, config_hash):
    path = Path(row["absolute_path"])
    if digest(path) != row["sha256"]:
        raise RuntimeError("原始视频与固定清单不一致")

    target = CACHE / (row["sample_id"] + ".npz")

    if target.is_file():
        with np.load(target, allow_pickle=False) as saved:
            data = {
                key: saved[key].copy()
                for key in saved.files
            }
        if (
            str(data["source_sha256"]) != row["sha256"]
            or str(data["config_sha256"]) != config_hash
        ):
            raise RuntimeError(
                "已有骨架缓存来源或配置不一致，停止复用"
            )
        return data, True, 0.0

    begin = time.perf_counter()
    reader = VideoReader(
        str(path), ctx=cpu(0),
        num_threads=1, fault_tol=0.001,
    )
    n = len(reader)
    pts = np.asarray(
        reader.get_frame_timestamp(list(range(n))),
        dtype=np.float64,
    )[:, 0]

    if (
        n < 2 or not np.isfinite(pts).all()
        or np.any(np.diff(pts) <= 0)
    ):
        raise RuntimeError("解码时间戳无效")

    pts -= pts[0]
    milliseconds = np.rint(pts*1000).astype(np.int64)
    if np.any(np.diff(milliseconds) <= 0):
        raise RuntimeError("毫秒时间戳不严格递增")

    xyz = np.full((n, 33, 3), np.nan, dtype=np.float32)
    visibility = np.full((n, 33), np.nan, dtype=np.float32)
    presence = np.full((n, 33), np.nan, dtype=np.float32)
    detected = np.zeros(n, dtype=bool)

    with mp.tasks.vision.PoseLandmarker.create_from_options(
        make_options(model)
    ) as estimator:
        for start in range(0, n, 32):
            pixels = reader.get_batch(
                list(range(start, min(start+32, n)))
            ).asnumpy()

            for offset, frame in enumerate(pixels):
                index = start + offset
                if frame.shape != (224, 224, 3):
                    raise RuntimeError(
                        f"图像尺寸不符：{frame.shape}"
                    )

                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(frame),
                )
                result = estimator.detect_for_video(
                    image, int(milliseconds[index])
                )

                if result.pose_landmarks:
                    points = result.pose_landmarks[0]
                    if len(points) != 33:
                        raise RuntimeError(
                            f"关键点数量不符：{len(points)}"
                        )

                    detected[index] = True
                    for j, point in enumerate(points):
                        xyz[index, j] = [
                            point.x, point.y, point.z
                        ]
                        visibility[index, j] = (
                            np.nan if point.visibility is None
                            else point.visibility
                        )
                        presence[index, j] = (
                            np.nan if point.presence is None
                            else point.presence
                        )

            if (
                start + len(pixels) == n
                or (start//32 + 1) % 10 == 0
            ):
                print(
                    f"  {row['sample_id']}："
                    f"{start+len(pixels)}/{n}帧",
                    flush=True,
                )

    confidence = np.clip(
        np.nan_to_num(
            np.fmin(visibility, presence),
            nan=0.0, posinf=0.0, neginf=0.0,
        ),
        0, 1,
    )
    in_frame = (
        np.isfinite(xyz[:, :, :2]).all(-1)
        & (xyz[:, :, :2] >= 0).all(-1)
        & (xyz[:, :, :2] <= 1).all(-1)
    )

    data = dict(
        landmarks=xyz,
        visibility=visibility,
        presence=presence,
        confidence=confidence,
        detected=detected,
        in_frame=in_frame,
        timestamps_s=pts,
        timestamp_ms=milliseconds,
        frame_index=np.arange(n, dtype=np.int32),
        source_sha256=np.asarray(row["sha256"]),
        model_sha256=np.asarray(MODEL_SHA),
        config_sha256=np.asarray(config_hash),
    )

    partial = target.with_suffix(".npz.part")
    with partial.open("wb") as output:
        np.savez_compressed(output, **data)

    with np.load(partial, allow_pickle=False) as check:
        if (
            check["landmarks"].shape != (n, 33, 3)
            or len(check["timestamps_s"]) != n
        ):
            raise RuntimeError("骨架缓存读取校验失败")

    partial.replace(target)
    return data, False, time.perf_counter()-begin


def quality(data):
    good = (
        (data["confidence"] >= 0.5)
        & data["in_frame"]
        & data["detected"][:, None]
    )
    return dict(
        frames=len(good),
        detected_rate=float(data["detected"].mean()),
        core_valid_rate=float(good[:, CORE].all(1).mean()),
        both_wrists_rate=float(good[:, WRISTS].all(1).mean()),
        both_ankles_rate=float(good[:, ANKLES].all(1).mean()),
        confidence_mean=float(data["confidence"].mean()),
    )


def preview(row, data):
    n = len(data["timestamps_s"])
    indices = [
        round((n-1)*fraction)
        for fraction in [0.25, 0.5, 0.75]
    ]
    reader = VideoReader(
        row["absolute_path"], ctx=cpu(0),
        num_threads=1, fault_tol=0.001,
    )
    pixels = reader.get_batch(indices).asnumpy()
    canvas = Image.new("RGB", (672, 260), "white")

    for column, index in enumerate(indices):
        image = Image.fromarray(pixels[column])
        draw = ImageDraw.Draw(image)
        xy = data["landmarks"][index, :, :2]
        good = (
            (data["confidence"][index] >= 0.5)
            & data["in_frame"][index]
        )

        for left, right in EDGES:
            if good[left] and good[right]:
                a = tuple((xy[left]*223).astype(int))
                b = tuple((xy[right]*223).astype(int))
                draw.line(
                    [a, b], fill=(0, 220, 100), width=2
                )

        for j in range(11, 33):
            if data["in_frame"][index, j]:
                x, y = (xy[j]*223).astype(int)
                color = (
                    (0, 180, 255) if good[j]
                    else (255, 130, 0)
                )
                draw.ellipse(
                    (x-2, y-2, x+2, y+2), fill=color
                )

        if not data["detected"][index]:
            draw.text(
                (5, 5), "NO POSE", fill=(255, 0, 0)
            )

        canvas.paste(image, (column*224, 36))
        header = ImageDraw.Draw(canvas)
        header.text(
            (column*224+4, 3),
            row["sample_id"].replace("PDGait_", ""),
            fill="black",
        )
        header.text(
            (column*224+4, 18),
            f"f={index} t={data['timestamps_s'][index]:.2f}s",
            fill="black",
        )

    return canvas


def save_sheet(images, destination):
    sheet = Image.new(
        "RGB", (672, 260*len(images)), "white"
    )
    for index, image in enumerate(images):
        sheet.paste(image, (0, 260*index))
    sheet.save(destination, quality=92)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=["pilot", "all"], default="pilot"
    )
    parser.add_argument("--run-root", required=True)
    args = parser.parse_args()

    root = Path(args.run_root)
    root.mkdir(parents=True, exist_ok=False)
    (root / "qa").mkdir()
    shutil.copy2(__file__, root / "extraction_script.py")

    print(
        "MediaPipe版本：",
        importlib.metadata.version("mediapipe"),
        flush=True,
    )
    print("MediaPipe导入路径：", mp.__file__, flush=True)

    if (
        not hasattr(mp, "tasks")
        or not hasattr(mp.tasks, "vision")
        or not hasattr(mp.tasks.vision, "PoseLandmarker")
    ):
        raise RuntimeError(
            "当前MediaPipe未提供所需Tasks接口，"
            "请把完整输出发回来。"
        )

    manifest = json.loads(
        (PROJECT / "splits/v1/folds.json").read_text(
            encoding="utf-8"
        )
    )
    if digest(manifest["dataset_csv"]) != manifest["dataset_sha256"]:
        raise RuntimeError("正式数据清单发生变化")

    with Path(manifest["dataset_csv"]).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    assert [r["sample_id"] for r in rows] == [
        r["sample_id"] for r in manifest["samples"]
    ]

    train_ids = manifest["folds"][0]["inner"][0]["train"]
    selected = []
    for label in [0, 1, 2]:
        group = sorted(
            [
                i for i in train_ids
                if int(rows[i]["label"]) == label
            ],
            key=lambda i: float(rows[i]["duration_s"]),
        )
        selected.extend([
            group[0], group[len(group)//2], group[-1]
        ])

    selected = (
        list(dict.fromkeys(selected))
        if args.stage == "pilot"
        else list(range(len(rows)))
    )
    if args.stage == "pilot":
        assert set(selected).issubset(train_ids)

    model = prepare_model()

    with mp.tasks.vision.PoseLandmarker.create_from_options(
        make_options(model)
    ) as checker:
        test_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.zeros((224, 224, 3), dtype=np.uint8),
        )
        checker.detect_for_video(test_image, 0)
    print("姿态模型CPU前向检查通过。", flush=True)

    config = dict(
        schema="mediapipe_full_v1",
        mediapipe=importlib.metadata.version("mediapipe"),
        code_sha256=digest(__file__),
        api="tasks.vision.PoseLandmarker",
        model_sha256=MODEL_SHA,
        mode="VIDEO",
        delegate="CPU",
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        score=(
            "fmin(visibility,presence); available one if the "
            "other is missing; zero if both missing"
        ),
        missing_coordinates="NaN",
        additional_smoothing=False,
        native_frames_preserved=True,
    )
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()

    CACHE.mkdir(parents=True, exist_ok=True)
    config_path = CACHE / "config.json"
    if (
        config_path.exists()
        and json.loads(
            config_path.read_text(encoding="utf-8")
        ) != config
    ):
        raise RuntimeError(
            "已有骨架缓存配置不同，请把提示发回来。"
        )

    save_json(config_path, config)
    save_json(
        root / "config.json",
        dict(
            **config,
            stage=args.stage,
            selected_sample_ids=[
                rows[i]["sample_id"] for i in selected
            ],
        ),
    )

    print("骨架缓存目录：", CACHE, flush=True)
    print(
        f"开始{args.stage}：{len(selected)}个视频，"
        "保留原始帧及时间戳。",
        flush=True,
    )

    results, errors, images, pages = [], [], [], []
    fresh_frames, elapsed = 0, 0.0

    for position, index in enumerate(selected, 1):
        row = rows[index]
        print(
            f"\n[{position}/{len(selected)}] "
            f"{row['relative_path']}",
            flush=True,
        )
        try:
            data, cached, seconds = extract(
                row, model, config_hash
            )
            item = dict(
                sample_id=row["sample_id"],
                label=int(row["label"]),
                cached=cached,
                seconds=seconds,
                **quality(data),
            )
            image = preview(row, data)
            results.append(item)

            if not cached:
                fresh_frames += item["frames"]
                elapsed += seconds

            images.append(image)
            print(
                json.dumps(item, ensure_ascii=False),
                flush=True,
            )

            if (
                len(images) == 20
                or position == len(selected)
            ):
                destination = root / "qa" / (
                    f"contact_sheet_{len(pages)+1:02}.jpg"
                )
                save_sheet(images, destination)
                pages.append(str(destination))
                images = []

        except Exception as error:
            message = dict(
                sample_id=row["sample_id"],
                error=f"{type(error).__name__}: {error}",
            )
            errors.append(message)
            print(
                "视频处理出错：",
                json.dumps(message, ensure_ascii=False),
                flush=True,
            )

    if images:
        destination = root / "qa" / (
            f"contact_sheet_{len(pages)+1:02}.jpg"
        )
        save_sheet(images, destination)
        pages.append(str(destination))

    pd.DataFrame(results).to_csv(
        root / "quality.csv", index=False
    )

    report = dict(
        stage=args.stage,
        requested=len(selected),
        successful=len(results),
        errors=errors,
        fresh_frames=fresh_frames,
        measured_fps=(
            fresh_frames/elapsed if elapsed > 0 else None
        ),
        quality=results,
        qa_images=pages,
        cache_dir=str(CACHE),
        config_sha256=config_hash,
        classification_training_performed=False,
    )

    save_json(root / "summary.json", report)
    save_json(
        PROJECT / "metadata" / f"step07_pose_{args.stage}.json",
        dict(
            run_root=str(root),
            summary=str(root / "summary.json"),
        ),
    )

    print("\n========== 骨架提取结果 ==========", flush=True)
    print(
        json.dumps(report, ensure_ascii=False, indent=2),
        flush=True,
    )

    if errors:
        raise SystemExit(2)

    print(
        "骨架试提取完成，请把以上输出发回来。",
        flush=True,
    )


if __name__ == "__main__":
    main()
