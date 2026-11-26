
from pathlib import Path
import os
import argparse
import csv
import fcntl
import hashlib
import json
import sys
import numpy as np
import torch

BASE = Path(os.environ.get("GLPR_CODE_ROOT", str(Path(__file__).resolve().parents[2]))).expanduser().resolve()
ROOT = Path(os.environ.get("GLPR_PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))).expanduser().resolve()
OLD = BASE / "Parkinson_Gait_Second"
OUT = ROOT / "dataset/gl_temporal_v1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "upstream"))
import extract_gait_rgb_views as views

core, roi = views.core, views.roi
OLD_TOKENS = OLD / "dataset/features/gait_joint_v2_tokens"
POSE = ROOT / "dataset/pose_mp_full_v1"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            obj, ensure_ascii=False, indent=2, allow_nan=False
        ) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def sampled_indices(n, fps):
    offsets = np.rint(
        np.arange(16) * fps / 15.0
    ).astype(np.int64)
    last = max(0, n - 1 - int(offsets[-1]))
    starts = np.unique(
        np.rint(np.linspace(0, last, 5)).astype(np.int64)
    )
    return np.minimum(
        starts[:, None] + offsets[None, :], n - 1
    )


def replay(actual, expected, name):
    if (
        actual.shape != expected.shape
        or not np.isfinite(actual).all()
    ):
        raise ValueError("Replay shape/value failure: " + name)

    a = actual.astype(float)
    b = expected.astype(float)
    absolute = float(np.abs(a - b).max())
    relative = float(
        (
            np.linalg.norm(
                (a - b).reshape(-1, 512), axis=1
            )
            / np.maximum(
                np.linalg.norm(
                    b.reshape(-1, 512), axis=1
                ),
                1e-12,
            )
        ).max()
    )

    if absolute > 0.005 or relative > 0.001:
        raise ValueError(
            f"{name}: abs={absolute}, rel={relative}"
        )
    return absolute, relative


def load_case(row, record, pose_model, pose_signature, positions):
    sid = row["sample_id"]
    path = POSE / (sid + ".npz")

    with np.load(path, allow_pickle=False) as z:
        if (
            str(z["source_sha256"].item()) != row["sha256"]
            or str(z["model_sha256"].item()) != pose_model
            or str(z["config_sha256"].item()) != pose_signature
        ):
            raise ValueError(
                "Pose source/model/config mismatch: " + sid
            )

        xy = z["landmarks"][..., :2].astype(float)
        q = z["confidence"].astype(float)
        detected = z["detected"].astype(bool)
        times = z["timestamps_s"].astype(float)
        n = len(xy)

        if (
            xy.shape != (n, 33, 2)
            or q.shape != (n, 33)
            or detected.shape != (n,)
            or times.shape != (n,)
            or n < 2
            or not np.array_equal(
                z["frame_index"], np.arange(n)
            )
            or not np.isfinite(times).all()
            or not (np.diff(times) > 0).all()
            or not np.isfinite(q).all()
            or ((q < 0) | (q > 1)).any()
        ):
            raise ValueError("Invalid pose arrays: " + sid)

    w = int(row["width"])
    h = int(row["height"])
    fps = float(row["fps_average"])

    if fps <= 0 or not np.isfinite(fps):
        raise ValueError("Invalid FPS: " + sid)

    valid = (
        detected[:, None]
        & np.isfinite(xy).all(-1)
        & (q >= 0.5)
        & (xy >= 0).all(-1)
        & (xy <= 1).all(-1)
    )

    box, fallback, support = roi.choose_box(
        xy, valid, w, h
    )
    saved = dict(
        width=w,
        height=h,
        fallback=fallback,
        crop_left=box[0],
        crop_top=box[1],
        crop_right=box[2],
        crop_bottom=box[3],
    )
    box = np.asarray(
        views.box_for(saved, "lower_tall"),
        dtype=np.int64,
    )
    ix = sampled_indices(n, fps)

    tracking = np.where(
        detected[:, None]
        & np.isfinite(xy).all(-1)
        & (xy >= 0).all(-1)
        & (xy <= 1).all(-1),
        q,
        0.0,
    )
    quality = (
        tracking[ix][:, :, 23:33]
        .mean((1, 2))
        .astype(np.float32)
    )

    return dict(
        sid=sid,
        label=int(row["label"]),
        video=Path(row["absolute_path"]),
        video_sha=row["sha256"],
        pose_sha=sha(path),
        n=n,
        fps=fps,
        box=box,
        ix=ix,
        times=times[ix[:, positions]],
        quality=quality,
        fallback=bool(fallback),
        support=int(support),
        positions=positions,
        record=record,
    )


def old_arrays(case, old_signature):
    r = case["record"]
    sid = case["sid"]
    result = {}

    for name, field in [("g", "global"), ("l", "local")]:
        if not r[field + "_path"]:
            continue

        p = Path(r[field + "_path"])
        if sha(p) != r[field + "_sha256"]:
            raise ValueError(
                "Verified old cache changed: " + str(p)
            )

        with np.load(p, allow_pickle=False) as z:
            if (
                str(z["sample_id"].item()) != sid
                or int(z["label"].item()) != case["label"]
            ):
                raise ValueError(
                    "Old identity mismatch: " + sid
                )

            if (
                int(z["decoded_frames"].item()) != case["n"]
                or not np.isclose(float(z["fps"]), case["fps"])
            ):
                raise ValueError(
                    "New pose and old visual frame counts/FPS differ: "
                    + sid
                )

            if not np.array_equal(
                z["sample_frame_indices"], case["ix"]
            ):
                raise ValueError(
                    "Old/new sampling policies differ: " + sid
                )

            result[name + "_clip"] = z["clip_features"].copy()
            if name == "l":
                result["old_box"] = z["crop_box"].copy()

    p = (
        Path(r["temporal_path"])
        if r["temporal_path"] else None
    )

    if p is not None:
        if sha(p) != r["temporal_sha256"]:
            raise ValueError(
                "Old temporal file changed: " + sid
            )

        with np.load(p, allow_pickle=False) as z:
            if (
                str(z["sample_id"].item()) != sid
                or int(z["label"].item()) != case["label"]
                or str(z["signature"].item()) != old_signature
                or str(z["global_source_sha256"].item())
                != r["global_sha256"]
                or str(z["local_source_sha256"].item())
                != r["local_sha256"]
                or not np.array_equal(
                    z["sample_frame_indices"], case["ix"]
                )
                or not np.array_equal(
                    z["nominal_input_positions"],
                    case["positions"],
                )
                or int(z["decoded_frames"]) != case["n"]
                or not np.isclose(
                    float(z["fps"]), case["fps"]
                )
                or not np.array_equal(
                    z["crop_box"], result["old_box"]
                )
            ):
                raise ValueError(
                    "Old temporal provenance mismatch: " + sid
                )

            for name, key in [
                ("g", "global_tokens"),
                ("l", "local_tokens"),
            ]:
                a = z[key].copy()
                if (
                    a.shape != (len(case["ix"]), 2, 512)
                    or a.dtype != np.float32
                    or not np.isfinite(a).all()
                ):
                    raise ValueError(
                        "Invalid old temporal arrays: " + sid
                    )

                replay(
                    a.mean(1),
                    result[name + "_clip"],
                    sid + "/" + name + "/mean",
                )
                result[name] = a

    return result


@torch.inference_mode()
def encode(
    model, transform, frames, indices, box, local, device
):
    outputs = []

    for start in range(0, len(indices), 2):
        batch = []

        for ix in indices[start:start + 2]:
            clip = [frames[int(j)] for j in ix]

            if local:
                x = views.preprocess(
                    [views.crop_rgb(f, box) for f in clip],
                    "lower_tall",
                )
            else:
                x = transform(
                    torch.from_numpy(
                        np.stack(clip)
                    ).permute(0, 3, 1, 2)
                )
            batch.append(x)

        x = torch.stack(batch).to(device)

        for layer in [
            model.stem,
            model.layer1,
            model.layer2,
            model.layer3,
            model.layer4,
        ]:
            x = layer(x)

        outputs.append(
            x.mean((-1, -2))
            .transpose(1, 2)
            .cpu()
            .numpy()
            .copy()
        )

    out = np.concatenate(outputs).astype(np.float32)

    if (
        out.shape != (len(indices), 2, 512)
        or not np.isfinite(out).all()
    ):
        raise ValueError(
            "Expected finite K x 2 x 512 visual sequence"
        )

    return out


def validate(path, case, signature):
    with np.load(path, allow_pickle=False) as z:
        if (
            str(z["sample_id"].item()) != case["sid"]
            or int(z["label"]) != case["label"]
            or str(z["signature"].item()) != signature
            or str(z["source_sha256"].item()) != case["video_sha"]
            or str(z["pose_sha256"].item()) != case["pose_sha"]
            or not np.array_equal(
                z["crop_box"], case["box"]
            )
            or not np.array_equal(
                z["sample_frame_indices"], case["ix"]
            )
            or not np.array_equal(
                z["token_times_s"], case["times"]
            )
        ):
            raise ValueError(
                "New feature cache metadata changed: "
                + case["sid"]
            )

        for key in ["global_tokens", "local_tokens"]:
            if (
                z[key].shape != (len(case["ix"]), 2, 512)
                or not np.isfinite(z[key]).all()
            ):
                raise ValueError(
                    "Invalid sequence cache: " + case["sid"]
                )

        for key in [
            "global_clip_features",
            "local_clip_features",
        ]:
            if (
                z[key].shape != (len(case["ix"]), 512)
                or not np.isfinite(z[key]).all()
            ):
                raise ValueError(
                    "Invalid clip cache: " + case["sid"]
                )

        return dict(
            sample_id=case["sid"],
            reused_global=bool(z["reused_global"]),
            reused_local=bool(z["reused_local"]),
        )


def main(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    device = torch.device(
        "cuda:0" if args.device == "cuda" else "cpu"
    )
    torch.set_num_threads(4)
    core.seed_all(42)
    print("DEVICE:", device, flush=True)

    reuse = ROOT / "metadata/fusion_reuse_v1"
    done = read_json(reuse / "complete.json")

    if not done.get("complete"):
        raise ValueError(
            "Reuse registration is incomplete"
        )

    for name, expected in done["files"].items():
        if sha(reuse / name) != expected:
            raise ValueError(
                "Reuse registration changed: " + name
            )

    for path, expected in read_json(
        reuse / "source_stats.json"
    ).items():
        st = Path(path).stat()
        if [st.st_size, st.st_mtime_ns] != expected:
            raise ValueError(
                "Source changed since registration: " + path
            )

    rows = csv_rows(ROOT / "metadata/dataset_v1.csv")

    if (
        sha(ROOT / "metadata/dataset_v1.csv")
        != done["config"]["dataset_sha256"]
    ):
        raise ValueError("Dataset manifest changed")

    if (
        sha(ROOT / "splits/v1/folds.json")
        != done["config"]["split_sha256"]
    ):
        raise ValueError("Fixed split changed")

    recs = csv_rows(reuse / "reuse_manifest.csv")

    if (
        len(rows) != 220
        or [r["sample_id"] for r in rows]
        != [r["sample_id"] for r in recs]
    ):
        raise ValueError(
            "Reuse/data identities or order differ"
        )

    old_cfg = read_json(OLD_TOKENS / "config.json")

    for path, key in [
        (Path(views.__file__), "views_sha256"),
        (Path(core.__file__), "core_sha256"),
    ]:
        if sha(path) != old_cfg[key]:
            raise ValueError(
                "Old encoder/preprocessing helper changed: "
                + str(path)
            )

    checkpoint = core.checkpoint_path(OLD)

    if sha(checkpoint) != old_cfg["checkpoint_sha256"]:
        raise ValueError(
            "Pretrained encoder weights changed"
        )

    first = next(
        r for r in recs if r["temporal_path"]
    )
    with np.load(
        first["temporal_path"], allow_pickle=False
    ) as z:
        positions = (
            z["nominal_input_positions"]
            .copy()
            .astype(np.int64)
        )

    if (
        positions.shape != (2,)
        or (positions < 0).any()
        or (positions >= 16).any()
    ):
        raise ValueError(
            "Invalid nominal temporal positions"
        )

    pcfg = read_json(POSE / "config.json")

    with np.load(
        POSE / (rows[0]["sample_id"] + ".npz"),
        allow_pickle=False,
    ) as z:
        pose_signature = str(z["config_sha256"].item())

    config = dict(
        version="gl_temporal_v1",
        program_sha256=sha(__file__),
        dataset_sha256=done["config"]["dataset_sha256"],
        checkpoint_sha256=old_cfg["checkpoint_sha256"],
        views_sha256=old_cfg["views_sha256"],
        core_sha256=old_cfg["core_sha256"],
        roi_helper_sha256=sha(Path(roi.__file__)),
        old_token_config_sha256=sha(
            OLD_TOKENS / "config.json"
        ),
        pose_config_file_sha256=sha(
            POSE / "config.json"
        ),
        pose_signature=pose_signature,
        positions=positions.tolist(),
        sampling="16 frames at 15fps, max 5 clips",
        global_shape=[112, 112],
        local_shape=[224, 112],
        cnn_frozen=True,
        temporal_pool=False,
        spatial_pool="mean_HW",
        torch=str(torch.__version__),
        torchvision=str(core.torchvision.__version__),
        device_type=args.device,
    )

    signature = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()
    config["signature"] = signature

    cases = []
    references = {}

    for i, (row, rec) in enumerate(zip(rows, recs)):
        case = load_case(
            row,
            rec,
            pcfg["model_sha256"],
            pose_signature,
            positions,
        )
        refs = old_arrays(
            case, old_cfg["signature"]
        )
        references[case["sid"]] = refs
        cases.append(case)

        if (
            (i + 1) % 20 == 0
            or i + 1 == len(rows)
        ):
            print(
                f"ROI {i+1}/{len(rows)}",
                flush=True,
            )

    compatible = sum(
        "l" in references[c["sid"]]
        and np.array_equal(
            references[c["sid"]]["old_box"],
            c["box"],
        )
        for c in cases
    )

    print(
        "ROI PLAN:",
        dict(
            samples=220,
            fallback=sum(c["fallback"] for c in cases),
            global_token_reuse_candidates=sum(
                "g" in r for r in references.values()
            ),
            local_token_reuse_candidates=compatible,
        ),
        flush=True,
    )

    if (OUT / "config.json").exists():
        if read_json(OUT / "config.json") != config:
            raise ValueError(
                "Existing new cache settings differ; "
                "preserve files and report"
            )
    else:
        if any(OUT.glob("*.npz")):
            raise ValueError(
                "Unconfigured feature files exist"
            )
        write_json(OUT / "config.json", config)

    plan = [
        dict(
            sample_id=c["sid"],
            label=c["label"],
            crop_box=c["box"].tolist(),
            clips=len(c["ix"]),
            fallback=c["fallback"],
            pose_sha256=c["pose_sha"],
        )
        for c in cases
    ]
    write_json(OUT / "roi_plan.json", plan)

    by_id = {c["sid"]: c for c in cases}

    if args.stage == "smoke":
        selected = []

        for label in range(3):
            selected.append(next(
                c["sid"]
                for c in cases
                if c["label"] == label
            ))

        pending = [
            c["sid"] for c in cases
            if "g" not in references[c["sid"]]
        ]
        selected += [
            s for s in pending if s not in selected
        ][:3]

        for c in cases:
            if len(selected) >= 6:
                break
            if c["sid"] not in selected:
                selected.append(c["sid"])
    else:
        selected = [c["sid"] for c in cases]

    model = None
    transform = (
        core.R2Plus1D_18_Weights
        .KINETICS400_V1.transforms()
    )

    def encoder():
        nonlocal model
        if model is None:
            model = (
                core.pretrained(OLD)
                .eval()
                .requires_grad_(False)
                .to(device)
            )
        return model

    replay_path = OUT / "encoder_replay.json"

    if replay_path.exists():
        saved_replay = read_json(replay_path)
        if (
            not saved_replay.get("complete")
            or saved_replay["signature"] != signature
        ):
            raise ValueError(
                "Saved encoder replay belongs to "
                "different settings"
            )
        print(
            "OLD TEMPORAL REPLAY REUSED",
            flush=True,
        )
    else:

        for label in range(3):
            c = next(
                c for c in cases
                if c["label"] == label
                and "g" in references[c["sid"]]
            )
            ref = references[c["sid"]]
            frames = core.selected_frames(
                c["video"], c["ix"], c["n"], c["fps"]
            )

            g = encode(
                encoder(),
                transform,
                frames,
                c["ix"],
                c["box"],
                False,
                device,
            )
            l = encode(
                encoder(),
                transform,
                frames,
                c["ix"],
                ref["old_box"],
                True,
                device,
            )

            replay(
                g,
                ref["g"],
                c["sid"] + "/global temporal replay",
            )
            replay(
                l,
                ref["l"],
                c["sid"] + "/local temporal replay",
            )

            print(
                "PASS OLD TEMPORAL REPLAY:",
                c["sid"],
                flush=True,
            )

        write_json(
            replay_path,
            dict(
                complete=True,
                signature=signature,
            ),
        )

    index_path = OUT / "cache_index.json"
    index = (
        read_json(index_path)
        if index_path.exists() else {}
    )
    previews = OUT / "previews"
    previews.mkdir(exist_ok=True)
    reports = []

    for i, sid in enumerate(selected, 1):
        c = by_id[sid]
        ref = references[sid]
        path = OUT / (sid + ".npz")
        frames = None

        if sid in index:
            if sha(path) != index[sid]:
                raise ValueError(
                    "New cache bytes changed: " + sid
                )

        elif path.exists():
            validate(path, c, signature)
            index[sid] = sha(path)
            write_json(index_path, index)

        else:
            rg = "g" in ref
            rl = (
                "l" in ref
                and np.array_equal(
                    ref["old_box"], c["box"]
                )
            )

            if not rg or not rl or args.stage == "smoke":
                frames = core.selected_frames(
                    c["video"],
                    c["ix"],
                    c["n"],
                    c["fps"],
                )

            g = (
                ref["g"] if rg
                else encode(
                    encoder(), transform, frames,
                    c["ix"], c["box"], False, device
                )
            )
            l = (
                ref["l"] if rl
                else encode(
                    encoder(), transform, frames,
                    c["ix"], c["box"], True, device
                )
            )

            gc = ref["g_clip"] if rg else g.mean(1)
            lc = ref["l_clip"] if rl else l.mean(1)

            tmp = path.with_suffix(".npz.tmp")

            with tmp.open("wb") as f:
                np.savez_compressed(
                    f,
                    sample_id=sid,
                    label=np.int64(c["label"]),
                    signature=signature,
                    source_sha256=c["video_sha"],
                    pose_sha256=c["pose_sha"],
                    crop_box=c["box"],
                    sample_frame_indices=c["ix"],
                    fps=c["fps"],
                    decoded_frames=c["n"],
                    nominal_input_positions=positions,
                    token_times_s=c["times"],
                    token_order=np.argsort(
                        c["times"].ravel(),
                        kind="stable",
                    ),
                    global_tokens=g,
                    local_tokens=l,
                    global_clip_features=gc,
                    local_clip_features=lc,
                    clip_quality=c["quality"],
                    reused_global=rg,
                    reused_local=rl,
                )

            tmp.replace(path)
            index[sid] = sha(path)
            write_json(index_path, index)

        result = validate(path, c, signature)
        reports.append(result)

        if (
            args.stage == "smoke"
            and not (previews / (sid + ".jpg")).exists()
        ):
            if frames is None:
                frames = core.selected_frames(
                    c["video"], c["ix"], c["n"], c["fps"]
                )

            views.preview(
                frames,
                c["ix"],
                c["box"],
                "lower_tall",
                previews / (sid + ".jpg"),
            )

        if (
            i % 10 == 0
            or i == len(selected)
            or args.stage == "smoke"
        ):
            print(
                f"FEATURE {i}/{len(selected)} {sid}; "
                f"reuse_global={result['reused_global']}; "
                f"reuse_local={result['reused_local']}",
                flush=True,
            )

    if (
        args.stage == "prepare"
        and set(index) != set(by_id)
    ):
        raise ValueError(
            "Incomplete 220-person feature coverage"
        )

    summary = dict(
        stage=args.stage,
        processed=len(reports),
        cache_samples=len(index),
        reused_global=sum(
            r["reused_global"] for r in reports
        ),
        reused_local=sum(
            r["reused_local"] for r in reports
        ),
        all_220_complete=set(index) == set(by_id),
        classifier_trained=False,
        outer_test_evaluated=False,
    )

    write_json(
        OUT / (args.stage + "_complete.json"),
        dict(
            summary,
            index_sha256=sha(index_path),
        ),
    )

    print(
        "\nSUMMARY:",
        json.dumps(
            summary, ensure_ascii=False, indent=2
        ),
        flush=True,
    )
    print("PREVIEWS:", previews, flush=True)
    print("OUTPUT:", OUT, flush=True)
    print(
        "SMOKE COMPLETE"
        if args.stage == "smoke"
        else "PREPARE COMPLETE",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["smoke", "prepare"],
        required=True,
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda",
    )
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    with (OUT / "worker.lock").open("a") as lock:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
        main(args)
