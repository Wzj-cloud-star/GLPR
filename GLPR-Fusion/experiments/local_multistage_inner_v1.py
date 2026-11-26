from pathlib import Path
import argparse
import fcntl
import hashlib
import inspect
import json
import shutil
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


C_VALUES = (0.1, 1.0, 10.0, 100.0)
GAMMA_FACTORS = (0.0625, 0.25, 1.0, 4.0)

MODES = (
    "l4_motion", "l4_state", "g4_state",
    "l3_fine", "l3_coarse", "l3_shuffle",
    "l2_fine", "l2_coarse", "l2_shuffle",
    "mix_l4_g4", "mix_l3_g4", "mix_l2_g4",
)

PAIRS = (
    ("l2_fine", "l2_coarse"),
    ("l2_fine", "l2_shuffle"),
    ("l3_fine", "l3_coarse"),
    ("l3_fine", "l3_shuffle"),
    ("l2_fine", "l4_motion"),
    ("l3_fine", "l4_motion"),
    ("mix_l2_g4", "l2_fine"),
    ("mix_l3_g4", "l3_fine"),
    ("mix_l4_g4", "l4_motion"),
)


def pooled_state(x):
    values = np.asarray(x, dtype=np.float64).mean(axis=1)
    return np.concatenate([
        values.mean(axis=0),
        values.std(axis=0),
    ])


def motion_descriptor(x, sid, variant="fine"):
    x = np.asarray(x, dtype=np.float64).copy()

    if variant == "coarse":
        k, t, c = x.shape
        assert t % 2 == 0
        x = x.reshape(k, 2, t // 2, c).mean(axis=2)

    elif variant == "shuffle":
        for j in range(len(x)):
            seed = int(
                hashlib.sha256(
                    f"early-v1/{sid}/{x.shape[1]}/{j}".encode()
                ).hexdigest()[:16],
                16,
            )

            order = np.random.default_rng(
                seed
            ).permutation(x.shape[1])

            if np.array_equal(
                order, np.arange(len(order))
            ):
                order = np.roll(order, 1)

            x[j] = x[j, order]

    mean = x.mean(axis=1)

    scale = np.sqrt(
        np.mean(mean * mean, axis=-1)
    ).clip(1e-6)

    difference = (
        np.diff(x, axis=1)
        / scale[:, None, None]
    )

    difference = difference.reshape(
        -1, x.shape[-1]
    )

    return np.concatenate([
        difference.mean(axis=0),
        np.abs(difference).mean(axis=0),
        difference.std(axis=0),
    ])


def extraction(
    torch, prep, base, rows, data,
    cache, device_name,
):
    cache.mkdir(parents=True, exist_ok=True)

    old_cfg = json.loads(
        (base.FEATURE_ROOT / "config.json").read_text(
            encoding="utf-8"
        )
    )

    old_index = json.loads(
        (base.FEATURE_ROOT / "cache_index.json").read_text(
            encoding="utf-8"
        )
    )

    assert (
        base.sha256_file(prep.core.__file__)
        == old_cfg["core_sha256"]
    )

    assert (
        base.sha256_file(prep.views.__file__)
        == old_cfg["views_sha256"]
    )

    expected = {
        "local_l2_tokens": (8, 128),
        "local_l3_tokens": (4, 256),
        "local_l4_tokens": (2, 512),
    }

    cfg = {
        "version": "local_multistage_features_v1",
        "dataset_sha256": base.sha256_file(base.CSV_PATH),
        "old_cache_index_sha256": base.sha256_file(
            base.FEATURE_ROOT / "cache_index.json"
        ),
        "checkpoint_sha256": old_cfg["checkpoint_sha256"],
        "preparation_sha256": base.sha256_file(
            prep.__file__
        ),
        "core_sha256": old_cfg["core_sha256"],
        "views_sha256": old_cfg["views_sha256"],
        "extractor_sha256": hashlib.sha256(
            inspect.getsource(extraction).encode()
        ).hexdigest(),
        "expected_shapes": expected,
        "torch_version": str(torch.__version__),
        "torchvision_version": str(
            prep.core.torchvision.__version__
        ),
        "sampling": "reuse exact original frame indices and ROI",
        "spatial_pool": "mean_HW",
        "precision": "float32",
        "cnn_frozen": True,
    }

    signature = base.config_hash(cfg)
    cfg["signature"] = signature


    cfg = json.loads(json.dumps(cfg))

    config_path = cache / "config.json"

    if config_path.is_file():
        assert json.loads(
            config_path.read_text(encoding="utf-8")
        ) == cfg, (
            "Extraction configuration changed; "
            "choose a NEW cache-root"
        )

    else:
        assert not [
            p for p in cache.iterdir()
            if p.name != "worker.lock"
        ], "Unconfigured nonempty cache"

        base.write_json(config_path, cfg)

        shutil.copyfile(
            __file__, cache / "source_program.py"
        )

        shutil.copyfile(
            prep.__file__,
            cache / "source_preparation.py",
        )

    index_path = cache / "cache_index.json"

    index = (
        json.loads(
            index_path.read_text(encoding="utf-8")
        )
        if index_path.is_file()
        else {}
    )

    model = None
    handles = []
    captured = {"l2": [], "l3": []}

    transform = (
        prep.core.R2Plus1D_18_Weights
        .KINETICS400_V1.transforms()
    )

    reports = []
    started = time.time()

    try:
        for i, (row, item) in enumerate(
            zip(rows, data)
        ):
            sid = row["sample_id"]
            target = cache / (sid + ".npz")

            if sid in index:
                assert (
                    target.is_file()
                    and base.sha256_file(target) == index[sid]
                ), "New feature bytes changed: " + sid

            if not target.is_file():
                assert (
                    base.sha256_file(
                        Path(row["absolute_path"])
                    ) == row["sha256"]
                ), "Source video changed: " + sid

                if model is None:
                    device = torch.device(device_name)

                    if device.type == "cuda":
                        assert torch.cuda.is_available(), (
                            "CUDA unavailable; select an "
                            "available GPU or use --device cpu"
                        )

                        free, _ = torch.cuda.mem_get_info(
                            device
                        )

                        assert free >= 8 * 1024**3, (
                            "Less than 8 GiB free GPU memory"
                        )

                        print(
                            "ENCODER GPU:",
                            torch.cuda.get_device_name(device),
                            flush=True,
                        )

                    checkpoint = prep.core.checkpoint_path(
                        prep.OLD
                    )

                    assert Path(checkpoint).is_file(), (
                        "Existing pretrained checkpoint is missing"
                    )

                    assert (
                        base.sha256_file(checkpoint)
                        == old_cfg["checkpoint_sha256"]
                    ), "Pretrained checkpoint changed"

                    prep.core.seed_all(42)

                    model = (
                        prep.core.pretrained(prep.OLD)
                        .eval()
                        .requires_grad_(False)
                        .to(device)
                    )

                    for name, layer in (
                        ("l2", model.layer2),
                        ("l3", model.layer3),
                    ):
                        def hook(
                            module,
                            inputs,
                            output,
                            name=name,
                        ):
                            values = (
                                output.detach()
                                .mean((-1, -2))
                                .transpose(1, 2)
                                .cpu()
                                .numpy()
                                .copy()
                            )

                            captured[name].append(values)

                        handles.append(
                            layer.register_forward_hook(hook)
                        )

                source = base.FEATURE_ROOT / (sid + ".npz")

                with np.load(
                    source, allow_pickle=False
                ) as z:
                    indices = z[
                        "sample_frame_indices"
                    ].copy()

                    box = z["crop_box"].copy()
                    n = int(z["decoded_frames"].item())
                    fps = float(z["fps"].item())
                    reference = z["local_tokens"].copy()

                print(
                    f"EXTRACT {i+1}/220 {sid}, "
                    f"clips={len(indices)}",
                    flush=True,
                )

                frames = prep.core.selected_frames(
                    Path(row["absolute_path"]),
                    indices,
                    n,
                    fps,
                )

                for values in captured.values():
                    values.clear()

                last = prep.encode(
                    model,
                    transform,
                    frames,
                    indices,
                    box,
                    True,
                    device,
                )

                absolute, relative = prep.replay(
                    last,
                    reference,
                    sid + "/local_l4",
                )

                arrays = {
                    "local_l2_tokens": np.concatenate(
                        captured["l2"]
                    ).astype(np.float32),
                    "local_l3_tokens": np.concatenate(
                        captured["l3"]
                    ).astype(np.float32),
                    "local_l4_tokens": last.astype(
                        np.float32
                    ),
                }

                for name, shape in expected.items():
                    assert (
                        arrays[name].shape
                        == (len(indices),) + shape
                        and np.isfinite(arrays[name]).all()
                    ), "Unexpected stage tensor: " + name

                temporary = target.with_suffix(".npz.tmp")

                with temporary.open("wb") as f:
                    np.savez_compressed(
                        f,
                        sample_id=sid,
                        signature=signature,
                        source_feature_sha256=old_index[sid],
                        source_video_sha256=row["sha256"],
                        replay_max_abs=absolute,
                        replay_max_rel=relative,
                        device_type=device_name,
                        **arrays,
                    )

                temporary.replace(target)
                del frames, arrays

            with np.load(
                target, allow_pickle=False
            ) as z:
                assert (
                    str(z["sample_id"].item()) == sid
                    and str(z["signature"].item()) == signature
                )

                assert (
                    str(z["source_feature_sha256"].item())
                    == old_index[sid]
                )

                for name, shape in expected.items():
                    assert (
                        z[name].shape
                        == (len(item["g"]),) + shape
                        and np.isfinite(z[name]).all()
                    )

                reports.append({
                    "sample_id": sid,
                    "max_abs": float(
                        z["replay_max_abs"].item()
                    ),
                    "max_rel": float(
                        z["replay_max_rel"].item()
                    ),
                })

            if sid not in index:
                index[sid] = base.sha256_file(target)
                base.write_json(index_path, index)

            if i == 0 or (i + 1) % 10 == 0 or i == 219:
                print(
                    f"FEATURE PROGRESS {i+1}/220 "
                    f"elapsed={(time.time()-started)/60:.1f}min "
                    "l2=(K,8,128) l3=(K,4,256) "
                    "l4 replay PASS",
                    flush=True,
                )

    finally:
        for handle in handles:
            handle.remove()

        if model is not None:
            model.cpu()
            del model

            if device_name == "cuda":
                torch.cuda.empty_cache()

    assert set(index) == {
        row["sample_id"] for row in rows
    }

    summary = {
        "samples": len(index),
        "max_replay_abs": max(
            r["max_abs"] for r in reports
        ),
        "max_replay_rel": max(
            r["max_rel"] for r in reports
        ),
        "index_sha256": base.sha256_file(index_path),
        "current_cache_pass_seconds": (
            time.time() - started
        ),
        "signature": signature,
    }

    base.write_json(
        cache / "complete.json", summary
    )

    print(
        "FEATURE EXTRACTION COMPLETE:",
        summary,
        flush=True,
    )

    return summary


def build_blocks(data, cache):
    samples = []

    for item in data:
        sid = item["sample_id"]

        result = {
            "l4_motion": motion_descriptor(
                item["l"], sid
            ),
            "l4_state": pooled_state(item["l"]),
            "g4_state": pooled_state(item["g"]),
        }

        with np.load(
            cache / (sid + ".npz"),
            allow_pickle=False,
        ) as z:
            for stage in ("l2", "l3"):
                x = z[f"local_{stage}_tokens"]

                result[stage + "_fine"] = (
                    motion_descriptor(x, sid)
                )

                result[stage + "_coarse"] = (
                    motion_descriptor(x, sid, "coarse")
                )

                result[stage + "_shuffle"] = (
                    motion_descriptor(x, sid, "shuffle")
                )

        samples.append(result)

    return {
        name: np.stack([
            sample[name] for sample in samples
        ])
        for name in samples[0]
    }


def scaled_blocks(blocks, train, val):
    scaled = {}

    for name, x in blocks.items():
        scaler = StandardScaler().fit(x[train])
        a = scaler.transform(x[train])
        b = scaler.transform(x[val])

        variance = float(a.var())

        gamma = (
            1.0 / (a.shape[1] * variance)
            if variance > 0 else 1.0
        )

        scaled[name] = (a, b, gamma)

    return scaled


def kernels(scaled, factor):
    train = {}
    val = {}

    for name, (a, b, gamma) in scaled.items():
        train[name] = rbf_kernel(
            a, a, gamma=gamma * factor
        )

        val[name] = rbf_kernel(
            b, a, gamma=gamma * factor
        )

    for values in (train, val):
        for stage in ("l2", "l3", "l4"):
            key = (
                stage + "_fine"
                if stage != "l4"
                else "l4_motion"
            )

            values["mix_" + stage + "_g4"] = (
                0.8 * values[key]
                + 0.2 * values["g4_state"]
            )

    return train, val


def inner_search(
    base, util, blocks, labels,
    manifest, cache, root, feature_summary,
):
    root.mkdir(parents=True, exist_ok=True)

    config = {
        "version": "local_multistage_inner_v1",
        "models": MODES,
        "C_values": C_VALUES,
        "gamma_factors": GAMMA_FACTORS,
        "local_context_weights": [0.8, 0.2],
        "cache_index_sha256": base.sha256_file(
            cache / "cache_index.json"
        ),
        "dataset_sha256": base.sha256_file(
            base.CSV_PATH
        ),
        "fold_sha256": base.sha256_file(
            base.FOLD_PATH
        ),
        "program_sha256": base.sha256_file(__file__),
        "base_sha256": base.sha256_file(
            base.__file__
        ),
        "utilities_sha256": base.sha256_file(
            util.__file__
        ),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "python_version": sys.version,
        "outer_test_evaluated": False,
    }

    config["fingerprint"] = base.config_hash(config)
    config_path = root / "config.json"

    if config_path.is_file():
        old = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        assert (
            old["fingerprint"]
            == config["fingerprint"]
        ), (
            "Classifier configuration changed; "
            "choose a NEW run-root"
        )

    else:
        assert not [
            p for p in root.iterdir()
            if p.name != "worker.lock"
        ], "Unconfigured nonempty run-root"

        base.write_json(config_path, config)

        shutil.copyfile(
            __file__, root / "source_program.py"
        )

    records = []
    selected = []

    total = (
        5 * 3
        * len(GAMMA_FACTORS)
        * len(MODES)
        * len(C_VALUES)
    )

    completed = 0
    started = time.time()

    for outer, fold in enumerate(manifest["folds"]):
        for inner, split in enumerate(fold["inner"]):
            train = np.asarray(
                split["train"], dtype=int
            )

            val = np.asarray(
                split["val"], dtype=int
            )

            scaled = scaled_blocks(
                blocks, train, val
            )

            for factor in GAMMA_FACTORS:
                done = (
                    root
                    / f"outer_{outer}"
                    / f"inner_{inner}"
                    / f"gamma_{factor:g}"
                    / "results.json"
                )

                if done.is_file():
                    current = json.loads(
                        done.read_text(encoding="utf-8")
                    )["results"]

                    assert len(current) == (
                        len(MODES) * len(C_VALUES)
                    )

                else:
                    kernel_train, kernel_val = kernels(
                        scaled, factor
                    )

                    current = []

                    for mode in MODES:
                        for c in C_VALUES:
                            model = SVC(
                                C=c,
                                kernel="precomputed",
                            ).fit(
                                kernel_train[mode],
                                labels[train],
                            )

                            prediction = model.predict(
                                kernel_val[mode]
                            ).astype(int)

                            current.append({
                                "outer": outer,
                                "inner": inner,
                                "model": mode,
                                "C": c,
                                "gamma_factor": factor,
                                "macro_f1": float(
                                    f1_score(
                                        labels[val],
                                        prediction,
                                        average="macro",
                                        zero_division=0,
                                    )
                                ),
                                "val_indices": val.tolist(),
                                "predictions": (
                                    prediction.tolist()
                                ),
                            })

                    base.write_json(
                        done, {"results": current}
                    )

                records.extend(current)
                completed += len(current)

                print(
                    f"INNER PROGRESS {completed}/{total} "
                    f"outer={outer} inner={inner} "
                    f"gamma={factor:g} "
                    f"elapsed={time.time()-started:.1f}s",
                    flush=True,
                )

        for mode in MODES:
            options = []

            for factor in GAMMA_FACTORS:
                for c in C_VALUES:
                    matching = [
                        record
                        for record in records
                        if record["outer"] == outer
                        and record["model"] == mode
                        and record["C"] == c
                        and record["gamma_factor"] == factor
                    ]

                    assert len(matching) == 3

                    score = float(np.mean([
                        record["macro_f1"]
                        for record in matching
                    ]))

                    options.append(
                        (score, c, factor, matching)
                    )

            score, c, factor, matching = sorted(
                options,
                key=lambda x: (-x[0], x[1], x[2]),
            )[0]

            indices = np.concatenate([
                record["val_indices"]
                for record in matching
            ]).astype(int)

            prediction = np.concatenate([
                record["predictions"]
                for record in matching
            ]).astype(int)

            assert sorted(indices.tolist()) == sorted(
                map(int, fold["trainval"])
            )

            selected.append({
                "outer": outer,
                "model": mode,
                "C": c,
                "gamma_factor": factor,
                "mean_inner_macro_f1": score,
                "pooled_inner_accuracy": float(
                    accuracy_score(
                        labels[indices],
                        prediction,
                    )
                ),
            })

        util.save_csv(
            root / "selected_inner_results.csv",
            selected,
        )

    util.save_csv(
        root / "all_inner_results.csv",
        [
            {
                key: value
                for key, value in record.items()
                if key not in (
                    "predictions", "val_indices"
                )
            }
            for record in records
        ],
    )

    df = pd.DataFrame(selected)

    summary = df.groupby(
        "model", sort=False
    )[
        [
            "mean_inner_macro_f1",
            "pooled_inner_accuracy",
        ]
    ].mean()

    pivot = df.pivot(
        index="outer",
        columns="model",
        values="mean_inner_macro_f1",
    )

    comparison = pd.DataFrame({
        f"{model_a} - {model_b}": (
            pivot[model_a] - pivot[model_b]
        )
        for model_a, model_b in PAIRS
    })

    text = "\n".join([
        "LOCAL_MULTISTAGE_INNER_REPORT_BEGIN",
        f"Run: {root}",
        f"Feature cache: {cache}",
        (
            "INNER DEVELOPMENT ONLY; hyperparameter-selected "
            "scores are optimistic, not test performance."
        ),
        (
            "No new outer-test predictions. "
            "The five outer training pools overlap."
        ),
        (
            "Sampling, ROI, pretrained weights and image "
            "preprocessing unchanged. Earlier layers have "
            "different semantics AND time resolution."
        ),
        (
            "Within-layer coarse/shuffle controls assess "
            "the explicit use of temporal order, not "
            "clinical gait-cycle measurement."
        ),
        (
            "Mixed kernels are fixed 80% local and 20% "
            "global context, not a learned attention module."
        ),
        "\nFEATURE REPLAY SUMMARY:",
        json.dumps(
            feature_summary,
            ensure_ascii=False,
            indent=2,
        ),
        "\nSELECTED INNER PARAMETERS:",
        df.to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}",
        ),
        "\nMEAN DEVELOPMENT SCORES:",
        summary.to_string(
            float_format=lambda x: f"{x:.5f}",
        ),
        "\nWITHIN-POOL INNER SCORE DIFFERENCES:",
        comparison.to_string(
            float_format=lambda x: f"{x:+.5f}",
        ),
        "LOCAL_MULTISTAGE_INNER_REPORT_END",
    ])

    (root / "report.txt").write_text(
        text, encoding="utf-8"
    )

    print("\n" + text, flush=True)

    base.write_json(
        root / "COMPLETE.json",
        {
            "fits": completed,
            "seconds": time.time() - started,
            "outer_test_evaluated": False,
        },
    )

    print(
        "全部特征提取和内层验证完成。",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda",
    )

    parser.add_argument(
        "--cache-root", required=True
    )

    parser.add_argument(
        "--run-root", required=True
    )

    args = parser.parse_args()

    import torch
    import train_gl_interaction_v1_1 as base
    import run_quality_fusion_v2_batch as util
    import prepare_gl_temporal_v1 as prep

    assert (
        Path(prep.ROOT).resolve()
        == Path(base.PROJECT).resolve()
    ), "Wrong preparation module"

    torch.set_num_threads(4)

    if args.device == "cuda":
        import os

        assert "3" not in os.environ.get(
            "CUDA_VISIBLE_DEVICES", ""
        ).split(","), "GPU 3 is excluded for this project"

    cache = Path(args.cache_root)
    root = Path(args.run_root)

    if not cache.is_absolute():
        cache = base.PROJECT / cache

    if not root.is_absolute():
        root = base.PROJECT / root

    rows, labels, data, manifest = (
        base.load_assets()
    )

    util.audit(
        rows, labels, data, manifest
    )

    cache.mkdir(parents=True, exist_ok=True)

    with (cache / "worker.lock").open("a") as lock:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

        feature_summary = extraction(
            torch,
            prep,
            base,
            rows,
            data,
            cache,
            args.device,
        )

    print(
        "BUILDING TEMPORAL DESCRIPTORS",
        flush=True,
    )

    blocks = build_blocks(data, cache)

    assert all(
        np.isfinite(x).all()
        for x in blocks.values()
    )

    print(
        "FEATURE DIMENSIONS:",
        {
            name: values.shape[1]
            for name, values in blocks.items()
        },
        flush=True,
    )

    root.mkdir(parents=True, exist_ok=True)

    with (root / "worker.lock").open("a") as lock:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

        inner_search(
            base,
            util,
            blocks,
            labels,
            manifest,
            cache,
            root,
            feature_summary,
        )


if __name__ == "__main__":
    main()

