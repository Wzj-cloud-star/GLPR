from pathlib import Path
import argparse
import fcntl
import hashlib
import inspect
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC

import train_gl_interaction_v1_1 as base
import run_quality_fusion_v2_batch as util
import local_multistage_inner_v1 as early
import evaluate_l3_temporal_fusion_v1 as prior


C_VALUES = (0.1, 1.0, 10.0, 100.0)
GAMMAS = (0.0625, 0.25, 1.0, 4.0)

BASELINE = "concat_l3_g4"
PRIMARY = "local_query_attention"

RELATIONS = (
    "add_global_motion",
    "uniform_context",
    "synchronous_context",
    "time_only_context",
    PRIMARY,
    "attention_no_time",
    "attention_shuffled_global",
)

MODES = (BASELINE,) + RELATIONS
ETA = 0.25
TEMPERATURE = 0.5
TIME_BIAS = 1.0


def select_device(torch, requested):
    if requested == "cpu" or not torch.cuda.is_available():
        print("ENCODER DEVICE: CPU", flush=True)
        return "cpu"

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert visible and "3" not in visible.split(","), (
        "Use CUDA_VISIBLE_DEVICES=0,1,2"
    )

    available = []

    for i in range(torch.cuda.device_count()):
        free, _ = torch.cuda.mem_get_info(i)

        print(
            f"VISIBLE GPU {i}: "
            f"free={free / 1024**3:.1f} GiB",
            flush=True,
        )

        available.append((free, i))

    free, i = max(available)

    if free < 8 * 1024**3:
        print(
            "No visible GPU has 8 GiB free; using CPU.",
            flush=True,
        )
        return "cpu"

    print(
        f"ENCODER DEVICE: cuda:{i} "
        f"({torch.cuda.get_device_name(i)})",
        flush=True,
    )

    return f"cuda:{i}"


def extract_global(
    torch, prep, rows, data, cache, requested
):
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

    cfg = dict(
        version="global_l3_motion_query_v1",
        dataset_sha256=base.sha256_file(base.CSV_PATH),
        old_cache_index_sha256=base.sha256_file(
            base.FEATURE_ROOT / "cache_index.json"
        ),
        checkpoint_sha256=old_cfg["checkpoint_sha256"],
        preparation_sha256=base.sha256_file(prep.__file__),
        core_sha256=old_cfg["core_sha256"],
        views_sha256=old_cfg["views_sha256"],
        extractor_sha256=hashlib.sha256(
            inspect.getsource(extract_global).encode()
        ).hexdigest(),
        torch_version=str(torch.__version__),
        torchvision_version=str(
            prep.core.torchvision.__version__
        ),
        shape=["K", 4, 256],
        precision="float32",
        spatial_pool="mean_HW",
        sampling="exact original frame indices",
        cnn_frozen=True,
    )

    cfg["signature"] = base.config_hash(cfg)
    cp = cache / "config.json"

    if cp.is_file():
        saved = json.loads(
            cp.read_text(encoding="utf-8")
        )
        assert saved == cfg, (
            "Global cache configuration changed; "
            "choose a new cache-root"
        )
    else:
        assert not [
            p for p in cache.iterdir()
            if p.name != "worker.lock"
        ]

        base.write_json(cp, cfg)

        shutil.copyfile(
            __file__, cache / "source_program.py"
        )
        shutil.copyfile(
            prep.__file__,
            cache / "source_preparation.py",
        )

    ip = cache / "cache_index.json"

    index = (
        json.loads(ip.read_text(encoding="utf-8"))
        if ip.is_file()
        else {}
    )

    model = None
    hook = None
    captured = []
    replay = []

    transform = (
        prep.core.R2Plus1D_18_Weights
        .KINETICS400_V1.transforms()
    )

    started = time.time()

    try:
        for i, (row, item) in enumerate(zip(rows, data)):
            sid = row["sample_id"]
            target = cache / (sid + ".npz")

            if sid in index:
                assert (
                    target.is_file()
                    and base.sha256_file(target) == index[sid]
                ), "Global cache changed: " + sid

            if not target.is_file():
                assert (
                    base.sha256_file(
                        Path(row["absolute_path"])
                    )
                    == row["sha256"]
                ), "Video changed: " + sid

                if model is None:
                    device_name = select_device(
                        torch, requested
                    )
                    device = torch.device(device_name)

                    checkpoint = prep.core.checkpoint_path(
                        prep.OLD
                    )

                    assert Path(checkpoint).is_file()
                    assert (
                        base.sha256_file(checkpoint)
                        == old_cfg["checkpoint_sha256"]
                    )

                    prep.core.seed_all(42)

                    model = (
                        prep.core.pretrained(prep.OLD)
                        .eval()
                        .requires_grad_(False)
                        .to(device)
                    )

                    def capture(module, inputs, output):
                        captured.append(
                            output.detach()
                            .mean((-1, -2))
                            .transpose(1, 2)
                            .cpu()
                            .numpy()
                            .copy()
                        )

                    hook = (
                        model.layer3.register_forward_hook(
                            capture
                        )
                    )

                with np.load(
                    base.FEATURE_ROOT / (sid + ".npz"),
                    allow_pickle=False,
                ) as z:
                    ix = z["sample_frame_indices"].copy()
                    box = z["crop_box"].copy()
                    n = int(z["decoded_frames"].item())
                    fps = float(z["fps"].item())
                    reference = z["global_tokens"].copy()

                print(
                    f"EXTRACT GLOBAL L3 "
                    f"{i + 1}/{len(rows)}: {sid}",
                    flush=True,
                )

                frames = prep.core.selected_frames(
                    Path(row["absolute_path"]),
                    ix,
                    n,
                    fps,
                )

                captured.clear()

                last = prep.encode(
                    model,
                    transform,
                    frames,
                    ix,
                    box,
                    False,
                    device,
                )

                absolute, relative = prep.replay(
                    last,
                    reference,
                    sid + "/global_l4",
                )

                middle = np.concatenate(
                    captured
                ).astype(np.float32)

                assert (
                    middle.shape == (len(ix), 4, 256)
                    and np.isfinite(middle).all()
                )

                tmp = target.with_suffix(".npz.tmp")

                with tmp.open("wb") as f:
                    np.savez_compressed(
                        f,
                        sample_id=sid,
                        signature=cfg["signature"],
                        source_feature_sha256=old_index[sid],
                        source_video_sha256=row["sha256"],
                        global_l3_tokens=middle,
                        global_l4_tokens=last,
                        replay_max_abs=absolute,
                        replay_max_rel=relative,
                        device_type=device_name,
                    )

                tmp.replace(target)
                del frames, middle, last

            with np.load(
                target, allow_pickle=False
            ) as z:
                assert str(z["sample_id"].item()) == sid

                assert (
                    str(z["signature"].item())
                    == cfg["signature"]
                )

                assert (
                    str(z["source_feature_sha256"].item())
                    == old_index[sid]
                )

                assert (
                    str(z["source_video_sha256"].item())
                    == row["sha256"]
                )

                assert (
                    z["global_l3_tokens"].shape
                    == (len(item["g"]), 4, 256)
                )

                assert np.isfinite(
                    z["global_l3_tokens"]
                ).all()

                replay.append(
                    (
                        float(z["replay_max_abs"].item()),
                        float(z["replay_max_rel"].item()),
                    )
                )

            if sid not in index:
                index[sid] = base.sha256_file(target)
                base.write_json(ip, index)

            if (
                i == 0
                or (i + 1) % 10 == 0
                or i + 1 == len(rows)
            ):
                print(
                    f"GLOBAL CACHE {i + 1}/{len(rows)} "
                    f"elapsed={time.time() - started:.1f}s; "
                    "L4 replay PASS",
                    flush=True,
                )

    finally:
        if hook is not None:
            hook.remove()

        if model is not None:
            model.cpu()
            del model

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    assert set(index) == {
        r["sample_id"] for r in rows
    }

    summary = dict(
        samples=len(index),
        max_replay_abs=max(v[0] for v in replay),
        max_replay_rel=max(v[1] for v in replay),
        index_sha256=base.sha256_file(ip),
        signature=cfg["signature"],
    )

    base.write_json(
        cache / "complete.json", summary
    )

    print(
        "GLOBAL EXTRACTION COMPLETE:",
        summary,
        flush=True,
    )

    return summary


def differences(x):
    x = np.asarray(x, dtype=np.float64)

    scale = np.sqrt(
        np.mean(x.mean(axis=1) ** 2, axis=-1)
    ).clip(1e-6)

    return (
        np.diff(x, axis=1)
        / scale[:, None, None]
    )


def statistics(x):
    x = x.reshape(-1, x.shape[-1])

    return np.concatenate(
        [
            x.mean(0),
            np.abs(x).mean(0),
            x.std(0),
        ]
    )


def context(q, k, mode, sid):
    k = k.copy()

    if mode == "attention_shuffled_global":
        for j in range(len(k)):
            seed = int(
                hashlib.sha256(
                    f"motion-query-v1/{sid}/{j}".encode()
                ).hexdigest()[:16],
                16,
            )

            order = np.random.default_rng(
                seed
            ).permutation(3)

            if np.array_equal(order, np.arange(3)):
                order = np.roll(order, 1)

            k[j] = k[j, order]

    if mode == "uniform_context":
        weights = np.full(
            (len(q), 3, 3),
            1 / 3,
            dtype=np.float64,
        )

    elif mode == "synchronous_context":
        weights = np.broadcast_to(
            np.eye(3),
            (len(q), 3, 3),
        ).copy()

    else:
        nq = q / np.linalg.norm(
            q, axis=-1, keepdims=True
        ).clip(1e-8)

        nk = k / np.linalg.norm(
            k, axis=-1, keepdims=True
        ).clip(1e-8)

        logits = np.einsum(
            "kic,kjc->kij", nq, nk
        ) / TEMPERATURE

        if mode == "time_only_context":
            logits = np.zeros_like(logits)

        if mode != "attention_no_time":
            position = (
                np.arange(3, dtype=np.float64) / 2
            )

            logits -= (
                TIME_BIAS
                * np.abs(
                    position[:, None]
                    - position[None, :]
                )[None]
            )

        logits -= logits.max(
            axis=-1, keepdims=True
        )

        weights = np.exp(logits)
        weights /= weights.sum(
            axis=-1, keepdims=True
        )

    output = np.einsum(
        "kij,kjc->kic", weights, k
    )

    return output, weights


def build_blocks(data, local_cache, global_cache):
    collected = []
    diagnostics = []

    for item in data:
        sid = item["sample_id"]

        with np.load(
            local_cache / (sid + ".npz"),
            allow_pickle=False,
        ) as z:
            local = z["local_l3_tokens"].copy()

        with np.load(
            global_cache / (sid + ".npz"),
            allow_pickle=False,
        ) as z:
            global_ = z["global_l3_tokens"].copy()

        assert (
            local.shape
            == global_.shape
            == (len(item["g"]), 4, 256)
        )

        q = differences(local)
        k = differences(global_)

        record = dict(
            l3_fine=early.motion_descriptor(
                local, sid
            ),
            g4_state=early.pooled_state(
                item["g"]
            ),
            add_global_motion=statistics(k),
        )

        np.testing.assert_allclose(
            record["l3_fine"],
            statistics(q),
            atol=1e-12,
            rtol=1e-12,
        )

        for mode in RELATIONS[1:]:
            c, a = context(q, k, mode, sid)

            record[mode] = statistics(
                np.concatenate(
                    [q * c, q - c], axis=-1
                )
            )

            if mode == PRIMARY:
                _, time_weights = context(
                    q, k, "time_only_context", sid
                )

                diagnostics.append(
                    dict(
                        sample_id=sid,
                        normalized_entropy=float(
                            (
                                -(
                                    a
                                    * np.log(
                                        a.clip(1e-12)
                                    )
                                ).sum(-1)
                                / np.log(3)
                            ).mean()
                        ),
                        diagonal_mass=float(
                            np.trace(
                                a,
                                axis1=1,
                                axis2=2,
                            ).mean() / 3
                        ),
                        deviation_from_time_only=float(
                            np.abs(
                                a - time_weights
                            ).mean()
                        ),
                    )
                )

        collected.append(record)

    blocks = {
        n: np.stack([r[n] for r in collected])
        for n in collected[0]
    }

    assert all(
        np.isfinite(x).all()
        for x in blocks.values()
    )

    return blocks, diagnostics


def kernels(scaled, factor):
    names = ("l3_fine", "g4_state")

    a = np.concatenate(
        [scaled[n][0] for n in names], axis=1
    )
    b = np.concatenate(
        [scaled[n][1] for n in names], axis=1
    )

    variance = float(a.var())

    gamma = (
        1 / (a.shape[1] * variance)
        if variance > 0
        else 1.0
    )

    kt = {
        BASELINE: rbf_kernel(
            a, a, gamma=gamma * factor
        )
    }
    kv = {
        BASELINE: rbf_kernel(
            b, a, gamma=gamma * factor
        )
    }

    for mode in RELATIONS:
        ar, br, gr = scaled[mode]

        kt[mode] = (
            kt[BASELINE]
            * rbf_kernel(
                ar,
                ar,
                gamma=gr * factor * ETA,
            )
        )

        kv[mode] = (
            kv[BASELINE]
            * rbf_kernel(
                br,
                ar,
                gamma=gr * factor * ETA,
            )
        )

    return kt, kv


def inner_search(
    root,
    blocks,
    labels,
    manifest,
    cache,
    local_cache,
    feature_summary,
    diagnostics,
):
    old_root = (
        base.PROJECT
        / "runs/l3_temporal_fusion_outer_v1"
    )

    cfg = dict(
        version="motion_query_inner_v1",
        models=MODES,
        primary=PRIMARY,
        C_values=C_VALUES,
        gamma_factors=GAMMAS,
        eta=ETA,
        temperature=TEMPERATURE,
        time_bias=TIME_BIAS,
        dataset_sha256=base.sha256_file(
            base.CSV_PATH
        ),
        fold_sha256=base.sha256_file(
            base.FOLD_PATH
        ),
        global_index_sha256=base.sha256_file(
            cache / "cache_index.json"
        ),
        local_index_sha256=base.sha256_file(
            local_cache / "cache_index.json"
        ),
        previous_selection_sha256=base.sha256_file(
            old_root / "selected_parameters.csv"
        ),
        sources={
            n: base.sha256_file(p)
            for n, p in (
                ("program", __file__),
                ("base", base.__file__),
                ("utilities", util.__file__),
                ("features", early.__file__),
                ("previous_evaluator", prior.__file__),
            )
        },
        numpy_version=np.__version__,
        sklearn_version=sklearn.__version__,
        python_version=sys.version,
        outer_test_evaluated=False,
        attention=(
            "deterministic feature cosine plus "
            "relative time bias; no trainable Q/K/V"
        ),
    )

    cfg["fingerprint"] = base.config_hash(cfg)
    cp = root / "config.json"

    if cp.is_file():
        saved = json.loads(
            cp.read_text(encoding="utf-8")
        )

        assert (
            saved["fingerprint"]
            == cfg["fingerprint"]
        ), (
            "Run configuration changed; "
            "choose a new run-root"
        )

    else:
        assert not [
            p for p in root.iterdir()
            if p.name != "worker.lock"
        ]

        base.write_json(cp, cfg)

        shutil.copyfile(
            __file__, root / "source_program.py"
        )

    util.save_csv(
        root / "attention_diagnostics.csv",
        diagnostics,
    )

    total = (
        5 * 3 * len(GAMMAS)
        * len(C_VALUES) * len(MODES)
    )

    completed = 0
    started = time.time()
    records = []
    selected = []

    print(
        f"INNER PLAN: {total} SVM fits, "
        "including resumed fits; CPU; "
        "no new outer evaluation",
        flush=True,
    )

    for outer, fold in enumerate(
        manifest["folds"]
    ):
        for inner, split in enumerate(
            fold["inner"]
        ):
            tr = np.asarray(
                split["train"], dtype=int
            )
            va = np.asarray(
                split["val"], dtype=int
            )

            scaled, _ = prior.prepare(
                blocks, tr, va
            )

            for factor in GAMMAS:
                done = root / (
                    f"outer_{outer}/"
                    f"inner_{inner}/"
                    f"gamma_{factor:g}.json"
                )

                cached = done.is_file()

                if cached:
                    package = json.loads(
                        done.read_text(
                            encoding="utf-8"
                        )
                    )

                    assert (
                        package["fingerprint"]
                        == cfg["fingerprint"]
                    )
                    assert (
                        package["val_indices"]
                        == va.tolist()
                    )

                    current = package["results"]

                else:
                    kt, kv = kernels(
                        scaled, factor
                    )
                    current = []

                    for mode in MODES:
                        for c in C_VALUES:
                            model = SVC(
                                C=c,
                                kernel="precomputed",
                            ).fit(
                                kt[mode],
                                labels[tr],
                            )

                            p = model.predict(
                                kv[mode]
                            ).astype(int)

                            current.append(
                                dict(
                                    outer=outer,
                                    inner=inner,
                                    model=mode,
                                    C=c,
                                    gamma_factor=factor,
                                    macro_f1=float(
                                        f1_score(
                                            labels[va],
                                            p,
                                            average="macro",
                                            zero_division=0,
                                        )
                                    ),
                                    val_indices=va.tolist(),
                                    predictions=p.tolist(),
                                )
                            )

                    base.write_json(
                        done,
                        dict(
                            fingerprint=cfg[
                                "fingerprint"
                            ],
                            val_indices=va.tolist(),
                            results=current,
                        ),
                    )

                assert len(current) == (
                    len(MODES) * len(C_VALUES)
                )

                records.extend(current)
                completed += len(current)

                print(
                    f"INNER {completed}/{total}: "
                    f"outer={outer} inner={inner} "
                    f"gamma={factor:g} "
                    f"cached={cached} "
                    f"elapsed={time.time()-started:.1f}s",
                    flush=True,
                )

        for mode in MODES:
            options = []

            for c in C_VALUES:
                for factor in GAMMAS:
                    rr = [
                        r for r in records
                        if r["outer"] == outer
                        and r["model"] == mode
                        and r["C"] == c
                        and r["gamma_factor"] == factor
                    ]

                    assert len(rr) == 3

                    options.append(
                        (
                            float(
                                np.mean(
                                    [
                                        r["macro_f1"]
                                        for r in rr
                                    ]
                                )
                            ),
                            c,
                            factor,
                            rr,
                        )
                    )

            score, c, factor, rr = sorted(
                options,
                key=lambda x: (
                    -x[0], x[1], x[2]
                ),
            )[0]

            ix = np.concatenate(
                [r["val_indices"] for r in rr]
            ).astype(int)

            p = np.concatenate(
                [r["predictions"] for r in rr]
            ).astype(int)

            assert sorted(ix.tolist()) == sorted(
                map(int, fold["trainval"])
            )

            selected.append(
                dict(
                    outer=outer,
                    model=mode,
                    C=c,
                    gamma_factor=factor,
                    mean_inner_macro_f1=score,
                    pooled_inner_accuracy=float(
                        (labels[ix] == p).mean()
                    ),
                )
            )

        util.save_csv(
            root / "selected_inner_results.csv",
            selected,
        )

    df = pd.DataFrame(selected)

    previous = pd.read_csv(
        old_root / "selected_parameters.csv"
    )

    for outer in range(5):
        a = df[
            (df.outer == outer)
            & (df.model == BASELINE)
        ].iloc[0]

        b = previous[
            (previous.outer == outer)
            & (previous.model == BASELINE)
        ].iloc[0]

        assert (
            a.C == b.C
            and a.gamma_factor == b.gamma_factor
        ), "Baseline inner parameters changed"

        assert abs(
            a.mean_inner_macro_f1
            - b.mean_inner_macro_f1
        ) < 1e-12, "Baseline inner score changed"

    util.save_csv(
        root / "all_inner_results.csv",
        [
            {
                k: v for k, v in r.items()
                if k not in (
                    "val_indices", "predictions"
                )
            }
            for r in records
        ],
    )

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

    pairs = [
        (PRIMARY, b)
        for b in MODES
        if b != PRIMARY
    ]

    comparison = pd.DataFrame(
        {
            f"{a} - {b}": pivot[a] - pivot[b]
            for a, b in pairs
        }
    )

    util.save_csv(
        root / "within_pool_differences.csv",
        comparison.reset_index().to_dict("records"),
    )

    text = "\n".join(
        [
            "MOTION_QUERY_INNER_REPORT_BEGIN",
            f"Run: {root}",
            (
                "INNER DEVELOPMENT ONLY: selected "
                "validation scores are optimistic, "
                "not test accuracy."
            ),
            (
                "Five training pools overlap; they "
                "are not five independent experiments. "
                "Original concat inner scores reproduced."
            ),
            (
                "Primary fixed before this run: "
                "local_query_attention. "
                "CNN frozen; SVM classifier unchanged."
            ),
            (
                "Attention is deterministic cosine "
                "similarity + relative time bias; "
                "no learned projection or clinical "
                "coordination measurement."
            ),
            (
                "All extensions retain the same base "
                "descriptor and add 0.25 normalized "
                "relation distance."
            ),
            "\nGLOBAL L4 REPLAY:",
            json.dumps(
                feature_summary, ensure_ascii=False
            ),
            "\nATTENTION DIAGNOSTICS:",
            pd.DataFrame(diagnostics)[
                [
                    "normalized_entropy",
                    "diagonal_mass",
                    "deviation_from_time_only",
                ]
            ].describe().to_string(),
            "\nSELECTED INNER PARAMETERS:",
            df.to_string(
                index=False,
                float_format=lambda x: f"{x:.5f}",
            ),
            "\nMEAN INNER SCORES:",
            summary.to_string(
                float_format=lambda x: f"{x:.5f}"
            ),
            "\nWITHIN-POOL INNER F1 DIFFERENCES:",
            comparison.to_string(
                float_format=lambda x: f"{x:+.5f}"
            ),
            "MOTION_QUERY_INNER_REPORT_END",
        ]
    )

    (root / "report.txt").write_text(
        text, encoding="utf-8"
    )

    print("\n" + text, flush=True)
    assert completed == total

    base.write_json(
        root / "COMPLETE.json",
        dict(
            fingerprint=cfg["fingerprint"],
            fits=completed,
            seconds=time.time() - started,
            outer_test_evaluated=False,
        ),
    )

    print(
        "全部全局特征提取和内层筛选完成，程序结束。",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["auto", "cpu"],
        default="auto",
    )
    parser.add_argument(
        "--cache-root",
        default="dataset/global_l3_motion_query_v1",
    )
    parser.add_argument(
        "--run-root",
        default="runs/motion_query_inner_v1",
    )

    args = parser.parse_args()

    import torch
    import prepare_gl_temporal_v1 as prep

    assert (
        Path(prep.ROOT).resolve()
        == Path(base.PROJECT).resolve()
    )

    torch.set_num_threads(4)

    cache = Path(args.cache_root)
    root = Path(args.run_root)

    if not cache.is_absolute():
        cache = base.PROJECT / cache

    if not root.is_absolute():
        root = base.PROJECT / root

    local_cache = (
        base.PROJECT
        / "dataset/local_multistage_v1"
    )
    inner_root = (
        base.PROJECT
        / "runs/local_multistage_inner_v1"
    )

    rows, labels, data, manifest = base.load_assets()
    util.audit(rows, labels, data, manifest)

    prior.validate_inputs(
        local_cache, inner_root, rows, data
    )

    old_root = (
        base.PROJECT
        / "runs/l3_temporal_fusion_outer_v1"
    )

    assert (
        old_root / "COMPLETE.json"
    ).is_file(), "Previous outer evaluation incomplete"

    previous_cfg = json.loads(
        (old_root / "config.json").read_text(
            encoding="utf-8"
        )
    )

    for name, module in (
        ("program", prior),
        ("base", base),
        ("utilities", util),
        ("features", early),
    ):
        assert (
            previous_cfg["source_hashes"][name]
            == base.sha256_file(module.__file__)
        ), "Previous source changed: " + name

    cache.mkdir(parents=True, exist_ok=True)

    with (cache / "worker.lock").open("a") as lock:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

        feature_summary = extract_global(
            torch, prep, rows, data, cache, args.device
        )

    print(
        "BUILDING MOTION QUERY AND CONTROL DESCRIPTORS",
        flush=True,
    )

    blocks, diagnostics = build_blocks(
        data, local_cache, cache
    )

    print(
        "FEATURE DIMENSIONS:",
        {k: v.shape[1] for k, v in blocks.items()},
        flush=True,
    )

    root.mkdir(parents=True, exist_ok=True)

    with (root / "worker.lock").open("a") as lock:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

        inner_search(
            root,
            blocks,
            labels,
            manifest,
            cache,
            local_cache,
            feature_summary,
            diagnostics,
        )


if __name__ == "__main__":
    main()

