from pathlib import Path
from collections import Counter
from datetime import datetime
import argparse
import json
import shutil
import statistics
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from scipy.stats import mannwhitneyu

import train_gl_interaction_v1_1 as base

PROJECT = base.PROJECT

MODES = (
    "fixed",
    "constant_gate",
    "quality_gate",
)

HP = (
    "dim",
    "dropout",
    "batch_size",
    "epochs",
    "patience",
    "lr",
    "weight_decay",
)


def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(rows).to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )


def audit(rows, labels, data, manifest):
    assert len(rows) == len(labels) == len(data) == 220

    assert len({
        x["sample_id"] for x in rows
    }) == 220

    all_ids = set(range(220))
    seen = []

    assert len(manifest["folds"]) == 5

    for fold in manifest["folds"]:
        tv = list(map(int, fold["trainval"]))
        te = list(map(int, fold["test"]))

        assert len(tv) == len(set(tv)) == 176
        assert len(te) == len(set(te)) == 44

        assert not set(tv) & set(te)
        assert set(tv) | set(te) == all_ids

        seen.extend(te)
        inner_seen = []

        assert len(fold["inner"]) == 3

        for split in fold["inner"]:
            tr = list(map(int, split["train"]))
            va = list(map(int, split["val"]))

            assert len(tr) == len(set(tr))
            assert len(va) == len(set(va))

            assert not set(tr) & set(va)
            assert set(tr) | set(va) == set(tv)

            assert len(tr) in (117, 118)
            assert len(va) in (58, 59)

            assert set(labels[tr]) == {0, 1, 2}
            assert set(labels[va]) == {0, 1, 2}

            inner_seen.extend(va)

        assert Counter(inner_seen) == Counter(tv)

    assert Counter(seen) == Counter(range(220))

    for row, item in zip(rows, data):
        quality = np.asarray(item["quality"])

        assert row["sample_id"] == item["sample_id"]
        assert quality.shape == (len(item["g"]),)
        assert np.isfinite(quality).all()
        assert ((quality >= 0) & (quality <= 1)).all()

    print(
        "AUDIT PASS: 220 samples, fixed folds, "
        "aligned finite clip quality",
        flush=True,
    )


class QualityDataset(base.FeatureDataset):
    def __getitem__(self, index):
        item = super().__getitem__(index)
        sample_index = int(self.indices[index])

        item["quality"] = torch.tensor(
            self.data[sample_index]["quality"],
            dtype=torch.float32,
        )

        item["sample_index"] = sample_index

        return item


def collate(items):
    batch = base.collate_batch(items)

    quality = torch.zeros(
        batch["mask"].shape,
        dtype=torch.float32,
    )

    for i, item in enumerate(items):
        k = len(item["quality"])
        quality[i, :k] = item["quality"]

    batch["quality"] = quality

    batch["sample_index"] = [
        x["sample_index"] for x in items
    ]

    return batch


class QualityFusion(base.GaitFusionNet):
    def __init__(self, mode, config, q_mean, q_std):
        super().__init__(
            "fixed",
            dim=int(config["dim"]),
            dropout=float(config["dropout"]),
        )

        self.variant = mode

        self.register_buffer(
            "q_mean",
            torch.tensor(float(q_mean)),
        )

        self.register_buffer(
            "q_std",
            torch.tensor(float(q_std)),
        )



        if mode != "fixed":
            self.gate_bias = nn.Parameter(
                torch.zeros(())
            )

        if mode == "quality_gate":
            self.gate_slope = nn.Parameter(
                torch.zeros(())
            )

    def local_weight(self, quality):
        if self.variant == "fixed":
            return torch.full_like(
                quality,
                0.5,
            )

        score = (
            self.gate_bias
            + torch.zeros_like(quality)
        )

        if self.variant == "quality_gate":
            normalized_quality = (
                (quality - self.q_mean)
                / self.q_std
            ).clamp(-5, 5)

            score = (
                score
                + self.gate_slope
                * normalized_quality
            )



        return 0.5 + 0.25 * torch.tanh(score)

    def forward(
        self,
        g,
        l,
        time_pos,
        mask,
        quality,
    ):
        if self.variant == "fixed":
            return super().forward(
                g,
                l,
                time_pos,
                mask,
            )

        gp = self.g_proj(g) + self.token_pos
        lp = self.l_proj(l) + self.token_pos

        weight = self.local_weight(
            quality
        )[..., None, None]



        z = (
            0.5 * (gp + lp)
            + (weight - 0.5) * (lp - gp)
        )

        mean = z.mean(dim=2)

        delta = (
            z[:, :, 1]
            - z[:, :, 0]
        )

        clip = self.summary(
            torch.cat(
                [mean, delta],
                dim=-1,
            )
        )

        pooled = base.masked_mean(
            clip,
            mask,
        )

        return self.classifier(pooled)


def loader(
    indices,
    data,
    labels,
    scalers,
    config,
    seed,
    training,
):
    generator = None

    if training:
        generator = (
            torch.Generator()
            .manual_seed(seed)
        )

    return DataLoader(
        QualityDataset(
            indices,
            data,
            labels,
            scalers,
        ),
        batch_size=int(config["batch_size"]),
        shuffle=training,
        num_workers=0,
        collate_fn=collate,
        generator=generator,
    )


def forward(model, batch):
    return model(
        batch["g"],
        batch["l"],
        batch["time_pos"],
        batch["mask"],
        batch["quality"],
    )


def predict(model, data_loader):
    model.eval()
    records = []

    with torch.inference_mode():
        for batch in data_loader:
            probabilities = (
                forward(model, batch)
                .softmax(dim=1)
                .cpu()
                .numpy()
            )

            weights = (
                model.local_weight(
                    batch["quality"]
                )
                .cpu()
                .numpy()
            )

            for j, sample_index in enumerate(
                batch["sample_index"]
            ):
                valid = batch["mask"][j].numpy()
                valid_weights = weights[j, valid]

                records.append({
                    "sample_index": int(sample_index),
                    "sample_id": batch["sample_ids"][j],
                    "label": int(batch["labels"][j]),
                    "prediction": int(
                        probabilities[j].argmax()
                    ),
                    "p0": float(probabilities[j, 0]),
                    "p1": float(probabilities[j, 1]),
                    "p2": float(probabilities[j, 2]),
                    "local_weight_mean": float(
                        valid_weights.mean()
                    ),
                    "local_weight_min": float(
                        valid_weights.min()
                    ),
                    "local_weight_max": float(
                        valid_weights.max()
                    ),
                })

    return records


def metrics(records):
    return base.calculate_metrics(
        [r["label"] for r in records],
        [r["prediction"] for r in records],
    )


def smoke(data, labels, config):
    indices = list(
        range(min(8, len(data)))
    )

    scalers = base.fit_scalers(
        data,
        indices,
    )

    batch = next(iter(loader(
        indices,
        data,
        labels,
        scalers,
        config,
        0,
        False,
    )))

    base.set_seed(123)

    reference = base.GaitFusionNet(
        "fixed",
        dim=int(config["dim"]),
        dropout=float(config["dropout"]),
    ).eval()

    with torch.no_grad():
        expected = reference(
            batch["g"],
            batch["l"],
            batch["time_pos"],
            batch["mask"],
        )

    for mode in MODES:
        model = QualityFusion(
            mode,
            config,
            0.94,
            0.05,
        ).eval()

        model.load_state_dict(
            reference.state_dict(),
            strict=False,
        )

        output = forward(model, batch)

        torch.testing.assert_close(
            output,
            expected,
            rtol=0,
            atol=2e-6,
        )


        padded = dict(batch)

        for key in (
            "g",
            "l",
            "time_pos",
            "mask",
            "quality",
        ):
            value = batch[key]

            shape = (
                len(value),
                2,
            ) + tuple(value.shape[2:])

            padded[key] = torch.cat(
                [
                    value,
                    torch.zeros(
                        shape,
                        dtype=value.dtype,
                    ),
                ],
                dim=1,
            )

        torch.testing.assert_close(
            forward(model, padded),
            output,
            rtol=0,
            atol=2e-6,
        )

        if mode == "quality_gate":
            loss = nn.CrossEntropyLoss()(
                output,
                batch["labels"],
            )

            loss.backward()

            assert model.gate_slope.grad is not None

            assert torch.isfinite(
                model.gate_slope.grad
            ).all()

            assert float(
                model.gate_slope.grad.abs()
            ) > 0


            with torch.no_grad():
                model.gate_slope.fill_(1.0)

                low = dict(
                    batch,
                    quality=torch.zeros_like(
                        batch["quality"]
                    ),
                )

                high = dict(
                    batch,
                    quality=torch.ones_like(
                        batch["quality"]
                    ),
                )

                assert not torch.allclose(
                    forward(model, low),
                    forward(model, high),
                    atol=1e-7,
                    rtol=0,
                )

        elif mode == "constant_gate":
            changed = dict(
                batch,
                quality=1 - batch["quality"],
            )

            torch.testing.assert_close(
                forward(model, changed),
                output,
                rtol=0,
                atol=0,
            )

        parameter_count = sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )

        print(
            f"SMOKE PASS: {mode}; "
            f"parameters={parameter_count}; "
            "initial parity and padding OK",
            flush=True,
        )


def quality_diagnostic(root):
    path = (
        PROJECT
        / "runs/quality_audit_220"
        / "fixed_quality_analysis.csv"
    )

    if not path.is_file():
        return

    df = pd.read_csv(path)
    df["wrong"] = df.label != df.prediction

    results = []

    print(
        "\n===== QUALITY MEDIANS AND RANK DIRECTION =====",
        flush=True,
    )

    for label in (0, 1, 2):
        for name in (
            "q_mean",
            "q10",
            "q_std",
        ):
            good = df.loc[
                (df.label == label) & ~df.wrong,
                name,
            ].dropna().to_numpy()

            bad = df.loc[
                (df.label == label) & df.wrong,
                name,
            ].dropna().to_numpy()

            if not len(good) or not len(bad):
                continue

            u = mannwhitneyu(
                bad,
                good,
                alternative="two-sided",
            ).statistic


            delta = (
                2 * u / (len(bad) * len(good))
                - 1
            )

            results.append({
                "label": label,
                "metric": name,
                "correct_n": len(good),
                "wrong_n": len(bad),
                "correct_median": float(
                    np.median(good)
                ),
                "wrong_median": float(
                    np.median(bad)
                ),
                "rank_delta_wrong_minus_correct": float(
                    delta
                ),
            })

            print(
                f"class={label} {name}: "
                f"median_correct={np.median(good):.5f} "
                f"median_wrong={np.median(bad):.5f} "
                f"rank_delta(wrong-good)={delta:+.4f}",
                flush=True,
            )

    save_csv(
        root / "quality_median_rank.csv",
        results,
    )


def fit(
    mode,
    seed,
    train_indices,
    eval_indices,
    data,
    labels,
    config,
    folder,
    epochs=None,
):
    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    done = folder / "result.json"

    if done.is_file():
        return json.loads(
            done.read_text(encoding="utf-8")
        )

    started = time.time()


    scalers = base.fit_scalers(
        data,
        train_indices,
    )

    quality_values = np.concatenate([
        data[i]["quality"]
        for i in train_indices
    ])

    q_mean = float(
        quality_values.mean()
    )

    q_std = max(
        float(quality_values.std()),
        0.01,
    )

    train_loader = loader(
        train_indices,
        data,
        labels,
        scalers,
        config,
        seed,
        True,
    )

    eval_loader = loader(
        eval_indices,
        data,
        labels,
        scalers,
        config,
        seed,
        False,
    )

    base.set_seed(seed)

    model = QualityFusion(
        mode,
        config,
        q_mean,
        q_std,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(
            config["weight_decay"]
        ),
    )

    criterion = nn.CrossEntropyLoss()

    best_f1 = -1.0
    best_epoch = 0
    stale = 0

    history = []
    records = None

    limit = int(
        epochs
        if epochs is not None
        else config["epochs"]
    )

    def checkpoint(epoch):
        state = {
            key: value.detach().cpu().clone()
            for key, value
            in model.state_dict().items()
        }

        torch.save(
            {
                "model_state": state,
                "scalers": scalers,
                "mode": mode,
                "seed": seed,
                "epoch": epoch,
                "hyperparameters": {
                    key: config[key]
                    for key in HP
                },
                "train_indices": list(
                    map(int, train_indices)
                ),
                "q_mean": q_mean,
                "q_std": q_std,
            },
            folder / "model.pt",
        )

    print(
        f"START {folder} "
        f"seed={seed} epochs<={limit}",
        flush=True,
    )

    for epoch in range(1, limit + 1):
        model.train()
        losses = []

        for batch in train_loader:
            optimizer.zero_grad(
                set_to_none=True
            )

            loss = criterion(
                forward(model, batch),
                batch["labels"],
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite loss: "
                    + str(folder)
                )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )

            optimizer.step()

            losses.append(
                float(loss.item())
            )

        row = {
            "epoch": epoch,
            "train_loss": float(
                np.mean(losses)
            ),
        }

        if epochs is None:
            current = predict(
                model,
                eval_loader,
            )

            current_metrics = metrics(current)

            row["val_macro_f1"] = (
                current_metrics["macro_f1"]
            )

            if (
                current_metrics["macro_f1"]
                > best_f1 + 1e-8
            ):
                best_f1 = current_metrics["macro_f1"]
                best_epoch = epoch
                stale = 0
                records = current

                checkpoint(epoch)

            else:
                stale += 1

        history.append(row)

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"  epoch={epoch} "
                f"loss={row['train_loss']:.4f} "
                f"elapsed={time.time()-started:.1f}s",
                flush=True,
            )

        if (
            epochs is None
            and stale >= int(config["patience"])
        ):
            break

    if epochs is not None:

        checkpoint(limit)

        records = predict(
            model,
            eval_loader,
        )

        best_epoch = limit

    if records is None:
        raise RuntimeError(
            "No predictions: "
            + str(folder)
        )

    assert [
        r["sample_index"] for r in records
    ] == list(map(int, eval_indices))

    assert all(
        r["label"]
        == int(labels[r["sample_index"]])
        for r in records
    )

    result = {
        "mode": mode,
        "seed": seed,
        "best_epoch": best_epoch,
        "metrics": metrics(records),
        "predictions": records,
        "seconds": time.time() - started,
    }

    save_csv(
        folder / "history.csv",
        history,
    )

    save_csv(
        folder / "predictions.csv",
        records,
    )


    base.write_json(
        done,
        result,
    )

    print(
        f"DONE {mode}: "
        f"epoch={best_epoch} "
        f"F1={result['metrics']['macro_f1']:.4f} "
        f"seconds={result['seconds']:.1f}",
        flush=True,
    )

    return result


def fast_scores(y, prediction):
    cm = np.bincount(
        3 * y + prediction,
        minlength=9,
    ).reshape(3, 3).astype(float)

    tp = np.diag(cm)

    actual = cm.sum(axis=1)
    predicted = cm.sum(axis=0)

    f1 = np.divide(
        2 * tp,
        actual + predicted,
        out=np.zeros(3),
        where=actual + predicted > 0,
    )

    recall = np.divide(
        tp,
        actual,
        out=np.zeros(3),
        where=actual > 0,
    )

    return np.array([
        tp.sum() / cm.sum(),
        f1.mean(),
        recall.mean(),
    ])


def report(root, seeds):
    df = pd.read_csv(
        root / "oof_predictions.csv"
    )

    assert not df.duplicated([
        "seed",
        "model",
        "sample_index",
    ]).any()

    summaries = []
    matrices = {}
    y = None

    for mode in MODES:
        predictions_by_seed = []

        for seed in seeds:
            sub = df.loc[
                (df.model == mode)
                & (df.seed == seed)
            ].sort_values("sample_index")

            assert sub.sample_index.tolist() == list(
                range(220)
            )

            current_y = sub.label.to_numpy(
                dtype=int
            )

            if y is None:
                y = current_y

            assert np.array_equal(
                y,
                current_y,
            )

            prediction = (
                sub.prediction.to_numpy(
                    dtype=int
                )
            )

            predictions_by_seed.append(
                prediction
            )

            scores = fast_scores(
                y,
                prediction,
            )

            recalls = [
                float(
                    (prediction[y == k] == k).mean()
                )
                for k in range(3)
            ]

            summaries.append({
                "model": mode,
                "seed": seed,
                "accuracy": scores[0],
                "macro_f1": scores[1],
                "balanced_accuracy": scores[2],
                "recall0": recalls[0],
                "recall1": recalls[1],
                "recall2": recalls[2],
            })

        matrices[mode] = np.stack(
            predictions_by_seed
        )

    summary = pd.DataFrame(summaries)

    save_csv(
        root / "aggregate_results.csv",
        summaries,
    )

    table = summary.groupby(
        "model",
        sort=False,
    )[
        [
            "accuracy",
            "macro_f1",
            "balanced_accuracy",
        ]
    ].agg(["mean", "std"])

    pairs = (
        ("constant_gate", "fixed"),
        ("quality_gate", "fixed"),
        ("quality_gate", "constant_gate"),
    )

    rng = np.random.default_rng(
        20261110
    )

    samples = {
        mode: [] for mode in MODES
    }

    groups = [
        np.flatnonzero(y == k)
        for k in range(3)
    ]



    for _ in range(2000):
        indices = np.concatenate([
            rng.choice(
                group,
                len(group),
                replace=True,
            )
            for group in groups
        ])

        for mode in MODES:
            scores = [
                fast_scores(
                    y[indices],
                    prediction[indices],
                )
                for prediction in matrices[mode]
            ]

            samples[mode].append(
                np.mean(scores, axis=0)
            )

    ci_rows = []

    for model_a, model_b in pairs:
        differences = (
            np.asarray(samples[model_a])
            - np.asarray(samples[model_b])
        )

        point = np.mean(
            [
                fast_scores(y, p)
                for p in matrices[model_a]
            ],
            axis=0,
        )

        point -= np.mean(
            [
                fast_scores(y, p)
                for p in matrices[model_b]
            ],
            axis=0,
        )

        metric_names = (
            "accuracy",
            "macro_f1",
            "balanced_accuracy",
        )

        for j, metric in enumerate(
            metric_names
        ):
            low, high = np.percentile(
                differences[:, j],
                [2.5, 97.5],
            )

            ci_rows.append({
                "comparison": (
                    f"{model_a} - {model_b}"
                ),
                "metric": metric,
                "difference": point[j],
                "ci95_low": low,
                "ci95_high": high,
            })

    save_csv(
        root / "paired_bootstrap.csv",
        ci_rows,
    )

    lines = [
        "QUALITY_BATCH_REPORT_BEGIN",
        f"Run: {root}",
        (
            "Evaluation: exploratory reused outer folds; "
            "220 unique patients."
        ),
        (
            "Seeds are repeated fits, "
            "not additional independent patients."
        ),
        "\nPER-SEED OOF:",
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}",
        ),
        "\nMEAN / SEED SD:",
        table.to_string(
            float_format=lambda x: f"{x:.5f}",
        ),
        (
            "\nPAIRED PATIENT BOOTSTRAP "
            "(differences, not percentage points):"
        ),
        pd.DataFrame(ci_rows).to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}",
        ),
        (
            "CI conditions on fitted OOF predictions; "
            "it excludes retraining and "
            "model-search uncertainty."
        ),
    ]

    for model_a, model_b in pairs:
        delta = [
            (
                fast_scores(y, pa)[1]
                - fast_scores(y, pb)[1]
            )
            for pa, pb in zip(
                matrices[model_a],
                matrices[model_b],
            )
        ]

        lines.append(
            f"Macro-F1 {model_a} - {model_b} by seed: "
            + ", ".join(
                f"{value:+.5f}"
                for value in delta
            )
        )

    weights = df.groupby(
        ["seed", "model"]
    )[
        [
            "local_weight_mean",
            "local_weight_min",
            "local_weight_max",
        ]
    ].agg({
        "local_weight_mean": "mean",
        "local_weight_min": "min",
        "local_weight_max": "max",
    })

    lines.extend([
        "\nLEARNED LOCAL WEIGHTS:",
        weights.to_string(
            float_format=lambda x: f"{x:.5f}",
        ),
    ])

    diagnostic_path = (
        root / "quality_median_rank.csv"
    )

    if diagnostic_path.is_file():
        lines.extend([
            "\nQUALITY MEDIANS AND RANK DIRECTION:",
            pd.read_csv(
                diagnostic_path
            ).to_string(
                index=False,
                float_format=lambda x: f"{x:.5f}",
            ),
        ])

    lines.append(
        "QUALITY_BATCH_REPORT_END"
    )

    text = "\n".join(lines)

    (root / "report.txt").write_text(
        text,
        encoding="utf-8",
    )

    print(
        "\n" + text,
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-root",
        required=True,
    )

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44],
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    args = parser.parse_args()

    assert len(set(args.seeds)) == len(
        args.seeds
    )

    torch.set_num_threads(
        args.threads
    )

    root = Path(args.run_root)

    if not root.is_absolute():
        root = PROJECT / root

    references = [
        (
            PROJECT
            / "runs/gl_interaction_v1_seed42_full"
            / "config.json"
        ),
        (
            PROJECT
            / "runs/gl_interaction_v1_1_seed42_newmodels"
            / "config.json"
        ),
    ]

    configs = [
        json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )
        for path in references
    ]

    config = configs[0]

    check_keys = HP + (
        "seed",
        "dataset_sha256",
        "fold_sha256",
        "cache_index_sha256",
    )

    assert all(
        config[key] == configs[1][key]
        for key in check_keys
    ), "Original V1/V1.1 config mismatch"

    current_hashes = {
        "dataset_sha256": base.sha256_file(
            base.CSV_PATH
        ),
        "fold_sha256": base.sha256_file(
            base.FOLD_PATH
        ),
        "cache_index_sha256": base.sha256_file(
            base.FEATURE_ROOT / "cache_index.json"
        ),
    }

    assert all(
        config[key] == value
        for key, value in current_hashes.items()
    ), "Reference data hashes changed"

    run_config = {
        "version": "quality_fusion_v2_batch_1",
        "seeds": args.seeds,
        "models": list(MODES),
        "hyperparameters": {
            key: config[key]
            for key in HP
        },
        **current_hashes,
        "base_sha256": base.sha256_file(
            base.__file__
        ),
        "script_sha256": base.sha256_file(
            __file__
        ),
        "reference_config_sha256": [
            base.sha256_file(path)
            for path in references
        ],
        "torch_version": str(
            torch.__version__
        ),
        "numpy_version": np.__version__,
        "python_version": sys.version,
        "device": "cpu",
        "threads": args.threads,
        "local_weight_range": [
            0.25,
            0.75,
        ],
        "q_std_floor": 0.01,
        "q_z_clip": [
            -5,
            5,
        ],
        "outer_epoch_policy": (
            "median of three corresponding "
            "inner best epochs"
        ),
        "evaluation_status": (
            "exploratory: architecture motivated "
            "using prior outer OOF"
        ),
    }

    run_config["fingerprint"] = (
        base.config_hash(run_config)
    )

    config_path = (
        root / "config.json"
    )

    if root.exists() and any(
        root.iterdir()
    ):
        assert config_path.is_file(), (
            "Nonempty directory without config; "
            "choose a NEW run-root"
        )

        previous = json.loads(
            config_path.read_text(
                encoding="utf-8"
            )
        )

        assert (
            previous["fingerprint"]
            == run_config["fingerprint"]
        ), (
            "Resume configuration changed; "
            "choose a NEW run-root"
        )

    else:
        root.mkdir(
            parents=True,
            exist_ok=True,
        )

        base.write_json(
            config_path,
            run_config,
        )

        shutil.copyfile(
            __file__,
            root / "source_batch.py",
        )

        shutil.copyfile(
            base.__file__,
            root / "source_base.py",
        )

    print(
        "CONFIG:",
        json.dumps(
            run_config,
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )

    rows, labels, data, manifest = (
        base.load_assets()
    )

    audit(
        rows,
        labels,
        data,
        manifest,
    )

    quality_diagnostic(root)

    smoke(
        data,
        labels,
        config,
    )

    started = time.time()

    total = (
        len(args.seeds)
        * len(MODES)
        * 20
    )

    completed = 0

    inner_results = {}
    epoch_rows = []
    outer_rows = []
    oof = []

    print(
        f"PLAN: {total} fits; "
        f"{len(args.seeds)} seeds; "
        "CPU only; no video extraction",
        flush=True,
    )



    for seed in args.seeds:
        for outer, fold in enumerate(
            manifest["folds"]
        ):
            for mode in MODES:
                best_epochs = []

                for inner, split in enumerate(
                    fold["inner"]
                ):
                    split_seed = (
                        seed
                        + outer * 100
                        + inner * 10
                    )

                    folder = (
                        root
                        / f"seed_{seed}"
                        / "inner"
                        / f"outer_{outer}"
                        / f"inner_{inner}"
                        / mode
                    )

                    result = fit(
                        mode=mode,
                        seed=split_seed,
                        train_indices=list(
                            map(int, split["train"])
                        ),
                        eval_indices=list(
                            map(int, split["val"])
                        ),
                        data=data,
                        labels=labels,
                        config=config,
                        folder=folder,
                    )

                    best_epochs.append(
                        result["best_epoch"]
                    )

                    inner_results[
                        (seed, outer, inner, mode)
                    ] = result

                    completed += 1

                    print(
                        f"PROGRESS {completed}/{total} "
                        f"elapsed="
                        f"{(time.time()-started)/60:.1f}min",
                        flush=True,
                    )

                epoch_rows.append({
                    "seed": seed,
                    "outer_fold": outer,
                    "model": mode,
                    "inner_best_epochs": json.dumps(
                        best_epochs
                    ),
                    "selected_epochs": int(
                        statistics.median(
                            best_epochs
                        )
                    ),
                })

                save_csv(
                    root / "selected_epochs.csv",
                    epoch_rows,
                )

    inner_table = []

    for key, result in inner_results.items():
        seed, outer, inner, mode = key

        inner_table.append({
            "seed": seed,
            "outer_fold": outer,
            "inner": inner,
            "model": mode,
            "best_epoch": result["best_epoch"],
            "accuracy": result["metrics"]["accuracy"],
            "macro_f1": result["metrics"]["macro_f1"],
        })

    save_csv(
        root / "inner_results.csv",
        inner_table,
    )

    print(
        "ALL INNER FITS COMPLETE; "
        "epoch schedule frozen; START OUTER",
        flush=True,
    )

    schedule = {
        (
            row["seed"],
            row["outer_fold"],
            row["model"],
        ): row["selected_epochs"]
        for row in epoch_rows
    }

    for seed in args.seeds:
        for outer, fold in enumerate(
            manifest["folds"]
        ):
            for mode in MODES:
                folder = (
                    root
                    / f"seed_{seed}"
                    / "outer"
                    / f"outer_{outer}"
                    / mode
                )

                result = fit(
                    mode=mode,
                    seed=seed + outer * 100 + 90,
                    train_indices=list(
                        map(int, fold["trainval"])
                    ),
                    eval_indices=list(
                        map(int, fold["test"])
                    ),
                    data=data,
                    labels=labels,
                    config=config,
                    folder=folder,
                    epochs=schedule[
                        (seed, outer, mode)
                    ],
                )

                current_metrics = (
                    result["metrics"]
                )

                outer_rows.append({
                    "seed": seed,
                    "outer_fold": outer,
                    "model": mode,
                    "epochs": result["best_epoch"],
                    "accuracy": (
                        current_metrics["accuracy"]
                    ),
                    "macro_f1": (
                        current_metrics["macro_f1"]
                    ),
                    "balanced_accuracy": (
                        current_metrics[
                            "balanced_accuracy"
                        ]
                    ),
                })

                oof.extend([
                    dict(
                        row,
                        seed=seed,
                        outer_fold=outer,
                        model=mode,
                    )
                    for row in result["predictions"]
                ])

                save_csv(
                    root / "outer_fold_results.csv",
                    outer_rows,
                )

                save_csv(
                    root / "oof_predictions.csv",
                    oof,
                )

                completed += 1

                print(
                    f"PROGRESS {completed}/{total} "
                    f"elapsed="
                    f"{(time.time()-started)/60:.1f}min",
                    flush=True,
                )

    report(
        root,
        args.seeds,
    )

    base.write_json(
        root / "COMPLETE.json",
        {
            "status": "complete",
            "fits": completed,
            "seconds": time.time() - started,
            "finished_at": (
                datetime.now().isoformat()
            ),
        },
    )


if __name__ == "__main__":
    main()

