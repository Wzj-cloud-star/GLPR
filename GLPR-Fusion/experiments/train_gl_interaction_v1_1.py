
from pathlib import Path
from collections import Counter
import argparse
import csv
import hashlib
import json
import os
import random
import statistics
import time

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold






PROJECT = Path(__file__).resolve().parents[1]

CSV_PATH = PROJECT / "metadata/dataset_v1.csv"
FOLD_PATH = PROJECT / "splits/v1/folds.json"

FEATURE_ROOT = PROJECT / "dataset/gl_temporal_v1"
POSE_ROOT = PROJECT / "dataset/pose_mp_full_v1"

ALL_MODELS = [
    "global_svm",
    "local_svm",
    "concat_svm",
    "concat",
    "fixed",
    "asym_no_temporal",
    "reverse_no_temporal",
    "mlp_no_temporal",
    "asym_temporal",
    "mlp_temporal",
]

SVM_MODELS = {
    "global_svm",
    "local_svm",
    "concat_svm",
}

NEURAL_MODELS = {
    "concat",
    "fixed",
    "asym_no_temporal",
    "reverse_no_temporal",
    "mlp_no_temporal",
    "asym_temporal",
    "mlp_temporal",
}

NUM_CLASSES = 3
INPUT_DIM = 512






def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def json_default(obj):

    if isinstance(obj, Path):
        return str(obj)

    if isinstance(obj, np.integer):
        return int(obj)

    if isinstance(obj, np.floating):
        return float(obj)

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    return str(obj)


def write_json(path, value):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(path.suffix + ".tmp")

    tmp.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            default=json_default,
        ),
        encoding="utf-8",
    )

    tmp.replace(path)


def write_csv(path, rows, fields):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()

        for row in rows:
            writer.writerow({
                k: row.get(k, "")
                for k in fields
            })


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def config_hash(config):

    raw = json.dumps(
        config,
        sort_keys=True,
        ensure_ascii=False,
        default=json_default,
    )

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()






def load_assets():

    print("===== LOAD DATASET =====")

    if not CSV_PATH.is_file():
        raise FileNotFoundError(CSV_PATH)

    if not FOLD_PATH.is_file():
        raise FileNotFoundError(FOLD_PATH)

    if not FEATURE_ROOT.is_dir():
        raise FileNotFoundError(FEATURE_ROOT)

    if not POSE_ROOT.is_dir():
        raise FileNotFoundError(POSE_ROOT)

    dataset_sha = sha256_file(CSV_PATH)

    with CSV_PATH.open(
        encoding="utf-8-sig",
        newline="",
    ) as f:

        rows = list(csv.DictReader(f))

    manifest = json.loads(
        FOLD_PATH.read_text(encoding="utf-8")
    )

    if len(rows) != 220:
        raise RuntimeError(
            f"Expected 220 samples, got {len(rows)}"
        )

    if dataset_sha != manifest["dataset_sha256"]:
        raise RuntimeError(
            "Dataset SHA256 mismatch"
        )

    ids = [r["sample_id"] for r in rows]

    manifest_ids = [
        x["sample_id"]
        for x in manifest["samples"]
    ]

    if ids != manifest_ids:
        raise RuntimeError(
            "CSV and fixed-fold sample order differ"
        )

    labels = np.asarray(
        [int(r["label"]) for r in rows],
        dtype=np.int64,
    )

    if set(labels.tolist()) != {0, 1, 2}:
        raise RuntimeError("Invalid class labels")

    index_path = FEATURE_ROOT / "cache_index.json"

    if not index_path.is_file():
        raise FileNotFoundError(index_path)

    cache_index = json.loads(
        index_path.read_text(encoding="utf-8")
    )

    data = []

    k_distribution = Counter()
    k_by_label = {
        0: Counter(),
        1: Counter(),
        2: Counter(),
    }

    for i, row in enumerate(rows):

        sid = row["sample_id"]

        feature_path = (
            FEATURE_ROOT / (sid + ".npz")
        )

        pose_path = (
            POSE_ROOT / (sid + ".npz")
        )

        if not feature_path.is_file():
            raise FileNotFoundError(feature_path)

        if not pose_path.is_file():
            raise FileNotFoundError(pose_path)

        if cache_index.get(sid) != sha256_file(
            feature_path
        ):
            raise RuntimeError(
                "Feature cache hash mismatch: " + sid
            )

        with np.load(
            feature_path,
            allow_pickle=False,
        ) as z:

            y = int(z["label"].item())

            if y != int(row["label"]):
                raise RuntimeError(
                    "Feature label mismatch: " + sid
                )

            if (
                str(z["sample_id"].item()) != sid
                or str(z["source_sha256"].item())
                != row["sha256"]
            ):
                raise RuntimeError(
                    "Feature identity mismatch: " + sid
                )

            g = z["global_tokens"].copy()
            l = z["local_tokens"].copy()

            token_times = (
                z["token_times_s"].copy()
            )

            frame_indices = (
                z["sample_frame_indices"].copy()
                .astype(np.int64)
            )

            quality = z["clip_quality"].copy()

            positions = (
                z["nominal_input_positions"]
                .copy()
                .astype(np.int64)
            )

        if (
            g.ndim != 3
            or l.shape != g.shape
            or g.shape[1:] != (2, 512)
        ):
            raise RuntimeError(
                "Invalid token shape: " + sid
            )

        k = len(g)

        if (
            token_times.shape != (k, 2)
            or frame_indices.shape != (k, 16)
            or quality.shape != (k,)
        ):
            raise RuntimeError(
                "Invalid temporal metadata: " + sid
            )

        if (
            not np.isfinite(g).all()
            or not np.isfinite(l).all()
            or not np.isfinite(token_times).all()
        ):
            raise RuntimeError(
                "Non-finite features: " + sid
            )






        with np.load(
            pose_path,
            allow_pickle=False,
        ) as p:

            pose_times = (
                p["timestamps_s"].copy()
                .astype(np.float64)
            )

        if (
            frame_indices.min() < 0
            or frame_indices.max() >= len(pose_times)
        ):
            raise RuntimeError(
                "Pose frame index out of range: " + sid
            )

        expected_token_times = pose_times[
            frame_indices[:, positions]
        ]

        if not np.allclose(
            expected_token_times,
            token_times,
            atol=1e-5,
            rtol=0,
        ):
            raise RuntimeError(
                "Token timestamp mismatch: " + sid
            )

        starts = pose_times[
            frame_indices[:, 0]
        ]

        ends = pose_times[
            frame_indices[:, -1]
        ]

        if np.any(ends < starts):
            raise RuntimeError(
                "Invalid clip interval: " + sid
            )

        centers = (starts + ends) / 2.0


        order = np.argsort(
            centers,
            kind="stable",
        )

        g = g[order].astype(np.float32)
        l = l[order].astype(np.float32)

        centers = centers[order]

        data.append({
            "sample_id": sid,
            "g": g,
            "l": l,
            "centers": centers.astype(np.float64),
            "starts": starts[order],
            "ends": ends[order],
            "quality": quality[order],
        })

        k_distribution[k] += 1
        k_by_label[y][k] += 1

    folds = manifest["folds"]

    if len(folds) != 5:
        raise RuntimeError(
            "Expected five outer folds"
        )

    for fold in folds:

        if len(fold["inner"]) != 3:
            raise RuntimeError(
                "Expected three inner folds"
            )

    print("Samples:", len(data))
    print("Class distribution:", dict(Counter(labels)))
    print("K distribution:", dict(k_distribution))
    print("K distribution by label:")

    for label in range(NUM_CLASSES):
        print(
            label,
            dict(k_by_label[label])
        )

    print("Dataset SHA256:", dataset_sha)
    print("Cache samples:", len(cache_index))
    print("LOAD COMPLETE")

    return rows, labels, data, manifest






def fit_scalers(data, train_indices):

    g_values = np.concatenate([
        data[i]["g"].reshape(-1, INPUT_DIM)
        for i in train_indices
    ], axis=0)

    l_values = np.concatenate([
        data[i]["l"].reshape(-1, INPUT_DIM)
        for i in train_indices
    ], axis=0)

    g_mean = g_values.mean(axis=0)
    g_std = g_values.std(axis=0)

    l_mean = l_values.mean(axis=0)
    l_std = l_values.std(axis=0)

    g_std[g_std < 1e-6] = 1.0
    l_std[l_std < 1e-6] = 1.0

    return {
        "g_mean": g_mean.astype(np.float32),
        "g_std": g_std.astype(np.float32),
        "l_mean": l_mean.astype(np.float32),
        "l_std": l_std.astype(np.float32),
    }


class FeatureDataset(Dataset):

    def __init__(
        self,
        indices,
        data,
        labels,
        scalers,
    ):

        self.indices = list(indices)
        self.data = data
        self.labels = labels
        self.scalers = scalers

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):

        i = self.indices[index]
        item = self.data[i]

        g = (
            item["g"] - self.scalers["g_mean"]
        ) / self.scalers["g_std"]

        l = (
            item["l"] - self.scalers["l_mean"]
        ) / self.scalers["l_std"]

        return {
            "g": torch.from_numpy(
                g.astype(np.float32)
            ),
            "l": torch.from_numpy(
                l.astype(np.float32)
            ),
            "centers": torch.from_numpy(
                item["centers"].astype(np.float64)
            ),
            "label": int(self.labels[i]),
            "sample_id": item["sample_id"],
        }


def collate_batch(items):

    batch_size = len(items)

    max_k = max(
        len(x["g"])
        for x in items
    )

    g = np.zeros(
        (batch_size, max_k, 2, INPUT_DIM),
        dtype=np.float32,
    )

    l = np.zeros_like(g)

    time_pos = np.zeros(
        (batch_size, max_k),
        dtype=np.float32,
    )

    mask = np.zeros(
        (batch_size, max_k),
        dtype=bool,
    )

    labels = []
    sample_ids = []

    for i, item in enumerate(items):

        k = len(item["g"])

        g[i, :k] = item["g"].numpy()
        l[i, :k] = item["l"].numpy()

        centers = item["centers"].numpy()

        if k > 1:

            span = centers[-1] - centers[0]

            if span > 1e-8:
                pos = (
                    centers - centers[0]
                ) / span
            else:
                pos = np.zeros(k)

        else:
            pos = np.zeros(1)

        time_pos[i, :k] = pos.astype(np.float32)

        mask[i, :k] = True

        labels.append(item["label"])
        sample_ids.append(item["sample_id"])

    return {
        "g": torch.from_numpy(g),
        "l": torch.from_numpy(l),
        "time_pos": torch.from_numpy(time_pos),
        "mask": torch.from_numpy(mask),
        "labels": torch.tensor(
            labels,
            dtype=torch.long,
        ),
        "sample_ids": sample_ids,
    }






class TimeAwareTemporal(nn.Module):

    def __init__(
        self,
        dim=32,
        heads=4,
        dropout=0.35,
    ):

        super().__init__()

        if dim % heads != 0:
            raise ValueError(
                "dim must be divisible by heads"
            )

        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads

        self.position = nn.Linear(1, dim)

        self.qkv = nn.Linear(
            dim,
            3 * dim,
        )

        self.output = nn.Linear(
            dim,
            dim,
        )

        self.rel_scale = nn.Parameter(
            torch.full((heads,), -2.0)
        )

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.dropout = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
        )

        self.pool_score = nn.Linear(
            dim,
            1,
        )

    def forward(
        self,
        x,
        time_pos,
        mask,
    ):

        b, k, d = x.shape

        x = x + self.position(
            time_pos.unsqueeze(-1)
        )

        qkv = self.qkv(x).reshape(
            b,
            k,
            3,
            self.heads,
            self.head_dim,
        )

        qkv = qkv.permute(
            2, 0, 3, 1, 4
        )

        q, key, value = qkv.unbind(0)

        scores = torch.matmul(
            q,
            key.transpose(-2, -1),
        ) / (self.head_dim ** 0.5)


        distance = torch.abs(
            time_pos.unsqueeze(2)
            - time_pos.unsqueeze(1)
        )

        bias = (
            -F.softplus(
                self.rel_scale
            )[None, :, None, None]
            * distance[:, None, :, :]
        )

        scores = scores + bias


        scores = scores.masked_fill(
            ~mask[:, None, None, :],
            -1e4,
        )

        attention = torch.softmax(
            scores,
            dim=-1,
        )

        out = torch.matmul(
            attention,
            value,
        )

        out = out.transpose(
            1, 2
        ).contiguous().reshape(b, k, d)

        x = self.norm1(
            x + self.dropout(
                self.output(out)
            )
        )

        x = self.norm2(
            x + self.dropout(
                self.ffn(x)
            )
        )


        pool_logits = self.pool_score(
            x
        ).squeeze(-1)

        pool_logits = pool_logits.masked_fill(
            ~mask,
            -1e4,
        )

        weights = torch.softmax(
            pool_logits,
            dim=-1,
        )

        return torch.sum(
            x * weights.unsqueeze(-1),
            dim=1,
        )






def masked_mean(x, mask):

    weights = mask.float().unsqueeze(-1)

    return (
        (x * weights).sum(dim=1)
        / weights.sum(dim=1).clamp_min(1.0)
    )



class GaitFusionNet(nn.Module):

    def __init__(
        self,
        mode,
        dim=32,
        dropout=0.35,
    ):

        super().__init__()

        self.mode = mode
        self.dim = dim

        self.g_proj = nn.Linear(INPUT_DIM, dim)
        self.l_proj = nn.Linear(INPUT_DIM, dim)

        self.token_pos = nn.Parameter(
            torch.zeros(1, 1, 2, dim)
        )

        self.dropout = nn.Dropout(dropout)

        self.summary = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.token_concat = nn.Sequential(
            nn.Linear(2 * dim, 2 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * dim, dim),
        )





        if mode in {
            "asym_no_temporal",
            "asym_temporal",
            "reverse_no_temporal",
        }:

            self.cross_attn = nn.MultiheadAttention(
                embed_dim=dim,
                num_heads=4,
                dropout=dropout,
                batch_first=True,
            )


        if mode in {
            "asym_no_temporal",
            "asym_temporal",
            "reverse_no_temporal",
            "mlp_no_temporal",
            "mlp_temporal",
        }:

            self.cross_norm1 = nn.LayerNorm(dim)
            self.cross_norm2 = nn.LayerNorm(dim)

            self.cross_ffn = nn.Sequential(
                nn.Linear(dim, 4 * dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(4 * dim, dim),
            )

            self.clip_fusion = nn.Sequential(
                nn.Linear(4 * dim, 2 * dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(2 * dim, dim),
                nn.LayerNorm(dim),
            )


        if mode in {
            "mlp_no_temporal",
            "mlp_temporal",
        }:

            hidden = (
                43 if mode == "mlp_no_temporal"
                else 4 * dim
            )

            self.interaction_mlp = nn.Sequential(
                nn.Linear(2 * dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, dim),
            )


        if mode in {
            "asym_temporal",
            "mlp_temporal",
        }:

            self.temporal = TimeAwareTemporal(
                dim=dim,
                heads=4,
                dropout=dropout,
            )

        self.classifier = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, NUM_CLASSES),
        )

    def forward(
        self,
        g,
        l,
        time_pos,
        mask,
    ):

        b, k, t, _ = g.shape

        if t != 2:
            raise RuntimeError(
                "Expected two temporal tokens"
            )

        gp = self.g_proj(g) + self.token_pos
        lp = self.l_proj(l) + self.token_pos





        if self.mode == "concat":

            z = self.token_concat(
                torch.cat([gp, lp], dim=-1)
            )

            mean = z.mean(dim=2)
            delta = z[:, :, 1, :] - z[:, :, 0, :]

            clip = self.summary(
                torch.cat([mean, delta], dim=-1)
            )

            pooled = masked_mean(clip, mask)





        elif self.mode == "fixed":

            z = 0.5 * (gp + lp)

            mean = z.mean(dim=2)
            delta = z[:, :, 1, :] - z[:, :, 0, :]

            clip = self.summary(
                torch.cat([mean, delta], dim=-1)
            )

            pooled = masked_mean(clip, mask)





        else:





            if self.mode in {
                "asym_no_temporal",
                "asym_temporal",
            }:

                q = lp.reshape(
                    b * k, 2, self.dim
                )

                kv = gp.reshape(
                    b * k, 2, self.dim
                )

                interaction, _ = self.cross_attn(
                    q, kv, kv,
                    need_weights=False,
                )





            elif self.mode == "reverse_no_temporal":

                q = gp.reshape(
                    b * k, 2, self.dim
                )

                kv = lp.reshape(
                    b * k, 2, self.dim
                )

                interaction, _ = self.cross_attn(
                    q, kv, kv,
                    need_weights=False,
                )





            elif self.mode in {
                "mlp_no_temporal",
                "mlp_temporal",
            }:

                interaction = self.interaction_mlp(
                    torch.cat([lp, gp], dim=-1)
                ).reshape(
                    b * k, 2, self.dim
                )

                q = lp.reshape(
                    b * k, 2, self.dim
                )

            else:

                raise RuntimeError(
                    "Unknown model mode: " + self.mode
                )





            context = self.cross_norm1(
                q + self.dropout(interaction)
            )

            context = self.cross_norm2(
                context
                + self.dropout(
                    self.cross_ffn(context)
                )
            )

            context = context.reshape(
                b, k, 2, self.dim
            )





            if self.mode == "reverse_no_temporal":



                base = lp
                enhanced = context

            else:



                base = gp
                enhanced = context

            base_mean = base.mean(dim=2)

            base_delta = (
                base[:, :, 1, :]
                - base[:, :, 0, :]
            )

            enhanced_mean = enhanced.mean(dim=2)

            enhanced_delta = (
                enhanced[:, :, 1, :]
                - enhanced[:, :, 0, :]
            )

            clip_features = torch.cat(
                [
                    base_mean,
                    base_delta,
                    enhanced_mean,
                    enhanced_delta,
                ],
                dim=-1,
            )

            clip = self.clip_fusion(clip_features)





            if self.mode in {
                "asym_temporal",
                "mlp_temporal",
            }:

                pooled = self.temporal(
                    clip,
                    time_pos,
                    mask,
                )

            else:

                pooled = masked_mean(
                    clip,
                    mask,
                )

        return self.classifier(pooled)




def calculate_metrics(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2],
    )

    recalls = recall_score(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        average=None,
        zero_division=0,
    )

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                y_pred,
            )
        ),
        "confusion_matrix": cm.tolist(),
        "class_recall": {
            str(i): float(recalls[i])
            for i in range(3)
        },
    }






def evaluate_neural(
    model,
    loader,
    device,
):

    model.eval()

    y_true = []
    y_pred = []
    sample_ids = []

    with torch.inference_mode():

        for batch in loader:

            g = batch["g"].to(device)
            l = batch["l"].to(device)

            pos = batch["time_pos"].to(device)
            mask = batch["mask"].to(device)

            logits = model(
                g,
                l,
                pos,
                mask,
            )

            pred = logits.argmax(dim=1)

            y_true.extend(
                batch["labels"].tolist()
            )

            y_pred.extend(
                pred.cpu().tolist()
            )

            sample_ids.extend(
                batch["sample_ids"]
            )

    metrics = calculate_metrics(
        y_true,
        y_pred,
    )

    return metrics, y_true, y_pred, sample_ids


def train_neural(
    mode,
    outer,
    inner,
    train_indices,
    val_indices,
    data,
    labels,
    scalers,
    run_root,
    device,
    args,
    seed,
):

    run_dir = (
        run_root
        / f"outer_{outer}"
        / f"inner_{inner}"
        / mode
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_config = {
        "mode": mode,
        "outer": outer,
        "inner": inner,
        "seed": seed,
        "dim": args.dim,
        "dropout": args.dropout,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "train_size": len(train_indices),
        "val_size": len(val_indices),
        "selection_metric": "validation_macro_f1",
        "outer_test_evaluated": False,
    }

    run_config["config_hash"] = config_hash(
        run_config
    )

    summary_path = run_dir / "summary.json"

    if summary_path.exists():

        old = json.loads(
            summary_path.read_text(encoding="utf-8")
        )

        if old["config_hash"] != run_config["config_hash"]:
            raise RuntimeError(
                "Existing run configuration mismatch: "
                + str(run_dir)
            )

        print(
            "SKIP COMPLETED:",
            outer,
            inner,
            mode,
        )

        return old

    write_json(
        run_dir / "config.json",
        run_config,
    )

    train_ds = FeatureDataset(
        train_indices,
        data,
        labels,
        scalers,
    )

    val_ds = FeatureDataset(
        val_indices,
        data,
        labels,
        scalers,
    )

    generator = torch.Generator()

    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_batch,
        generator=generator,
        pin_memory=(device.type == "cuda"),
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch,
        pin_memory=(device.type == "cuda"),
    )

    set_seed(seed)

    model = GaitFusionNet(
        mode=mode,
        dim=args.dim,
        dropout=args.dropout,
    ).to(device)

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    criterion = nn.CrossEntropyLoss()

    best_f1 = -1.0
    best_epoch = 0
    best_metrics = None
    best_predictions = None

    patience_count = 0

    history = []
    epoch_times = []

    checkpoint_path = run_dir / "best.pt"

    print(
        f"\nTRAIN {mode} | outer={outer} "
        f"inner={inner} | params={parameter_count}"
    )

    for epoch in range(1, args.epochs + 1):

        start_time = time.time()

        model.train()

        losses = []

        for batch in train_loader:

            g = batch["g"].to(device)
            l = batch["l"].to(device)

            pos = batch["time_pos"].to(device)
            mask = batch["mask"].to(device)

            y = batch["labels"].to(device)

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(
                g,
                l,
                pos,
                mask,
            )

            loss = criterion(
                logits,
                y,
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite training loss"
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )

            optimizer.step()

            losses.append(
                float(loss.item())
            )

        train_loss = float(
            np.mean(losses)
        )

        val_metrics, y_true, y_pred, val_ids = (
            evaluate_neural(
                model,
                val_loader,
                device,
            )
        )

        elapsed = time.time() - start_time

        epoch_times.append(elapsed)

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_balanced_accuracy": (
                val_metrics["balanced_accuracy"]
            ),
            "epoch_seconds": elapsed,
        }

        history.append(record)

        improved = (
            val_metrics["macro_f1"]
            > best_f1 + 1e-8
        )

        if improved:

            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_metrics = val_metrics

            best_predictions = [
                {
                    "sample_id": sid,
                    "label": int(y),
                    "prediction": int(p),
                }
                for sid, y, p in zip(
                    val_ids,
                    y_true,
                    y_pred,
                )
            ]

            cpu_state = {
                k: v.detach().cpu()
                for k, v in model.state_dict().items()
            }

            torch.save(
                {
                    "model_state": cpu_state,
                    "mode": mode,
                    "epoch": epoch,
                    "metrics": best_metrics,
                    "config": run_config,
                    "scalers": scalers,
                },
                checkpoint_path,
            )

            patience_count = 0

        else:

            patience_count += 1

        print(
            f"outer={outer} inner={inner} "
            f"mode={mode} epoch={epoch:02d} "
            f"loss={train_loss:.4f} "
            f"acc={val_metrics['accuracy']:.4f} "
            f"macroF1={val_metrics['macro_f1']:.4f}"
        )

        if patience_count >= args.patience:
            print("EARLY STOP")
            break

    if best_metrics is None:
        raise RuntimeError(
            "No valid best checkpoint"
        )

    write_csv(
        run_dir / "history.csv",
        history,
        [
            "epoch",
            "train_loss",
            "val_accuracy",
            "val_macro_f1",
            "val_balanced_accuracy",
            "epoch_seconds",
        ],
    )

    write_csv(
        run_dir / "val_predictions.csv",
        best_predictions,
        [
            "sample_id",
            "label",
            "prediction",
        ],
    )

    summary = {
        "config_hash": run_config["config_hash"],
        "mode": mode,
        "outer": outer,
        "inner": inner,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_inner_metrics": best_metrics,
        "n_parameters": parameter_count,
        "median_epoch_seconds": float(
            statistics.median(epoch_times)
        ),
        "checkpoint": str(checkpoint_path),
        "outer_test_evaluated": False,
    }

    write_json(
        summary_path,
        summary,
    )

    print(
        "FINISHED:",
        mode,
        json.dumps(
            best_metrics,
            ensure_ascii=False,
        ),
    )

    return summary






def sample_clip_statistics(sample, branch):

    tokens = sample[branch]


    clips = tokens.mean(axis=1)

    mean = clips.mean(axis=0)
    std = clips.std(axis=0)

    return np.concatenate(
        [mean, std],
        axis=0,
    )


def svm_feature(sample, mode):

    if mode == "global_svm":

        return sample_clip_statistics(
            sample,
            "g",
        )

    if mode == "local_svm":

        return sample_clip_statistics(
            sample,
            "l",
        )

    if mode == "concat_svm":

        return np.concatenate([
            sample_clip_statistics(sample, "g"),
            sample_clip_statistics(sample, "l"),
        ])

    raise ValueError(mode)


def train_svm(
    mode,
    outer,
    inner,
    train_indices,
    val_indices,
    data,
    labels,
    run_root,
    seed,
):

    run_dir = (
        run_root
        / f"outer_{outer}"
        / f"inner_{inner}"
        / mode
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_config = {
        "mode": mode,
        "outer": outer,
        "inner": inner,
        "seed": seed,
        "kernel": "rbf",
        "C_grid": [0.1, 1.0, 10.0],
        "gamma_grid": ["scale", 0.001, 0.01],
        "scoring": "macro_f1",
        "internal_cv": 3,
        "outer_test_evaluated": False,
    }

    run_config["config_hash"] = config_hash(
        run_config
    )

    summary_path = run_dir / "summary.json"

    if summary_path.exists():

        old = json.loads(
            summary_path.read_text(encoding="utf-8")
        )

        if old["config_hash"] != run_config["config_hash"]:
            raise RuntimeError(
                "Existing SVM configuration mismatch"
            )

        print(
            "SKIP COMPLETED:",
            outer,
            inner,
            mode,
        )

        return old

    write_json(
        run_dir / "config.json",
        run_config,
    )

    x_train = np.stack([
        svm_feature(data[i], mode)
        for i in train_indices
    ])

    x_val = np.stack([
        svm_feature(data[i], mode)
        for i in val_indices
    ])

    y_train = labels[
        np.asarray(train_indices, dtype=np.int64)
    ]

    y_val = labels[
        np.asarray(val_indices, dtype=np.int64)
    ]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf")),
    ])

    param_grid = {
        "svc__C": [0.1, 1.0, 10.0],
        "svc__gamma": [
            "scale",
            0.001,
            0.01,
        ],
    }

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=seed,
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )

    print(
        f"\nTRAIN {mode} | outer={outer} "
        f"inner={inner}"
    )

    search.fit(
        x_train,
        y_train,
    )

    predictions = search.predict(
        x_val
    )

    metrics = calculate_metrics(
        y_val,
        predictions,
    )

    prediction_rows = []

    for idx, y, p in zip(
        val_indices,
        y_val,
        predictions,
    ):

        prediction_rows.append({
            "sample_id": data[idx]["sample_id"],
            "label": int(y),
            "prediction": int(p),
        })

    write_csv(
        run_dir / "val_predictions.csv",
        prediction_rows,
        [
            "sample_id",
            "label",
            "prediction",
        ],
    )

    joblib.dump(
        search.best_estimator_,
        run_dir / "best.joblib",
    )

    summary = {
        "config_hash": run_config["config_hash"],
        "mode": mode,
        "outer": outer,
        "inner": inner,
        "seed": seed,
        "best_params": search.best_params_,
        "inner_cv_macro_f1": float(
            search.best_score_
        ),
        "best_inner_metrics": metrics,
        "checkpoint": str(
            run_dir / "best.joblib"
        ),
        "outer_test_evaluated": False,
    }

    write_json(
        summary_path,
        summary,
    )

    print(
        "FINISHED:",
        mode,
        json.dumps(
            metrics,
            ensure_ascii=False,
        ),
    )

    return summary






def run_smoke(
    data,
    labels,
    args,
    device,
):

    print("\n===== MODEL SMOKE TEST =====")
    print("Device:", device)

    idx5 = next(
        i for i, x in enumerate(data)
        if len(x["g"]) == 5
    )

    idx1 = next(
        i for i, x in enumerate(data)
        if len(x["g"]) == 1
    )

    selected = [idx5, idx1]

    scalers = fit_scalers(
        data,
        selected,
    )

    dataset = FeatureDataset(
        selected,
        data,
        labels,
        scalers,
    )

    batch = collate_batch([
        dataset[0],
        dataset[1],
    ])

    print(
        "Smoke sample shapes:",
        tuple(batch["g"].shape),
        tuple(batch["mask"].shape),
    )

    for mode in sorted(NEURAL_MODELS):

        set_seed(args.seed)

        model = GaitFusionNet(
            mode,
            dim=args.dim,
            dropout=args.dropout,
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

        g = (
            batch["g"].to(device)
            .detach()
            .requires_grad_(True)
        )

        l = (
            batch["l"].to(device)
            .detach()
            .requires_grad_(True)
        )

        pos = batch["time_pos"].to(device)
        mask = batch["mask"].to(device)
        y = batch["labels"].to(device)

        model.train()

        before = next(
            model.parameters()
        ).detach().clone()

        logits = model(
            g,
            l,
            pos,
            mask,
        )

        if logits.shape != (2, 3):
            raise RuntimeError(
                "Unexpected output shape: " + mode
            )

        if not torch.isfinite(logits).all():
            raise RuntimeError(
                "Non-finite output: " + mode
            )

        loss = F.cross_entropy(
            logits,
            y,
        )

        loss.backward()

        grad_g = float(
            g.grad.abs().sum().item()
        )

        grad_l = float(
            l.grad.abs().sum().item()
        )

        if grad_g <= 0 or grad_l <= 0:
            raise RuntimeError(
                "Global/Local gradient missing: " + mode
            )

        optimizer.step()

        after = next(
            model.parameters()
        ).detach()

        update = float(
            (before - after).abs().max().item()
        )

        if update <= 0:
            raise RuntimeError(
                "Parameters were not updated: " + mode
            )






        model.eval()

        single = collate_batch([
            dataset[1]
        ])

        with torch.inference_mode():

            mixed_logits = model(
                batch["g"].to(device),
                batch["l"].to(device),
                pos,
                mask,
            )

            single_logits = model(
                single["g"].to(device),
                single["l"].to(device),
                single["time_pos"].to(device),
                single["mask"].to(device),
            )

        if not torch.allclose(
            mixed_logits[1],
            single_logits[0],
            atol=1e-5,
            rtol=1e-4,
        ):
            raise RuntimeError(
                "Padding invariance failed: " + mode
            )

        params = sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )

        print(
            f"PASS {mode} | "
            f"params={params} | "
            f"gradG={grad_g:.4e} | "
            f"gradL={grad_l:.4e} | "
            f"update={update:.4e} | "
            "K1/K5 padding PASS"
        )

    print("\nALL NEURAL SMOKE TESTS PASSED")






def run_inner(
    rows,
    labels,
    data,
    manifest,
    args,
    device,
    selected_models,
):

    if device.type == "cuda":

        free, total = torch.cuda.mem_get_info(device)

        print(
            "GPU memory:",
            round(free / 1024**3, 2),
            "GiB free /",
            round(total / 1024**3, 2),
            "GiB total",
        )

        if free < 8 * 1024**3:
            raise RuntimeError(
                "Less than 8 GiB free GPU memory. "
                "Do not start training."
            )

    run_root = Path(args.run_root)

    if not run_root.is_absolute():
        run_root = PROJECT / run_root

    run_config = {
        "experiment": "gl_interaction_v1",
        "seed": args.seed,
        "models": selected_models,
        "dim": args.dim,
        "dropout": args.dropout,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "dataset_sha256": sha256_file(CSV_PATH),
        "fold_sha256": sha256_file(FOLD_PATH),
        "cache_index_sha256": sha256_file(
            FEATURE_ROOT / "cache_index.json"
        ),
        "script_sha256": sha256_file(__file__),
        "device": str(device),
        "outer_test_evaluated": False,
    }

    fingerprint = config_hash(
        run_config
    )

    config_path = run_root / "config.json"

    if run_root.exists() and any(run_root.iterdir()):

        if not config_path.is_file():
            raise RuntimeError(
                "Run directory exists without config. "
                "Choose another --run-root."
            )

        old_config = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        if old_config.get("run_fingerprint") != fingerprint:
            raise RuntimeError(
                "Run configuration changed. "
                "Choose a new --run-root."
            )

        print("RESUME EXISTING EXPERIMENT")

    else:

        run_root.mkdir(
            parents=True,
            exist_ok=True,
        )

        run_config["run_fingerprint"] = fingerprint

        write_json(
            config_path,
            run_config,
        )

    results = []

    folds = manifest["folds"]

    for outer, fold in enumerate(folds):

        trainval = set(
            map(int, fold["trainval"])
        )

        test = set(
            map(int, fold["test"])
        )

        if trainval & test:
            raise RuntimeError(
                "Outer train/test leakage"
            )

        for inner, split in enumerate(fold["inner"]):

            train_indices = list(
                map(int, split["train"])
            )

            val_indices = list(
                map(int, split["val"])
            )

            train_set = set(train_indices)
            val_set = set(val_indices)

            if train_set & val_set:
                raise RuntimeError(
                    "Inner train/val leakage"
                )

            if train_set | val_set != trainval:
                raise RuntimeError(
                    "Inner split does not cover trainval"
                )

            if (train_set | val_set) & test:
                raise RuntimeError(
                    "Outer test leakage"
                )

            if max(train_set | val_set | test) >= len(data):
                raise RuntimeError(
                    "Fold index out of range"
                )

            split_seed = (
                args.seed
                + outer * 100
                + inner * 10
            )

            print("\n" + "=" * 65)
            print(
                f"OUTER {outer} / INNER {inner}"
            )
            print(
                "Train:", len(train_indices),
                "Val:", len(val_indices),
                "Test:", len(test),
            )

            print(
                "Train labels:",
                dict(Counter(labels[train_indices])),
            )

            print(
                "Val labels:",
                dict(Counter(labels[val_indices])),
            )


            scalers = fit_scalers(
                data,
                train_indices,
            )

            split_dir = (
                run_root
                / f"outer_{outer}"
                / f"inner_{inner}"
            )

            split_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            np.savez_compressed(
                split_dir / "feature_scaler.npz",
                **scalers,
            )

            for mode in selected_models:

                if mode in SVM_MODELS:

                    summary = train_svm(
                        mode=mode,
                        outer=outer,
                        inner=inner,
                        train_indices=train_indices,
                        val_indices=val_indices,
                        data=data,
                        labels=labels,
                        run_root=run_root,
                        seed=split_seed,
                    )

                else:

                    summary = train_neural(
                        mode=mode,
                        outer=outer,
                        inner=inner,
                        train_indices=train_indices,
                        val_indices=val_indices,
                        data=data,
                        labels=labels,
                        scalers=scalers,
                        run_root=run_root,
                        device=device,
                        args=args,
                        seed=split_seed,
                    )

                metrics = summary.get(
                    "best_inner_metrics",
                    {},
                )

                results.append({
                    "outer": outer,
                    "inner": inner,
                    "mode": mode,
                    "seed": split_seed,
                    "best_epoch": summary.get(
                        "best_epoch", ""
                    ),
                    "accuracy": metrics.get(
                        "accuracy", ""
                    ),
                    "macro_f1": metrics.get(
                        "macro_f1", ""
                    ),
                    "balanced_accuracy": metrics.get(
                        "balanced_accuracy", ""
                    ),
                    "best_params": json.dumps(
                        summary.get("best_params", {}),
                        ensure_ascii=False,
                    ),
                    "n_parameters": summary.get(
                        "n_parameters", ""
                    ),
                })

                write_csv(
                    run_root / "inner_results.csv",
                    results,
                    [
                        "outer",
                        "inner",
                        "mode",
                        "seed",
                        "best_epoch",
                        "accuracy",
                        "macro_f1",
                        "balanced_accuracy",
                        "best_params",
                        "n_parameters",
                    ],
                )

    write_json(
        run_root / "summary.json",
        {
            "experiment": "gl_interaction_v1",
            "seed": args.seed,
            "completed_inner_splits": 15,
            "models": selected_models,
            "results": results,
            "outer_test_evaluated": False,
        },
    )

    print("\n===== INNER EXPERIMENT COMPLETE =====")
    print("Results:", run_root / "inner_results.csv")
    print("Outer test evaluated: False")






def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=["smoke", "inner"],
        required=True,
    )

    parser.add_argument(
        "--run-root",
        default="runs/gl_interaction_v1_seed42",
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
    )

    parser.add_argument(
        "--device",
        default="cpu",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--dim",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.35,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=60,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    args = parser.parse_args()

    torch.set_num_threads(
        args.threads
    )

    device = torch.device(
        args.device
    )

    if device.type == "cuda":

        visible = os.environ.get(
            "CUDA_VISIBLE_DEVICES",
            "",
        )

        if visible:
            visible_ids = [
                x.strip()
                for x in visible.split(",")
            ]

            if "3" in visible_ids:
                raise RuntimeError(
                    "GPU 3 is prohibited."
                )

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available"
            )

        torch.cuda.set_device(device)

    rows, labels, data, manifest = load_assets()

    if args.stage == "smoke":

        run_smoke(
            data,
            labels,
            args,
            device,
        )

        return

    if args.models == ["all"]:
        selected_models = ALL_MODELS.copy()
    else:
        selected_models = args.models

    unknown = (
        set(selected_models)
        - set(ALL_MODELS)
    )

    if unknown:
        raise ValueError(
            "Unknown models: " + str(unknown)
        )

    run_inner(
        rows,
        labels,
        data,
        manifest,
        args,
        device,
        selected_models,
    )


if __name__ == "__main__":
    main()
