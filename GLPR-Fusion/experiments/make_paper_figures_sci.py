

"""Publication-ready figures and one consolidated ablation table.

Expected input files:
  runs/core_stability_3x5_v1/oof_predictions.csv
  runs/residual_score_fusion_v1_39d5ce3ba2a7/oof_predictions.csv
  runs/final_model_ablation_v1_c58d5b6d9ad0/oof_predictions.csv

Each OOF CSV must contain: model, repeat, sample_id, label, prediction.
If available, outer_fold is also checked to verify identical CV partitions.
"""

from pathlib import Path
from datetime import datetime
import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch





def choose_font():
    installed = {item.name for item in font_manager.fontManager.ttflist}
    for candidate in ("Arial", "Liberation Sans", "DejaVu Sans"):
        if candidate in installed:
            return candidate
    return "DejaVu Sans"


def set_publication_style():
    font_name = choose_font()
    plt.rcParams.update({
        "font.family": font_name,
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
    })
    print(f"Publication font: {font_name}", flush=True)


def save_figure(fig, output_dir, stem, dpi=600):
    """Save vector PDF/SVG and high-resolution TIFF/PNG."""
    output_dir = Path(output_dir)
    common = {
        "bbox_inches": "tight",
        "pad_inches": 0.035,
        "facecolor": "white",
        "transparent": False,
    }

    fig.savefig(output_dir / f"{stem}.pdf", format="pdf", **common)
    fig.savefig(output_dir / f"{stem}.svg", format="svg", **common)
    fig.savefig(
        output_dir / f"{stem}.png",
        format="png",
        dpi=dpi,
        **common,
    )
    try:
        fig.savefig(
            output_dir / f"{stem}.tif",
            format="tiff",
            dpi=dpi,
            pil_kwargs={"compression": "tiff_lzw"},
            **common,
        )
    except (TypeError, ValueError):
        fig.savefig(
            output_dir / f"{stem}.tif",
            format="tiff",
            dpi=dpi,
            **common,
        )

    plt.close(fig)
    print(f"Saved: {stem} [PDF, SVG, PNG, TIFF {dpi} dpi]", flush=True)





def calculate_metrics(y_true, y_pred):
    cm = np.bincount(
        3 * y_true + y_pred,
        minlength=9,
    ).reshape(3, 3)

    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)

    if np.any(support == 0):
        raise ValueError("At least one class is absent from an OOF repeat.")

    recall = tp / support
    f1_per_class = np.divide(
        2.0 * tp,
        support + predicted,
        out=np.zeros(3, dtype=float),
        where=(support + predicted) > 0,
    )

    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(np.mean(f1_per_class)),
        "balanced_accuracy": float(np.mean(recall)),
        "recall_normal": float(recall[0]),
        "recall_mild": float(recall[1]),
        "recall_severe": float(recall[2]),
        "confusion_matrix": cm,
    }


def load_model_result(
    key,
    run_dir,
    model_name,
    n_subjects,
    n_repeats,
    expected_class_counts,
):
    csv_path = Path(run_dir) / "oof_predictions.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Cannot find OOF prediction file: {csv_path}")

    frame = pd.read_csv(csv_path, dtype={"sample_id": str})
    required = {"model", "repeat", "sample_id", "label", "prediction"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")

    part = frame.loc[frame["model"].astype(str) == model_name].copy()
    if part.empty:
        available = sorted(frame["model"].astype(str).unique().tolist())
        raise ValueError(
            f"Model '{model_name}' not found in {csv_path}. "
            f"Available model names: {available}"
        )

    part["sample_id"] = part["sample_id"].astype(str)
    metric_rows = []
    subject_signatures = {}
    fold_signatures = {}
    confusion_by_repeat = {}

    repeat_groups = list(part.groupby("repeat", sort=True))
    if len(repeat_groups) != n_repeats:
        raise ValueError(
            f"{model_name}: expected {n_repeats} repeats, "
            f"found {len(repeat_groups)} ({[r for r, _ in repeat_groups]})."
        )

    for repeat, group in repeat_groups:
        group = group.sort_values("sample_id").copy()

        if len(group) != n_subjects:
            raise ValueError(
                f"{model_name}, repeat={repeat}: expected {n_subjects} rows, "
                f"found {len(group)}."
            )
        if group["sample_id"].duplicated().any():
            raise ValueError(
                f"{model_name}, repeat={repeat}: duplicate sample_id found."
            )

        y_true = pd.to_numeric(group["label"], errors="raise").to_numpy(dtype=int)
        y_pred = pd.to_numeric(group["prediction"], errors="raise").to_numpy(dtype=int)

        if not np.isin(y_true, [0, 1, 2]).all():
            raise ValueError(f"{model_name}: labels must be encoded as 0, 1, 2.")
        if not np.isin(y_pred, [0, 1, 2]).all():
            raise ValueError(f"{model_name}: predictions must be encoded as 0, 1, 2.")

        class_counts = np.bincount(y_true, minlength=3)
        if expected_class_counts is not None and not np.array_equal(
            class_counts, np.asarray(expected_class_counts, dtype=int)
        ):
            raise ValueError(
                f"{model_name}, repeat={repeat}: class distribution is "
                f"{class_counts.tolist()}, expected {list(expected_class_counts)}."
            )

        metrics = calculate_metrics(y_true, y_pred)
        confusion_by_repeat[str(repeat)] = metrics.pop("confusion_matrix")

        metric_rows.append({
            "key": key,
            "model": model_name,
            "repeat": str(repeat),
            "n_subjects": len(group),
            **{name: value * 100.0 for name, value in metrics.items()},
        })

        subject_signatures[str(repeat)] = tuple(
            zip(
                group["sample_id"].astype(str).tolist(),
                group["label"].astype(str).tolist(),
            )
        )

        if "outer_fold" in group.columns:
            fold_signatures[str(repeat)] = tuple(
                zip(
                    group["sample_id"].astype(str).tolist(),
                    group["outer_fold"].astype(str).tolist(),
                )
            )

    metrics_frame = pd.DataFrame(metric_rows)
    metric_names = [
        "accuracy",
        "macro_f1",
        "balanced_accuracy",
        "recall_normal",
        "recall_mild",
        "recall_severe",
    ]

    summary = {}
    for metric in metric_names:
        values = metrics_frame[metric].to_numpy(dtype=float)
        summary[metric] = (
            float(np.mean(values)),
            float(np.std(values, ddof=1)),
        )

    print(
        f"Loaded {key:>12s}: {model_name} | "
        f"Accuracy={summary['accuracy'][0]:.2f} ± {summary['accuracy'][1]:.2f}% | "
        f"Macro-F1={summary['macro_f1'][0]:.2f} ± {summary['macro_f1'][1]:.2f}%",
        flush=True,
    )

    return {
        "predictions": part,
        "metrics_frame": metrics_frame,
        "summary": summary,
        "subject_signatures": subject_signatures,
        "fold_signatures": fold_signatures,
        "confusion_by_repeat": confusion_by_repeat,
    }


def validate_comparable_splits(results):
    """Require identical subjects/labels and, when available, identical folds."""
    if "full" not in results:
        raise ValueError("The full-model OOF result is required as the reference.")

    reference = results["full"]
    reference_repeats = set(reference["subject_signatures"])

    all_have_fold_ids = all(
        len(item["fold_signatures"]) == len(item["subject_signatures"])
        for item in results.values()
    )

    for key, item in results.items():
        if set(item["subject_signatures"]) != reference_repeats:
            raise ValueError(
                f"{key}: repeat IDs differ from the full model. "
                "Use the same repeated CV protocol for all ablations."
            )

        for repeat in sorted(reference_repeats):
            if item["subject_signatures"][repeat] != reference["subject_signatures"][repeat]:
                raise ValueError(
                    f"{key}, repeat={repeat}: sample IDs or labels differ from the full model."
                )

            if all_have_fold_ids:
                if item["fold_signatures"][repeat] != reference["fold_signatures"][repeat]:
                    raise ValueError(
                        f"{key}, repeat={repeat}: outer-fold assignments differ from the full model. "
                        "The ablation runs must use identical folds."
                    )

    if all_have_fold_ids:
        print("Split validation: subject IDs, labels, and outer folds are identical.", flush=True)
    else:
        warnings.warn(
            "At least one OOF file has no outer_fold column. Subject IDs and labels "
            "were checked, but identical fold assignments could not be verified.",
            RuntimeWarning,
        )





def latex_escape(text):
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in str(text))


def make_ablation_table(results, output_dir):
    specifications = [
        ("global", "Global only"),
        ("local", "Local temporal-difference branch only"),
        ("concat", "Global + Local (concatenation)"),
        ("local_state", "Local state statistics instead of temporal differences"),
        ("no_pose", "Without pose-statistics classifiers"),
        ("single_kernel", "Single RBF-SVM instead of multi-kernel SVM"),
        ("no_residual", "Without residual correction"),
        ("full", "Full model"),
    ]

    rows = []
    for key, label in specifications:
        if key not in results:
            raise KeyError(f"Missing required ablation result: {key}")
        acc_mean, acc_sd = results[key]["summary"]["accuracy"]
        f1_mean, f1_sd = results[key]["summary"]["macro_f1"]
        rows.append({
            "key": key,
            "Configuration": label,
            "Accuracy (%)": f"{acc_mean:.2f} ± {acc_sd:.2f}",
            "Macro-F1 (%)": f"{f1_mean:.2f} ± {f1_sd:.2f}",
            "accuracy_mean": acc_mean,
            "accuracy_sd": acc_sd,
            "macro_f1_mean": f1_mean,
            "macro_f1_sd": f1_sd,
        })

    frame = pd.DataFrame(rows)
    frame[["Configuration", "Accuracy (%)", "Macro-F1 (%)"]].to_csv(
        output_dir / "table_ablation_sci.csv",
        index=False,
        encoding="utf-8-sig",
    )
    frame.to_csv(
        output_dir / "table_ablation_numeric.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f",
    )

    best_accuracy = frame["accuracy_mean"].max()
    best_f1 = frame["macro_f1_mean"].max()

    latex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Ablation study of the proposed framework.}",
        r"\label{tab:ablation}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{p{0.62\textwidth}cc}",
        r"\hline",
        r"Configuration & Accuracy (\%) & Macro-F1 (\%) \\",
        r"\hline",
    ]

    for row in rows:
        label = latex_escape(row["Configuration"])
        if row["key"] == "full":
            label = r"\textbf{" + label + "}"

        acc = (
            f"{row['accuracy_mean']:.2f} \\pm {row['accuracy_sd']:.2f}"
        )
        f1 = (
            f"{row['macro_f1_mean']:.2f} \\pm {row['macro_f1_sd']:.2f}"
        )
        if np.isclose(row["accuracy_mean"], best_accuracy):
            acc = r"\textbf{$" + acc + r"$}"
        else:
            acc = "$" + acc + "$"
        if np.isclose(row["macro_f1_mean"], best_f1):
            f1 = r"\textbf{$" + f1 + r"$}"
        else:
            f1 = "$" + f1 + "$"

        latex.append(f"{label} & {acc} & {f1} " + r"\\")

    latex += [
        r"\hline",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    (output_dir / "table_ablation_sci.tex").write_text(
        "\n".join(latex),
        encoding="utf-8",
    )

    print("\nConsolidated ablation table:", flush=True)
    print(frame[["Configuration", "Accuracy (%)", "Macro-F1 (%)"]].to_string(index=False), flush=True)





def make_architecture_figure(output_dir, dpi):
    blue = "#3569A8"
    orange = "#C47A32"
    teal = "#398477"
    purple = "#7864A3"
    gray = "#596579"
    text_color = "#202833"
    arrow_color = "#465365"


    fig, ax = plt.subplots(figsize=(7.15, 3.75))
    ax.set_xlim(0.0, 13.5)
    ax.set_ylim(0.05, 7.85)
    ax.axis("off")

    def add_box(x, y, width, height, label, color, fontsize=6.7):
        patch = FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.035,rounding_size=0.07",
            linewidth=0.85,
            edgecolor=color,
            facecolor=to_rgba(color, 0.10),
        )
        ax.add_patch(patch)
        ax.text(
            x + width / 2,
            y + height / 2,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            color=text_color,
            linespacing=1.18,
        )

    def add_arrow(start, end, dashed=False, color=arrow_color, lw=0.8):
        ax.add_patch(FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=7.5,
            linewidth=lw,
            color=color,
            linestyle="--" if dashed else "-",
            shrinkA=2,
            shrinkB=2,
            connectionstyle="arc3,rad=0.0",
        ))


    add_box(0.15, 3.30, 1.25, 1.05, "Walking\nvideo", gray, 7.0)

    add_box(1.90, 5.85, 1.85, 0.95, "Global clips\n16 frames\n112 × 112", blue)
    add_box(1.90, 3.30, 1.85, 0.95, "Lower-body ROI\n16 frames\n224 × 112", orange)
    add_box(1.90, 0.80, 1.85, 0.95, "2-D pose\nkeypoints", teal)

    add_box(4.25, 5.85, 2.00, 0.95, "Global features\nL4 pooling\n1024-D", blue)
    add_box(4.25, 3.30, 2.00, 0.95, "Local motion\nL3 temporal diff.\n768-D", orange, 6.4)
    add_box(4.25, 0.80, 2.00, 0.95, "Pose statistics\nState + motion\n812-D", teal)


    add_box(6.80, 4.65, 1.80, 1.00, "Mixed-kernel\nvideo SVM\n3 class scores", blue, 6.4)
    add_box(6.80, 1.00, 1.80, 1.00, "Pose classifiers\nRBF-SVM +\nExtraTrees", teal, 6.4)
    add_box(9.10, 3.30, 1.80, 1.00, "Initial score\nfusion", purple, 6.7)
    add_box(11.35, 3.30, 1.80, 1.00, "Residual correction\n15 inputs\n48 parameters", purple, 6.3)
    add_box(11.35, 0.80, 1.80, 0.95, "Prediction\nNormal / Mild\nSevere", gray, 6.3)


    add_arrow((1.40, 3.82), (1.90, 6.32))
    add_arrow((1.40, 3.82), (1.90, 3.77))
    add_arrow((1.40, 3.82), (1.90, 1.27))


    add_arrow((3.75, 6.32), (4.25, 6.32))
    add_arrow((3.75, 3.77), (4.25, 3.77))
    add_arrow((3.75, 1.27), (4.25, 1.27))


    add_arrow((2.825, 1.75), (2.825, 3.30), dashed=True, color=teal, lw=0.75)
    ax.text(2.98, 2.48, "Pose-guided ROI", fontsize=6.0, color=teal, va="center")


    add_arrow((6.25, 6.32), (6.80, 5.40))
    add_arrow((6.25, 3.77), (6.80, 4.95))
    add_arrow((6.25, 1.27), (6.80, 1.50))
    add_arrow((8.60, 5.15), (9.10, 4.00))
    add_arrow((8.60, 1.50), (9.10, 3.60))
    add_arrow((10.90, 3.80), (11.35, 3.80))
    add_arrow((12.25, 3.30), (12.25, 1.75))

    ax.text(
        5.25, 7.30,
        "Shared frozen R(2+1)D-18 backbone weights",
        ha="center",
        va="center",
        fontsize=7.0,
        color=blue,
    )
    ax.text(
        7.05, 0.25,
        "Classifier and residual-head fitting uses training-fold subjects only.",
        ha="center",
        va="center",
        fontsize=6.2,
        color=gray,
    )

    save_figure(fig, output_dir, "fig01_model_architecture", dpi=dpi)





def make_confusion_figure(results, output_dir, dpi):
    class_names = ["Normal", "Mild", "Severe"]
    panel_specs = [
        ("concat", "(a) Global-local concatenation"),
        ("full", "(b) Full model"),
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(7.15, 3.10),
        constrained_layout=True,
    )

    mean_rows = []
    repeat_rows = []
    last_image = None

    for ax, (key, panel_title) in zip(axes, panel_specs):
        repeat_percentages = []
        repeat_counts = []

        for repeat, cm in results[key]["confusion_by_repeat"].items():
            row_sums = cm.sum(axis=1, keepdims=True)
            if np.any(row_sums == 0):
                raise ValueError(f"{key}, repeat={repeat}: empty true-class row.")
            percent = 100.0 * cm / row_sums
            repeat_percentages.append(percent)
            repeat_counts.append(cm.astype(float))

            for i in range(3):
                for j in range(3):
                    repeat_rows.append({
                        "model": key,
                        "repeat": repeat,
                        "true_class": class_names[i],
                        "predicted_class": class_names[j],
                        "count": int(cm[i, j]),
                        "row_percentage": float(percent[i, j]),
                    })

        mean_percent = np.mean(repeat_percentages, axis=0)
        mean_count = np.mean(repeat_counts, axis=0)

        for i in range(3):
            for j in range(3):
                mean_rows.append({
                    "model": key,
                    "true_class": class_names[i],
                    "predicted_class": class_names[j],
                    "mean_count": float(mean_count[i, j]),
                    "mean_row_percentage": float(mean_percent[i, j]),
                })

        last_image = ax.imshow(
            mean_percent,
            cmap="Blues",
            vmin=0,
            vmax=100,
            interpolation="nearest",
            aspect="equal",
        )

        for i in range(3):
            for j in range(3):
                value = mean_percent[i, j]
                ax.text(
                    j, i, f"{value:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if value >= 55 else "#172333",
                )

        ax.set_xticks(range(3), labels=class_names)
        ax.set_yticks(range(3), labels=class_names)
        ax.set_xlabel("Predicted class", labelpad=5)
        ax.set_ylabel("True class", labelpad=5)
        ax.set_title(panel_title, loc="left", pad=7, fontweight="normal")
        ax.tick_params(axis="both", length=0, pad=4)
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_linewidth(0.55)
            spine.set_color("#6B7280")

    colorbar = fig.colorbar(
        last_image,
        ax=axes,
        fraction=0.035,
        pad=0.035,
        ticks=[0, 20, 40, 60, 80, 100],
    )
    colorbar.set_label("Mean row-normalized percentage (%)", fontsize=7.5, labelpad=6)
    colorbar.ax.tick_params(labelsize=6.8, length=2.5, width=0.6)

    save_figure(fig, output_dir, "fig02_confusion_matrices", dpi=dpi)

    pd.DataFrame(repeat_rows).to_csv(
        output_dir / "confusion_matrices_per_repeat.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f",
    )
    pd.DataFrame(mean_rows).to_csv(
        output_dir / "confusion_matrices_mean.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f",
    )





def main():
    parser = argparse.ArgumentParser(
        description="Generate publication-ready figures and ablation table."
    )
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--core-dir", default="runs/core_stability_3x5_v1")
    parser.add_argument("--full-dir", default="runs/residual_score_fusion_v1_39d5ce3ba2a7")
    parser.add_argument("--ablation-dir", default="runs/final_model_ablation_v1_c58d5b6d9ad0")
    parser.add_argument("--n-subjects", type=int, default=220)
    parser.add_argument("--n-repeats", type=int, default=3)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    core_dir = root / args.core_dir
    full_dir = root / args.full_dir
    ablation_dir = root / args.ablation_dir

    output_dir = root / "runs" / (
        "paper_figures_sci_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    print("=" * 72, flush=True)
    print("SCI-STYLE PAPER FIGURES: START", flush=True)
    print("Project root:", root, flush=True)
    print("Output directory:", output_dir, flush=True)
    print("=" * 72, flush=True)

    set_publication_style()

    expected_class_counts = [42, 80, 98]
    model_specs = [
        ("global", core_dir, "global_state_only"),
        ("local", core_dir, "local_motion_only"),
        ("concat", core_dir, "concat_l3_g4"),
        ("no_residual", ablation_dir, "without_residual"),
        ("no_pose", ablation_dir, "without_pose_statistics"),
        ("local_state", ablation_dir, "local_state_instead_of_delta"),
        ("single_kernel", ablation_dir, "concat_rbf_instead_of_mkl"),
        ("full", full_dir, "residual_score_r1p0"),
    ]

    results = {}
    per_repeat_frames = []
    for key, directory, model_name in model_specs:
        item = load_model_result(
            key=key,
            run_dir=directory,
            model_name=model_name,
            n_subjects=args.n_subjects,
            n_repeats=args.n_repeats,
            expected_class_counts=expected_class_counts,
        )
        results[key] = item
        per_repeat_frames.append(item["metrics_frame"])


    validate_comparable_splits(results)

    pd.concat(per_repeat_frames, ignore_index=True).to_csv(
        output_dir / "all_per_repeat_metrics.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    summary_rows = []
    for key, item in results.items():
        row = {"key": key}
        for metric, (mean, sd) in item["summary"].items():
            row[f"{metric}_mean_pct"] = mean
            row[f"{metric}_sd_pp"] = sd
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(
        output_dir / "all_summary_metrics.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.6f",
    )

    make_ablation_table(results, output_dir)
    make_architecture_figure(output_dir, dpi=args.dpi)
    make_confusion_figure(results, output_dir, dpi=args.dpi)

    notes = """OUTPUT FILES
- fig01_model_architecture.pdf / .svg: vector architecture figure.
- fig01_model_architecture.tif: 600-dpi TIFF for journal submission.
- fig02_confusion_matrices.pdf / .svg: vector confusion-matrix figure.
- fig02_confusion_matrices.tif: 600-dpi TIFF for journal submission.
- table_ablation_sci.tex: editable LaTeX ablation table (uses table*).
- table_ablation_sci.csv: editable ablation table.
- all_per_repeat_metrics.csv: metrics for each model and repeat.
- all_summary_metrics.csv: mean and sample SD across repeats.
- confusion_matrices_per_repeat.csv and confusion_matrices_mean.csv: source data.

METRIC DEFINITION
For each repeat, metrics are calculated from the 220 out-of-fold subject-level
predictions pooled across the five outer folds. The reported value is mean ±
sample SD across the three repeats. The repeated partitions reuse the same
220 participants; the SD is not an estimate from three independent cohorts.

ABLATION INTERPRETATION NOTES
1. The local-state replacement uses pooled local CNN state features instead of
   explicit temporal-difference features; the replacement also changes feature
   dimensionality (512-D versus 768-D), so interpret this as a feature-design
   comparison rather than a perfectly isolated one-factor test.
2. Removing pose-statistics classifiers retains pose-guided ROI extraction.
   The score-fusion/residual-head input dimension may also change; report this
   implementation detail in the Methods or table note.
3. The single-kernel experiment replaces the mixed-kernel video SVM with a
   single RBF-SVM while retaining the other pipeline components.
4. The architecture labels (frame count, input size, feature dimensions and
   residual-head parameter count) must match the final experiment code before
   submission.
"""
    (output_dir / "figure_table_notes.txt").write_text(notes, encoding="utf-8")

    print("\nSCI-STYLE FIGURE GENERATION COMPLETE", flush=True)
    print("Output directory:", output_dir, flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
