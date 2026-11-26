from pathlib import Path
import fcntl
import hashlib
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from threadpoolctl import threadpool_limits

import train_weighted_kernel_fusion_v1 as w


ROOT = Path.cwd()

POSE_FILE = (
    ROOT
    / "runs/pose_motion_mkl_v1_884e662fbee1"
    / "pose_features.npz"
)

FULL_FILE = (
    ROOT
    / "runs/residual_score_fusion_v1_39d5ce3ba2a7"
    / "oof_predictions.csv"
)

FULL_MODEL = "residual_score_r1p0"

ORDER = (
    "LR",
    "LinearSVM",
    "RBFSVM",
    "RandomForest",
    "MLP",
)

LABELS = {
    "LR": "Feature concat. + LR",
    "LinearSVM": "Feature concat. + linear SVM",
    "RBFSVM": "Feature concat. + RBF SVM",
    "RandomForest": "Feature concat. + random forest",
    "MLP": "Feature concat. + MLP",
    "GLPR": "GLPR Fusion",
}

GRIDS = {
    "LR": [
        dict(C=c)
        for c in (0.01, 0.1, 1.0, 10.0, 100.0)
    ],
    "LinearSVM": [
        dict(C=c)
        for c in (0.01, 0.1, 1.0, 10.0, 100.0)
    ],
    "RBFSVM": [
        dict(C=c, gamma_factor=g)
        for g in (0.0625, 0.25, 1.0, 4.0)
        for c in (0.1, 1.0, 10.0, 100.0)
    ],
    "RandomForest": [
        dict(
            min_samples_leaf=leaf,
            max_features=features,
        )
        for leaf in (1, 2, 4)
        for features in ("sqrt", 0.5)
    ],
    "MLP": [
        dict(hidden=hidden, alpha=alpha)
        for hidden in (32, 64)
        for alpha in (0.01, 0.1, 1.0, 10.0)
    ],
}


def prepare(raw, train, test):
    a = raw[train].copy()
    b = raw[test].copy()

    medians = np.array([
        np.median(v[np.isfinite(v)])
        if np.isfinite(v).any()
        else 0.0
        for v in a.T
    ])

    a = np.where(np.isfinite(a), a, medians)
    b = np.where(np.isfinite(b), b, medians)

    scaler = StandardScaler().fit(a)

    a = scaler.transform(a)
    b = scaler.transform(b)

    energy = max(
        float(a.var(axis=0).sum()),
        1e-12,
    )

    return a, b, energy, medians, scaler


def build(name, setting, seed, energy):
    if name == "LR":
        return LogisticRegression(
            C=setting["C"],
            solver="lbfgs",
            max_iter=2000,
            random_state=seed,
        )

    if name == "LinearSVM":
        return LinearSVC(
            C=setting["C"],
            dual=True,
            max_iter=10000,
            random_state=seed,
        )

    if name == "RBFSVM":
        return SVC(
            C=setting["C"],
            kernel="rbf",
            gamma=setting["gamma_factor"] / energy,
            probability=False,
            random_state=seed,
        )

    if name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=256,
            n_jobs=4,
            random_state=seed,
            **setting,
        )

    return MLPClassifier(
        hidden_layer_sizes=(setting["hidden"],),
        alpha=setting["alpha"],
        solver="lbfgs",
        max_iter=200,
        max_fun=15000,
        random_state=seed,
    )


def fit_predict(
    name,
    setting,
    seed,
    energy,
    a,
    target,
    b,
):
    model = build(
        name,
        setting,
        seed,
        energy,
    )

    start = time.time()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter(
            "always",
            ConvergenceWarning,
        )

        with threadpool_limits(
            limits=1,
            user_api="blas",
        ):
            model.fit(a, target)
            prediction = model.predict(b).astype(int)

    convergence = sum(
        issubclass(v.category, ConvergenceWarning)
        for v in caught
    )

    other = sorted({
        str(v.message)
        for v in caught
        if not issubclass(
            v.category,
            ConvergenceWarning,
        )
    })

    for message in other:
        print(
            "MODEL WARNING:",
            message,
            flush=True,
        )

    return (
        prediction,
        model,
        int(convergence),
        time.time() - start,
    )


def reference(frame, repeat, ids, y, folds):
    part = frame[
        (frame["repeat"] == repeat)
        & (frame["model"] == FULL_MODEL)
    ]

    if (
        len(part) != len(ids)
        or part["sample_id"].duplicated().any()
    ):
        raise ValueError(
            "完整模型预测文件缺少样本，或包含重复样本。"
        )

    part = part.set_index("sample_id").loc[ids]

    if not np.array_equal(
        part["label"].to_numpy(int),
        y,
    ):
        raise ValueError(
            "完整模型的标签与当前数据不对应。"
        )

    if not np.array_equal(
        part["outer_fold"].to_numpy(int),
        folds,
    ):
        raise ValueError(
            "完整模型与本次实验的外层划分不同。"
        )

    return part["prediction"].to_numpy(int)


def make_report(
    out,
    y,
    predictions,
    repeats,
    selected,
    start,
):
    records = []

    for name in ORDER + ("GLPR",):
        for rep in repeats:
            r = int(rep["repeat"])
            p = predictions[name][r]

            acc, f1, ba = w.scores(y, p)

            records.append(dict(
                model=name,
                repeat=r,
                seed=int(rep["seed"]),
                correct=int((p == y).sum()),
                accuracy=float(acc),
                macro_f1=float(f1),
                balanced_accuracy=float(ba),
            ))

    metrics = pd.DataFrame(records)

    summary = []

    for name in ORDER + ("GLPR",):
        q = metrics[metrics.model == name]
        row = dict(model=name)

        for metric in (
            "accuracy",
            "macro_f1",
            "balanced_accuracy",
        ):
            row[metric + "_mean"] = float(
                q[metric].mean()
            )
            row[metric + "_std"] = float(
                q[metric].std(ddof=1)
            )

        summary.append(row)

    frame = pd.DataFrame(summary)

    metrics.to_csv(
        out / "repeat_metrics.csv",
        index=False,
    )

    frame.to_csv(
        out / "summary.csv",
        index=False,
    )

    pd.DataFrame(selected).to_csv(
        out / "selected_parameters.csv",
        index=False,
    )

    table = []

    for row in summary:
        table.append(dict(
            method=LABELS[row["model"]],
            accuracy=(
                f"{row['accuracy_mean'] * 100:.2f}"
                " +/- "
                f"{row['accuracy_std'] * 100:.2f}"
            ),
            macro_f1=(
                f"{row['macro_f1_mean'] * 100:.2f}"
                " +/- "
                f"{row['macro_f1_std'] * 100:.2f}"
            ),
        ))

    pd.DataFrame(table).to_csv(
        out / "paper_table.csv",
        index=False,
    )

    best = {
        metric: max(
            row[metric + "_mean"]
            for row in summary
        )
        for metric in ("accuracy", "macro_f1")
    }

    def number(row, metric):
        value = (
            f"{100 * row[metric + '_mean']:.2f}"
            r"\pm"
            f"{100 * row[metric + '_std']:.2f}"
        )

        if (
            abs(
                row[metric + "_mean"]
                - best[metric]
            )
            < 1e-12
        ):
            value = r"\mathbf{" + value + "}"

        return "$" + value + "$"

    latex = [
        r"\begin{table}[t]",
        r"\centering",
        (
            r"\caption{Comparison of standard classification "
            r"baselines using the same cached video and pose "
            r"descriptors. Results are mean $\pm$ sample SD "
            r"in percent across three repetitions.}"
        ),
        r"\label{tab:standard_baselines}",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}p{.43\columnwidth}cc@{}}",
        r"\toprule",
        r"Method & Accuracy & Macro F1\\",
        r"\midrule",
    ]

    for row in summary:
        if row["model"] == "GLPR":
            latex.append(r"\midrule")

        latex.append(
            LABELS[row["model"]]
            + " & "
            + number(row, "accuracy")
            + " & "
            + number(row, "macro_f1")
            + r"\\"
        )

    latex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    (out / "comparison_table.tex").write_text(
        "\n".join(latex),
        encoding="utf-8",
    )

    paragraph = (
        "We compare GLPR Fusion with logistic regression, "
        "linear SVM, RBF SVM, random forest, and a single "
        "hidden layer MLP. All baselines use the concatenation "
        "of the same global, local, and pose descriptors. "
        "Missing value imputation and standardization are "
        "fitted on each training split. Hyperparameters are "
        "selected by mean inner macro F1, with accuracy "
        "used to break ties. All methods use the same three "
        "repetitions of subject level fivefold cross validation.\n"
    )

    (out / "comparison_paragraph.tex").write_text(
        paragraph,
        encoding="utf-8",
    )

    report = "\n".join([
        "FAST_BASELINE_REPORT_BEGIN",
        f"Run: {out}",
        (
            "Inputs for all five new baselines: "
            "global 1024 + local 768 + pose 812 = 2604 features."
        ),
        (
            "New baselines use feature concatenation. "
            "GLPR uses its original mixed kernel and score fusion."
        ),
        (
            "Hyperparameters use three inner folds; "
            "outer folds are used only for evaluation."
        ),
        (
            "The five model families and all candidate "
            "settings were fixed before this run."
        ),
        (
            "GLPR predictions are reused without retraining. "
            "All predeclared baseline results are retained."
        ),
        (
            "Same 220 subjects and previous three partitions; "
            "exploratory development comparison."
        ),
        "\nPER-REPEAT OOF:",
        metrics.to_string(
            index=False,
            float_format=lambda v: f"{v:.5f}",
        ),
        "\nPAPER TABLE (%):",
        pd.DataFrame(table).to_string(index=False),
        (
            "\nThe complete LaTeX table is saved as "
            "comparison_table.tex."
        ),
        (
            "Elapsed minutes: "
            f"{(time.time() - start) / 60:.2f}"
        ),
        "FAST_BASELINE_REPORT_END",
    ])

    (out / "report.txt").write_text(
        report,
        encoding="utf-8",
    )

    print("\n" + report, flush=True)


def main():
    start = time.time()

    rows, y, blocks, repeats, _ = w.load_data()

    ids = [
        row["sample_id"]
        for row in rows
    ]

    with np.load(
        POSE_FILE,
        allow_pickle=False,
    ) as z:
        order = {
            str(s): i
            for i, s in enumerate(z["sample_id"])
        }

        pose = z["all"][
            [order[s] for s in ids]
        ].astype(float)

    raw = np.concatenate(
        [
            blocks["glob"],
            blocks["local"],
            pose,
        ],
        axis=1,
    )

    print(
        "INPUT FEATURES:",
        raw.shape,
        flush=True,
    )

    full = pd.read_csv(
        FULL_FILE,
        dtype={"sample_id": str},
    )

    config = dict(
        version="fast_baselines_v1",
        sklearn=sklearn.__version__,
        source=w.sha(__file__),
        module=w.sha(w.__file__),
        features=hashlib.sha256(
            np.ascontiguousarray(raw).tobytes()
        ).hexdigest(),
        splits=w.hash_config(repeats),
        reference=w.sha(FULL_FILE),
        grids=GRIDS,
        selection=(
            "mean_inner_macro_f1"
            "_then_accuracy_then_grid_order"
        ),
        input=(
            "global1024_local768_pose812"
            "_concatenation"
        ),
        mlp_max_iter=200,
        forest_trees=256,
    )

    out = (
        ROOT
        / "runs"
        / (
            "fast_baselines_v1_"
            + w.hash_config(config)[:12]
        )
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    with (out / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
        except BlockingIOError:
            raise SystemExit(
                "相同实验正在运行，请保留原来的终端。"
            )

        if (out / "COMPLETE.json").is_file():
            print(
                (out / "report.txt").read_text(
                    encoding="utf-8"
                ),
                flush=True,
            )
            return

        w.write(
            out / "config.json",
            config,
        )

        total = (
            sum(
                len(GRIDS[name])
                for name in ORDER
            )
            * 45
            + len(ORDER) * 15
        )

        count = 0

        print(
            "RUN:",
            out,
            flush=True,
        )

        print(
            f"PLAN: {total} fits including resumed fits; "
            "CPU; foreground.",
            flush=True,
        )

        predictions = {
            name: np.full(
                (3, len(y)),
                -1,
                int,
            )
            for name in ORDER + ("GLPR",)
        }

        oof = []
        selected = []

        for rep in repeats:
            r = int(rep["repeat"])
            seed = int(rep["seed"])

            folds = np.full(
                len(y),
                -1,
                int,
            )

            for outer, fold in enumerate(
                rep["folds"]
            ):
                folds[
                    np.asarray(fold["test"], int)
                ] = outer

            predictions["GLPR"][r] = reference(
                full,
                r,
                ids,
                y,
                folds,
            )

            for outer, fold in enumerate(
                rep["folds"]
            ):
                folder = (
                    out
                    / f"repeat_{r}"
                    / f"outer_{outer}"
                )

                folder.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                inner_records = {
                    name: []
                    for name in ORDER
                }

                for inner, split in enumerate(
                    fold["inner"]
                ):
                    tr = np.asarray(
                        split["train"],
                        int,
                    )
                    va = np.asarray(
                        split["val"],
                        int,
                    )

                    a, b, energy, _, _ = prepare(
                        raw,
                        tr,
                        va,
                    )

                    for name in ORDER:
                        dest = (
                            folder
                            / f"inner_{inner}_{name}.json"
                        )

                        if dest.is_file():
                            records = w.read(dest)["scores"]
                            count += len(GRIDS[name])

                        else:
                            print(
                                "START inner "
                                f"repeat={r + 1}/3 "
                                f"outer={outer + 1}/5 "
                                f"inner={inner + 1}/3 "
                                f"{name}",
                                flush=True,
                            )

                            records = []

                            for i, setting in enumerate(
                                GRIDS[name]
                            ):
                                p, _, warn, seconds = (
                                    fit_predict(
                                        name,
                                        setting,
                                        seed + 100 * outer + inner,
                                        energy,
                                        a,
                                        y[tr],
                                        b,
                                    )
                                )

                                values = w.scores(
                                    y[va],
                                    p,
                                )

                                records.append(dict(
                                    accuracy=float(values[0]),
                                    macro_f1=float(values[1]),
                                    convergence_warnings=warn,
                                ))

                                count += 1

                                if (
                                    (i + 1) % 4 == 0
                                    or i + 1 == len(GRIDS[name])
                                ):
                                    print(
                                        f"  FIT {count}/{total} "
                                        f"{name} "
                                        f"candidate={i + 1}/"
                                        f"{len(GRIDS[name])} "
                                        f"last={seconds:.1f}s "
                                        "elapsed="
                                        f"{(time.time() - start) / 60:.1f}min",
                                        flush=True,
                                    )

                            w.write(
                                dest,
                                dict(scores=records),
                            )

                        inner_records[name].append(
                            records
                        )

                tr = np.asarray(
                    fold["trainval"],
                    int,
                )
                te = np.asarray(
                    fold["test"],
                    int,
                )

                a, b, energy, medians, scaler = prepare(
                    raw,
                    tr,
                    te,
                )

                for name in ORDER:
                    values = np.mean(
                        [
                            [
                                [
                                    v["macro_f1"],
                                    v["accuracy"],
                                ]
                                for v in record
                            ]
                            for record in inner_records[name]
                        ],
                        axis=0,
                    )

                    best = min(
                        range(len(GRIDS[name])),
                        key=lambda i: (
                            -round(float(values[i, 0]), 12),
                            -round(float(values[i, 1]), 12),
                            i,
                        ),
                    )

                    setting = GRIDS[name][best]

                    selected.append(dict(
                        repeat=r,
                        outer=outer,
                        model=name,
                        parameters=json.dumps(
                            setting,
                            sort_keys=True,
                        ),
                        mean_inner_macro_f1=float(
                            values[best, 0]
                        ),
                        mean_inner_accuracy=float(
                            values[best, 1]
                        ),
                    ))

                    dest = folder / (
                        name + "_outer.json"
                    )

                    if dest.is_file():
                        record = w.read(dest)

                        p = np.asarray(
                            record["prediction"],
                            int,
                        )

                        warn = record[
                            "convergence_warnings"
                        ]

                    else:
                        print(
                            "START outer "
                            f"repeat={r + 1}/3 "
                            f"outer={outer + 1}/5 "
                            f"{name} {setting}",
                            flush=True,
                        )

                        p, model, warn, _ = fit_predict(
                            name,
                            setting,
                            seed + 100 * outer + 99,
                            energy,
                            a,
                            y[tr],
                            b,
                        )

                        joblib.dump(
                            dict(
                                model=model,
                                medians=medians,
                                scaler=scaler,
                                parameters=setting,
                                training_indices=tr.tolist(),
                            ),
                            folder / (
                                name + "_model.joblib"
                            ),
                        )

                        w.write(
                            dest,
                            dict(
                                prediction=p.tolist(),
                                convergence_warnings=warn,
                            ),
                        )

                    predictions[name][r, te] = p
                    count += 1

                    acc, f1, _ = w.scores(
                        y[te],
                        p,
                    )

                    print(
                        f"OUTER {count}/{total} "
                        f"repeat={r + 1}/3 "
                        f"fold={outer + 1}/5 "
                        f"{name} "
                        f"ACC={acc:.4f} "
                        f"F1={f1:.4f} "
                        f"convergence_warnings={warn}",
                        flush=True,
                    )

                    for i, value in zip(te, p):
                        oof.append(dict(
                            model=name,
                            repeat=r,
                            seed=seed,
                            outer_fold=outer,
                            sample_index=int(i),
                            sample_id=ids[i],
                            label=int(y[i]),
                            prediction=int(value),
                        ))

                pd.DataFrame(oof).to_csv(
                    out / "oof_predictions.csv",
                    index=False,
                )

                pd.DataFrame(selected).to_csv(
                    out / "selected_parameters.csv",
                    index=False,
                )

        make_report(
            out,
            y,
            predictions,
            repeats,
            selected,
            start,
        )

        w.write(
            out / "COMPLETE.json",
            dict(
                fits=count,
                seconds=time.time() - start,
            ),
        )

        print(
            "五个基线及统计全部完成，程序结束。",
            flush=True,
        )


if __name__ == "__main__":
    main()


