
from pathlib import Path
import fcntl
import hashlib
import json
import shutil
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics.pairwise import euclidean_distances, rbf_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import local_multistage_inner_v1 as early

ROOT = Path.cwd()
BASE = "concat_l3_g4"
SPATIAL = "base_plus_global_contrast"
WEIGHTED = "weighted_rbf_fusion"
MIXED = "mixed_kernel_fusion"
AUTO = "inner_selected_fusion"

FIT_MODES = (BASE, WEIGHTED, MIXED)
ALL = (BASE, SPATIAL, WEIGHTED, MIXED, AUTO)

CS = (.1, 1., 10., 100.)
GAMMAS = (.0625, .25, 1., 4.)
ALPHAS = ("native", .1, .25, .5, .75, .9)
BETAS = (0., .5, 1.)
AUTO_TOLERANCE = .005


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def hash_config(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False
        ).encode()
    ).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)


def save(path, values):
    pd.DataFrame(values).to_csv(
        path, index=False, encoding="utf-8-sig"
    )


def dump(value, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(value, tmp, compress=3)
    tmp.replace(path)


def scores(y, p):
    cm = np.bincount(
        3*y + p, minlength=9
    ).reshape(3, 3).astype(float)

    tp = np.diag(cm)
    a, b = cm.sum(1), cm.sum(0)

    return np.array([
        tp.sum() / cm.sum(),
        np.divide(
            2*tp, a+b,
            out=np.zeros(3),
            where=a+b > 0,
        ).mean(),
        np.divide(
            tp, a,
            out=np.zeros(3),
            where=a > 0,
        ).mean(),
    ])


def load_data():
    metadata = ROOT / "metadata/dataset_v1.csv"
    rows = pd.read_csv(
        metadata, dtype={"sample_id": str}
    ).to_dict("records")
    y = np.array([int(r["label"]) for r in rows], int)

    assert len(rows) == 220
    assert len({r["sample_id"] for r in rows}) == 220

    local, glob = [], []

    for row in rows:
        sid = row["sample_id"]

        with np.load(
            ROOT / "dataset/local_multistage_v1"
            / (sid + ".npz"),
            allow_pickle=False,
        ) as z:
            local.append(
                early.motion_descriptor(
                    z["local_l3_tokens"], sid
                )
            )

        with np.load(
            ROOT / "dataset/gl_temporal_v1"
            / (sid + ".npz"),
            allow_pickle=False,
        ) as z:
            glob.append(
                early.pooled_state(z["global_tokens"])
            )

    blocks = dict(
        local=np.stack(local),
        glob=np.stack(glob),
    )
    assert all(np.isfinite(x).all() for x in blocks.values())

    previous = ROOT / "runs/fusion_stability_3x5_v1"
    repeats = read(previous / "new_splits.json")
    old_cfg = read(previous / "config.json")

    assert old_cfg["dataset_sha256"] == sha(metadata)
    assert old_cfg["splits_sha256"] == hash_config(repeats)
    assert len(repeats) == 3

    print(
        "FEATURES:",
        {n: list(x.shape) for n, x in blocks.items()},
        flush=True,
    )
    return rows, y, blocks, repeats, previous


def prepare(blocks, tr, va):
    data, scalers, distances, energy = {}, {}, {}, {}

    for name, x in blocks.items():
        sc = StandardScaler().fit(x[tr])
        a = sc.transform(x[tr])
        b = sc.transform(x[va])

        e = float(a.var(axis=0).sum())
        assert e > 0

        data[name] = (a, b)
        scalers[name] = sc
        energy[name] = e
        distances[name] = tuple(
            np.maximum(v, 0) / e
            for v in (
                euclidean_distances(a, a, squared=True),
                euclidean_distances(b, a, squared=True),
            )
        )

    a, b = [
        np.concatenate(
            [data[n][j] for n in ("local", "glob")],
            axis=1,
        )
        for j in (0, 1)
    ]

    return dict(
        data=data,
        scalers=scalers,
        distances=distances,
        energy=energy,
        native=energy["glob"] / (
            energy["glob"] + energy["local"]
        ),
        original=(a, b),
        original_energy=float(a.shape[1] * a.var()),
    )


def make_kernel(asset, gg, gl, alpha, beta):
    w = (
        asset["native"]
        if alpha == "native"
        else float(alpha)
    )

    result = []
    for dg, dl in zip(
        asset["distances"]["glob"],
        asset["distances"]["local"],
    ):
        joint = np.exp(
            -w*gg*dg - (1-w)*gl*dl
        )

        if beta == 1:
            result.append(joint)
        else:
            separate = (
                w*np.exp(-gg*dg)
                + (1-w)*np.exp(-gl*dl)
            )
            result.append(
                beta*joint + (1-beta)*separate
            )

    return tuple(result)


def baseline_kernel(asset, gamma):
    a, b = asset["original"]
    g = gamma / asset["original_energy"]
    return (
        rbf_kernel(a, a, gamma=g),
        rbf_kernel(b, a, gamma=g),
    )


def candidates():
    return [
        (c, gg, gl, a, b)
        for gg in GAMMAS
        for gl in GAMMAS
        for a in ALPHAS
        for b in BETAS
        for c in CS
    ]


def best_candidate(records, mode):
    options = []

    for i, param in enumerate(candidates()):
        c, gg, gl, a, b = param

        if mode == WEIGHTED and not (
            gg == gl and b == 1
        ):
            continue

        values = [r["f1"][i] for r in records]
        assert len(values) == 3
        options.append((
            float(np.mean(values)),
            i,
            param,
        ))

    value, i, p = sorted(
        options,
        key=lambda z: (-z[0], z[1]),
    )[0]

    c, gg, gl, a, b = p

    return dict(
        model=mode,
        C=c,
        gamma_global=gg,
        gamma_local=gl,
        global_weight=a,
        joint_fraction=b,
        mean_inner_macro_f1=value,
    )


def reference_predictions(
    frame, model, rep, rows, y, folds
):
    a = frame[
        (frame["repeat"] == rep)
        & (frame.model == model)
    ].sort_values("sample_index")

    assert a.sample_index.tolist() == list(range(220))
    assert a.sample_id.tolist() == [
        r["sample_id"] for r in rows
    ]

    np.testing.assert_array_equal(
        a.label.to_numpy(int), y
    )
    np.testing.assert_array_equal(
        a.outer_fold.to_numpy(int), folds
    )
    return a.prediction.to_numpy(int)


def report(root, y, predictions, repeats, selections):
    metrics, changes = [], []

    for mode in ALL:
        for rep in repeats:
            r = rep["repeat"]
            p = predictions[mode][r]
            s = scores(y, p)

            metrics.append(dict(
                model=mode,
                repeat=r,
                seed=rep["seed"],
                correct=int((p == y).sum()),
                accuracy=float(s[0]),
                macro_f1=float(s[1]),
                balanced_accuracy=float(s[2]),
                **{
                    "recall"+str(k): float(
                        (p[y == k] == k).mean()
                    )
                    for k in range(3)
                },
            ))

    frame = pd.DataFrame(metrics)
    summary = [
        dict(
            model=m,
            **{
                k+"_"+kind: float(
                    getattr(
                        frame[frame.model == m][k],
                        kind,
                    )()
                )
                for k in (
                    "accuracy",
                    "macro_f1",
                    "balanced_accuracy",
                )
                for kind in ("mean", "std")
            },
        )
        for m in ALL
    ]

    for mode in (WEIGHTED, MIXED, AUTO):
        for reference in (BASE, SPATIAL):
            for r in range(3):
                good = predictions[mode][r] == y
                other = predictions[reference][r] == y

                changes.append(dict(
                    comparison=mode+" - "+reference,
                    repeat=r,
                    corrected=int((good & ~other).sum()),
                    newly_wrong=int((~good & other).sum()),
                    net=int(good.sum()-other.sum()),
                ))

    for name, value in (
        ("repeat_metrics.csv", metrics),
        ("summary.csv", summary),
        ("paired_changes.csv", changes),
    ):
        save(root / name, value)

    def show(value):
        return pd.DataFrame(value).to_string(
            index=False,
            float_format=lambda v: f"{v:.5f}",
        )

    text = "\n".join([
        "WEIGHTED_FUSION_REPORT_BEGIN",
        f"Run: {root}",
        (
            "Performance experiment only: existing frozen video "
            "features, original labels and exact previous "
            "three nested partitions."
        ),
        (
            "Weighted RBF selects global/local distance weights. "
            "Mixed kernel additionally selects separate branch "
            "bandwidths and additive/joint mixing."
        ),
        (
            "All weights, bandwidths and C values selected by "
            "inner macro-F1 only; outer labels do not select parameters."
        ),
        (
            "inner_selected_fusion chooses the simplest family "
            "within 0.005 inner macro-F1 of the best family; "
            "policy fixed before outer evaluation."
        ),
        (
            "Cached spatial reference is shown for comparison; "
            "it is not part of the automatic selector."
        ),
        "\nPER-REPEAT OOF:",
        show(metrics),
        "\nMEAN AND SPLIT SD:",
        show(summary),
        "\nPAIRED PATIENT CHANGES:",
        show(changes),
        "\nSELECTED SETTINGS:",
        show(selections),
        (
            "Exploratory evaluation on the same 220 subjects; "
            "repeated predictions are not additional independent subjects."
        ),
        "WEIGHTED_FUSION_REPORT_END",
    ])

    (root / "report.txt").write_text(
        text, encoding="utf-8"
    )
    print("\n"+text, flush=True)


def main():
    rows, y, blocks, repeats, previous = load_data()

    cfg = dict(
        version="weighted_kernel_fusion_v1",
        dataset_sha256=sha(
            ROOT / "metadata/dataset_v1.csv"
        ),
        feature_sha256={
            n: hashlib.sha256(
                np.ascontiguousarray(x).tobytes()
            ).hexdigest()
            for n, x in blocks.items()
        },
        splits_sha256=hash_config(repeats),
        reference_files={
            n: sha(previous / n)
            for n in (
                "selected_parameters.csv",
                "oof_predictions.csv",
            )
        },
        source_sha256=sha(__file__),
        early_sha256=sha(early.__file__),
        C_values=CS,
        gammas=GAMMAS,
        alphas=ALPHAS,
        betas=BETAS,
        auto_tolerance=AUTO_TOLERANCE,
        sklearn_version=sklearn.__version__,
        numpy_version=np.__version__,
    )
    cfg["fingerprint"] = hash_config(cfg)

    root = ROOT / "runs" / (
        "weighted_kernel_fusion_v1_"
        + cfg["fingerprint"][:12]
    )
    root.mkdir(parents=True, exist_ok=True)

    with (root / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
        except BlockingIOError:
            raise SystemExit(
                "同一融合实验正在运行，请勿重复启动。"
            )

        if (root / "config.json").is_file():
            assert read(root / "config.json") == (
                json.loads(json.dumps(cfg))
            )
        else:
            write(root / "config.json", cfg)
            shutil.copyfile(
                __file__, root / "source_program.py"
            )

        print("RUN:", root, flush=True)

        if (root / "COMPLETE.json").is_file():
            print(
                (root / "report.txt").read_text(
                    encoding="utf-8"
                ),
                flush=True,
            )
            print("该实验已完成，未重复训练。", flush=True)
            return

        params = candidates()
        total = len(params)*45 + 45
        count = 0
        started = time.time()
        selected = []

        old_selection = pd.read_csv(
            previous / "selected_parameters.csv"
        )
        old_oof = pd.read_csv(
            previous / "oof_predictions.csv"
        )

        print(
            f"PLAN: {total} small SVM fits including "
            "resumed fits; CPU; foreground; no video extraction",
            flush=True,
        )

        for rep in repeats:
            r = rep["repeat"]

            for outer, fold in enumerate(rep["folds"]):
                records = []

                for inner, split in enumerate(fold["inner"]):
                    tr = np.asarray(split["train"], int)
                    va = np.asarray(split["val"], int)

                    assert not set(tr) & set(va)
                    assert not (
                        set(tr) | set(va)
                    ) & set(fold["test"])

                    dest = root / (
                        f"repeat_{r}/inner/outer_{outer}/"
                        f"inner_{inner}.json"
                    )

                    if dest.is_file():
                        result_pack = read(dest)
                        assert result_pack["fingerprint"] == (
                            cfg["fingerprint"]
                        )
                    else:
                        asset = prepare(blocks, tr, va)
                        values = []
                        last = None
                        kt = kv = None

                        for c, gg, gl, a, b in params:
                            key = (gg, gl, a, b)
                            if key != last:
                                kt, kv = make_kernel(
                                    asset, gg, gl, a, b
                                )
                                last = key

                            p = (
                                SVC(C=c, kernel="precomputed")
                                .fit(kt, y[tr])
                                .predict(kv)
                                .astype(int)
                            )
                            values.append(
                                float(scores(y[va], p)[1])
                            )

                        result_pack = dict(
                            fingerprint=cfg["fingerprint"],
                            f1=values,
                        )
                        write(dest, result_pack)

                    assert len(result_pack["f1"]) == len(params)
                    records.append(result_pack)
                    count += len(params)

                    print(
                        f"INNER {count}/{total} "
                        f"repeat={r+1}/3 outer={outer} "
                        f"inner={inner} "
                        f"elapsed={(time.time()-started)/60:.1f}min",
                        flush=True,
                    )

                ref = old_selection[
                    (old_selection["repeat"] == r)
                    & (old_selection.outer == outer)
                    & (old_selection.model == BASE)
                ]
                assert len(ref) == 1
                v = ref.iloc[0]

                choices = [
                    dict(
                        model=BASE,
                        C=float(v.C),
                        gamma_factor=float(v.gamma_factor),
                        mean_inner_macro_f1=float(
                            v.mean_inner_macro_f1
                        ),
                    )
                ]
                choices.extend(
                    best_candidate(records, m)
                    for m in (WEIGHTED, MIXED)
                )

                for value in choices:
                    selected.append(dict(
                        repeat=r,
                        outer=outer,
                        **value,
                    ))

                top = max(
                    v["mean_inner_macro_f1"]
                    for v in choices
                )
                choice = next(
                    v for v in choices
                    if v["mean_inner_macro_f1"]
                    >= top - AUTO_TOLERANCE
                )

                selected.append(dict(
                    repeat=r,
                    outer=outer,
                    model=AUTO,
                    selected_family=choice["model"],
                    mean_inner_macro_f1=(
                        choice["mean_inner_macro_f1"]
                    ),
                ))

        save(
            root / "selected_parameters.csv",
            selected,
        )
        write(
            root / "SELECTION_FROZEN.json",
            dict(
                fingerprint=cfg["fingerprint"],
                selected=selected,
            ),
        )

        print(
            "ALL PARAMETERS FROZEN. START OUTER EVALUATION",
            flush=True,
        )

        schedule = {
            (s["repeat"], s["outer"], s["model"]): s
            for s in selected
        }
        predictions = {
            m: np.full((3, 220), -1, int)
            for m in ALL
        }
        oof = []

        for rep in repeats:
            r = rep["repeat"]
            fold_ids = np.empty(220, int)

            for outer, fold in enumerate(rep["folds"]):
                fold_ids[
                    np.asarray(fold["test"], int)
                ] = outer

            reference = reference_predictions(
                old_oof, BASE, r, rows, y, fold_ids
            )
            predictions[SPATIAL][r] = reference_predictions(
                old_oof, SPATIAL, r, rows, y, fold_ids
            )

            for outer, fold in enumerate(rep["folds"]):
                tr = np.asarray(fold["trainval"], int)
                te = np.asarray(fold["test"], int)
                asset = prepare(blocks, tr, te)

                folder = root / f"repeat_{r}/outer_{outer}"
                folder.mkdir(parents=True, exist_ok=True)
                asset_path = folder / "feature_assets.joblib"

                if not asset_path.is_file():
                    dump(asset, asset_path)

                asset_sha = sha(asset_path)

                for mode in FIT_MODES:
                    s = schedule[r, outer, mode]
                    dest = folder / (mode + ".json")
                    model_path = folder / (mode + ".joblib")

                    if dest.is_file():
                        result = read(dest)
                        assert result["fingerprint"] == (
                            cfg["fingerprint"]
                        )
                        assert result["model_sha256"] == (
                            sha(model_path)
                        )
                        assert result["assets_sha256"] == asset_sha
                        assert result["test_indices"] == te.tolist()
                        p = np.asarray(result["prediction"], int)
                    else:
                        if mode == BASE:
                            kt, kv = baseline_kernel(
                                asset, s["gamma_factor"]
                            )
                        else:
                            kt, kv = make_kernel(
                                asset,
                                s["gamma_global"],
                                s["gamma_local"],
                                s["global_weight"],
                                s["joint_fraction"],
                            )

                        model = SVC(
                            C=s["C"],
                            kernel="precomputed",
                        ).fit(kt, y[tr])
                        p = model.predict(kv).astype(int)

                        dump(
                            dict(
                                model=model,
                                selection=s,
                                assets_file=str(asset_path),
                                assets_sha256=asset_sha,
                            ),
                            model_path,
                        )

                        write(
                            dest,
                            dict(
                                fingerprint=cfg["fingerprint"],
                                prediction=p.tolist(),
                                test_indices=te.tolist(),
                                model_sha256=sha(model_path),
                                assets_sha256=asset_sha,
                            ),
                        )

                    if mode == BASE:
                        np.testing.assert_array_equal(
                            p,
                            reference[te],
                            err_msg="Baseline predictions changed",
                        )

                    predictions[mode][r, te] = p
                    count += 1
                    ss = scores(y[te], p)

                    print(
                        f"OUTER {count}/{total} "
                        f"repeat={r+1}/3 outer={outer} {mode} "
                        f"ACC={ss[0]:.4f} F1={ss[1]:.4f}",
                        flush=True,
                    )

                choice = schedule[
                    r, outer, AUTO
                ]["selected_family"]
                predictions[AUTO][r, te] = (
                    predictions[choice][r, te]
                )

            for mode in ALL:
                oof.extend(
                    dict(
                        repeat=r,
                        seed=rep["seed"],
                        outer_fold=int(fold_ids[i]),
                        model=mode,
                        sample_index=i,
                        sample_id=rows[i]["sample_id"],
                        label=int(y[i]),
                        prediction=int(predictions[mode][r, i]),
                    )
                    for i in range(220)
                )

            save(root / "oof_predictions.csv", oof)

        assert count == total
        assert all(
            np.isin(p, [0, 1, 2]).all()
            for p in predictions.values()
        )

        report(root, y, predictions, repeats, selected)

        write(
            root / "COMPLETE.json",
            dict(
                fingerprint=cfg["fingerprint"],
                fits=count,
                seconds=time.time()-started,
            ),
        )
        print(
            "加权融合、多核融合及内层自动选择全部完成，程序结束。",
            flush=True,
        )


if __name__ == "__main__":
    main()


