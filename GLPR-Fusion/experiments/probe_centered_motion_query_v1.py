from pathlib import Path
import argparse
import fcntl
import hashlib
import json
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
import probe_motion_query_inner_v1 as mq


BASELINE = mq.BASELINE
PRIMARY = "centered_attention"

RELATIONS = (
    "raw_attention",
    "raw_template_context",
    PRIMARY,
    "centered_time_only",
    "centered_local_only",
    "centered_wrong_patient",
    "centered_no_time",
)

MODES = (BASELINE,) + RELATIONS
C_VALUES, GAMMAS = mq.C_VALUES, mq.GAMMAS


def load_inputs():
    rows, labels, data, manifest = base.load_assets()
    util.audit(rows, labels, data, manifest)

    local = base.PROJECT / "dataset/local_multistage_v1"
    glob = base.PROJECT / "dataset/global_l3_motion_query_v1"
    old = base.PROJECT / "runs/motion_query_inner_v1"

    assert (old / "COMPLETE.json").is_file(), (
        "Previous inner run incomplete"
    )

    prior.validate_inputs(
        local,
        base.PROJECT / "runs/local_multistage_inner_v1",
        rows,
        data,
    )

    cfg = json.loads(
        (old / "config.json").read_text(encoding="utf-8")
    )

    for name, module in (
        ("program", mq),
        ("base", base),
        ("utilities", util),
        ("features", early),
        ("previous_evaluator", prior),
    ):
        assert (
            cfg["sources"][name]
            == base.sha256_file(module.__file__)
        ), "Previous source changed: " + name

    assert cfg["dataset_sha256"] == base.sha256_file(
        base.CSV_PATH
    )
    assert cfg["fold_sha256"] == base.sha256_file(
        base.FOLD_PATH
    )

    gc = json.loads(
        (glob / "config.json").read_text(encoding="utf-8")
    )
    complete = json.loads(
        (glob / "complete.json").read_text(encoding="utf-8")
    )
    index = json.loads(
        (glob / "cache_index.json").read_text(encoding="utf-8")
    )
    original_index = json.loads(
        (base.FEATURE_ROOT / "cache_index.json").read_text(
            encoding="utf-8"
        )
    )

    assert (
        cfg["global_index_sha256"]
        == complete["index_sha256"]
        == base.sha256_file(glob / "cache_index.json")
    )

    assert cfg["local_index_sha256"] == base.sha256_file(
        local / "cache_index.json"
    )

    assert gc["old_cache_index_sha256"] == base.sha256_file(
        base.FEATURE_ROOT / "cache_index.json"
    )

    assert gc["dataset_sha256"] == base.sha256_file(
        base.CSV_PATH
    )

    assert set(index) == {
        r["sample_id"] for r in rows
    }

    queries, keys, gstate = [], [], []

    for row, item in zip(rows, data):
        sid = row["sample_id"]
        path = glob / (sid + ".npz")

        assert base.sha256_file(path) == index[sid], (
            "Global cache changed: " + sid
        )

        with np.load(path, allow_pickle=False) as z:
            assert str(z["sample_id"].item()) == sid

            assert (
                str(z["signature"].item())
                == gc["signature"]
            )

            assert (
                str(z["source_feature_sha256"].item())
                == original_index[sid]
            )

            assert (
                str(z["source_video_sha256"].item())
                == row["sha256"]
            )

            g = z["global_l3_tokens"].copy()

        with np.load(
            local / (sid + ".npz"),
            allow_pickle=False,
        ) as z:
            l = z["local_l3_tokens"].copy()

        assert (
            l.shape
            == g.shape
            == (len(item["g"]), 4, 256)
        )

        assert np.isfinite(l).all()
        assert np.isfinite(g).all()

        queries.append(mq.differences(l))
        keys.append(mq.differences(g))
        gstate.append(early.pooled_state(item["g"]))

    print(
        "VERIFIED: 220 patients, existing global/local "
        "caches; CPU; no extraction",
        flush=True,
    )

    return (
        rows,
        labels,
        manifest,
        queries,
        keys,
        np.stack(gstate),
        old,
        local,
        glob,
    )


def prepare_fold(
    rows, queries, keys, gstate, tr, va
):

    mean_q = np.stack(
        [queries[i].mean(0) for i in tr]
    ).mean(0)

    mean_k = np.stack(
        [keys[i].mean(0) for i in tr]
    ).mean(0)

    positions = np.concatenate([tr, va])
    records, diagnostics = [], []

    bank = sorted(map(int, tr))
    train_set = set(bank)

    for i in positions:
        sid = rows[i]["sample_id"]

        q, k = queries[i], keys[i]
        qc, kc = q - mean_q, k - mean_k



        pool = [j for j in bank if j != int(i)]

        seed = int(
            hashlib.sha256(
                f"centered-motion-v1/{sid}".encode()
            ).hexdigest()[:16],
            16,
        )

        donor = pool[seed % len(pool)]
        assert donor in train_set
        assert donor != int(i)

        dk = keys[donor] - mean_k
        dk = dk[np.arange(len(q)) % len(dk)]

        raw, raw_a = mq.context(
            q, k, mq.PRIMARY, sid
        )

        template = np.broadcast_to(
            mean_k, k.shape
        ).copy()

        template_c, template_a = mq.context(
            q, template, mq.PRIMARY, sid
        )

        centered, center_a = mq.context(
            qc, kc, mq.PRIMARY, sid
        )

        time_c, _ = mq.context(
            qc, kc, "time_only_context", sid
        )

        wrong, _ = mq.context(
            qc, dk, mq.PRIMARY, sid
        )

        no_time, _ = mq.context(
            qc, kc, "attention_no_time", sid
        )

        pairs = {
            "raw_attention": (q, raw),
            "raw_template_context": (q, template_c),
            PRIMARY: (qc, centered),
            "centered_time_only": (qc, time_c),
            "centered_local_only": (
                qc, np.zeros_like(qc)
            ),
            "centered_wrong_patient": (qc, wrong),
            "centered_no_time": (qc, no_time),
        }

        r = dict(
            l3_fine=mq.statistics(q),
            g4_state=gstate[i],
        )

        for mode, (a, b) in pairs.items():
            r[mode] = mq.statistics(
                np.concatenate(
                    [a * b, a - b], axis=-1
                )
            )

        records.append(r)

        if int(i) not in train_set:
            diagnostics.append(
                dict(
                    raw_diagonal=float(
                        np.trace(
                            raw_a, axis1=1, axis2=2
                        ).mean() / 3
                    ),
                    centered_diagonal=float(
                        np.trace(
                            center_a, axis1=1, axis2=2
                        ).mean() / 3
                    ),
                    template_diagonal=float(
                        np.trace(
                            template_a,
                            axis1=1,
                            axis2=2,
                        ).mean() / 3
                    ),
                    raw_vs_template_weights=float(
                        np.abs(
                            raw_a - template_a
                        ).mean()
                    ),
                    centered_entropy=float(
                        (
                            -(
                                center_a
                                * np.log(
                                    center_a.clip(1e-12)
                                )
                            ).sum(-1)
                            / np.log(3)
                        ).mean()
                    ),
                )
            )

    blocks = {
        n: np.stack([r[n] for r in records])
        for n in records[0]
    }

    assert all(
        np.isfinite(x).all()
        for x in blocks.values()
    )

    scaled, scalers = prior.prepare(
        blocks,
        np.arange(len(tr)),
        np.arange(len(tr), len(positions)),
    )

    diagnostic = pd.DataFrame(
        diagnostics
    ).mean().to_dict()

    return (
        scaled,
        scalers,
        mean_q,
        mean_k,
        diagnostic,
    )


def kernels(scaled, factor):
    names = ("l3_fine", "g4_state")

    a = np.concatenate(
        [scaled[n][0] for n in names],
        axis=1,
    )
    b = np.concatenate(
        [scaled[n][1] for n in names],
        axis=1,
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
                gamma=gr * factor * mq.ETA,
            )
        )

        kv[mode] = (
            kv[BASELINE]
            * rbf_kernel(
                br,
                ar,
                gamma=gr * factor * mq.ETA,
            )
        )

    return kt, kv


def run(
    root,
    rows,
    labels,
    manifest,
    queries,
    keys,
    gstate,
    old,
    local,
    glob,
):
    cfg = dict(
        version="centered_motion_query_v1",
        models=MODES,
        primary=PRIMARY,
        C_values=C_VALUES,
        gamma_factors=GAMMAS,
        eta=mq.ETA,
        temperature=mq.TEMPERATURE,
        time_bias=mq.TIME_BIAS,
        centering=(
            "training patient mean of within-clip "
            "temporal differences, per time/channel; "
            "equal patient weights"
        ),
        wrong_patient_control=(
            "donors from current training split only; "
            "exclude self; no label-based matching"
        ),
        dataset_sha256=base.sha256_file(
            base.CSV_PATH
        ),
        fold_sha256=base.sha256_file(
            base.FOLD_PATH
        ),
        global_index_sha256=base.sha256_file(
            glob / "cache_index.json"
        ),
        local_index_sha256=base.sha256_file(
            local / "cache_index.json"
        ),
        previous_config_sha256=base.sha256_file(
            old / "config.json"
        ),
        previous_selection_sha256=base.sha256_file(
            old / "selected_inner_results.csv"
        ),
        sources={
            n: base.sha256_file(p)
            for n, p in (
                ("program", __file__),
                ("query_module", mq.__file__),
                ("base", base.__file__),
                ("utilities", util.__file__),
                ("features", early.__file__),
                ("prior", prior.__file__),
            )
        },
        numpy_version=np.__version__,
        sklearn_version=sklearn.__version__,
        python_version=sys.version,
        outer_test_evaluated=False,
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
        ), "Resume mismatch; choose a new run-root"

    else:
        assert not [
            p for p in root.iterdir()
            if p.name != "worker.lock"
        ]

        base.write_json(cp, cfg)

        shutil.copyfile(
            __file__,
            root / "source_program.py",
        )
        shutil.copyfile(
            mq.__file__,
            root / "source_query_module.py",
        )

    total = (
        5 * 3 * len(GAMMAS)
        * len(C_VALUES) * len(MODES)
    )

    completed = 0
    started = time.time()
    records, selected, diagnostics = [], [], []

    print(
        f"PLAN: {total} inner SVM fits, "
        "including resumed fits; foreground CPU",
        flush=True,
    )

    for outer, fold in enumerate(
        manifest["folds"]
    ):
        for inner, sp in enumerate(
            fold["inner"]
        ):
            tr = np.asarray(
                sp["train"], dtype=int
            )
            va = np.asarray(
                sp["val"], dtype=int
            )

            (
                scaled,
                _,
                mean_q,
                mean_k,
                diagnostic,
            ) = prepare_fold(
                rows, queries, keys, gstate, tr, va
            )

            diagnostics.append(
                dict(
                    outer=outer,
                    inner=inner,
                    **diagnostic,
                )
            )

            folder = root / (
                f"outer_{outer}/inner_{inner}"
            )
            folder.mkdir(
                parents=True, exist_ok=True
            )

            np.savez_compressed(
                folder / "training_templates.npz",
                mean_q=mean_q,
                mean_k=mean_k,
                train_indices=tr,
                val_indices=va,
            )

            for factor in GAMMAS:
                done = (
                    folder / f"gamma_{factor:g}.json"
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
        old / "selected_inner_results.csv"
    )

    for outer in range(5):
        for current_name, old_name in (
            (BASELINE, BASELINE),
            ("raw_attention", mq.PRIMARY),
        ):
            a = df[
                (df.outer == outer)
                & (df.model == current_name)
            ].iloc[0]

            b = previous[
                (previous.outer == outer)
                & (previous.model == old_name)
            ].iloc[0]

            assert (
                a.C == b.C
                and a.gamma_factor == b.gamma_factor
            ), (
                "Reference inner parameters changed: "
                + current_name
            )

            assert abs(
                a.mean_inner_macro_f1
                - b.mean_inner_macro_f1
            ) < 1e-12, (
                "Reference inner score changed: "
                + current_name
            )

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

    util.save_csv(
        root / "template_diagnostics.csv",
        diagnostics,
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

    comparison = pd.DataFrame(
        {
            f"{PRIMARY} - {b}":
                pivot[PRIMARY] - pivot[b]
            for b in MODES
            if b != PRIMARY
        }
    )

    comparison[
        "raw_attention - raw_template_context"
    ] = (
        pivot["raw_attention"]
        - pivot["raw_template_context"]
    )

    util.save_csv(
        root / "within_pool_differences.csv",
        comparison.reset_index().to_dict("records"),
    )

    report = "\n".join(
        [
            "CENTERED_MOTION_QUERY_REPORT_BEGIN",
            f"Run: {root}",
            (
                "INNER DEVELOPMENT ONLY; selected "
                "validation scores are optimistic, "
                "not test performance."
            ),
            (
                "Training pools overlap. Same previously "
                "inspected dataset; no independent confirmation."
            ),
            (
                "Primary: centered_attention. Mean "
                "temporal templates/scalers use current "
                "inner training patients only."
            ),
            (
                "Wrong-patient donors come from training "
                "only, without label selection. "
                "Baseline and raw attention reproduced."
            ),
            "\nMEAN VALIDATION ATTENTION DIAGNOSTICS:",
            pd.DataFrame(diagnostics)
            .drop(columns=["outer", "inner"])
            .mean()
            .to_string(),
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
            "CENTERED_MOTION_QUERY_REPORT_END",
        ]
    )

    (root / "report.txt").write_text(
        report, encoding="utf-8"
    )

    print("\n" + report, flush=True)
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
        "全部模板诊断和内层筛选完成，程序结束。",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-root",
        default="runs/centered_motion_query_inner_v1",
    )

    args = parser.parse_args()
    root = Path(args.run_root)

    if not root.is_absolute():
        root = base.PROJECT / root

    inputs = load_inputs()
    root.mkdir(parents=True, exist_ok=True)

    with (root / "worker.lock").open("a") as lock:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

        run(root, *inputs)


if __name__ == "__main__":
    main()

