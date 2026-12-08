#!/usr/bin/env python3
"""Zero-shot cross-condition, multi-anchor, cross-vantage (N<->C), and 14-class linear-head transfer.

Directly addresses the remaining adaptation limitations of Part II using the existing
2,600-session controlled captures (``data/controlled/main/flows_{n,c}.npz``) under the
exact 40-round leave-one-round-out + paired bootstrap protocol of ``scripts/adapt_controlled.py``.

Evaluates BOTH ``30pktTCNET_256 + LR`` (Part II Main) and ``p2s_transformer L + LR`` (Part I Main)
across four transfer experiments:
  1. Full 11x11 Zero-Shot Cross-Condition Transfer Matrix (adapt on cond A at k in {1, 5},
     score on unseen cond B + BASE-test retention) at taps N and C.
  2. Multi-Condition Simultaneous Adaptation (adapt a single linear head jointly on
     {RTT200+BW1}, {RTT200+LOSS5}, {RTT200+BW1+LOSS5}, and {ALL_11} at k in {1, 3, 5}).
  3. Cross-Vantage Transfer (N <-> C): adapt on N's target sessions, evaluate on C's flows
     (and vice versa), testing whether ISP-tap calibration transfers to a client-side tap.
  4. Non-Saturated 14-Class (>=30) Sub-Service Few-Shot & Cross-Condition Transfer:
     verifies whether rapid 1-shot delay recovery and cross-condition transfer persist
     when BASE-test sits at 91.8% instead of the 100.0% 5-app ceiling.

Usage:
    uv run python scripts/p1_cross_condition_transfer.py data/controlled/main --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapt_controlled as ac  # noqa: E402
import evaluate_controlled as ec  # noqa: E402
import evaluate_controlled_p0 as p0  # noqa: E402
from analyze_controlled_features import Scorer  # noqa: E402

from quic_p2s.data.preprocess import PPI_MAX_LEN  # noqa: E402
from quic_p2s.provenance import collect as collect_provenance  # noqa: E402

ALL_CONDS = ec.CONDITIONS
ALL_EVAL = ("BASE-test",) + ALL_CONDS

KEY_XFER_PAIRS = [
    ("RTT50", "RTT200"),
    ("RTT100", "RTT200"),
    ("RTT200", "RTT100"),
    ("BW5", "BW1"),
    ("BW1", "BW5"),
    ("LOSS1", "LOSS5"),
    ("LOSS5", "LOSS1"),
    ("RTT200", "BW1"),
    ("BW1", "RTT200"),
    ("BW1", "LOSS5"),
    ("JIT20", "RTT200"),
    ("JIT20", "BW1"),
]

MULTI_SETS = {
    "RTT200+BW1": ("RTT200", "BW1"),
    "RTT200+LOSS5": ("RTT200", "LOSS5"),
    "RTT200+BW1+LOSS5": ("RTT200", "BW1", "LOSS5"),
    "RTT100+BW5+LOSS1": ("RTT100", "BW5", "LOSS1"),
    "ALL_11": ALL_CONDS,
}


def load_side(phase: Path, side: str, model_dir: str, p2s_ckpt: str, device: str) -> dict:
    z = np.load(phase / f"flows_{side}.npz", allow_pickle=False)
    ref = json.loads((phase / f"main_result_{side}.json").read_text(encoding="utf-8"))
    keep = (z["packets"] >= PPI_MAX_LEN) & ~np.isin(z["dir"], ref["logged_out_sessions"])
    ppi = z["ppi"][keep]
    y = z["app"][keep]
    rounds = z["round"][keep]
    group = np.where(z["condition"] == "BASE", np.char.add("BASE-", z["role"]), z["condition"])[keep]
    hosts = np.array([p0.canonical_host(h) for h in z["host"][keep]])
    apps = [str(a) for a in z["apps"]]
    tcnet_chosen = ref["classifiers"]["main: frozen embedding + LR"]["chosen"]
    p2s_chosen = ref["classifiers"].get("auxiliary: L checkpoint + LR", {}).get("chosen") or {"C": 1.0, "class_weight": None}

    tcnet_emb = ec.embed(ppi, model_dir)
    p2s_emb = p0.extract_p2s_features(ppi, p2s_ckpt, device=device)
    return {
        "apps": apps,
        "y": y,
        "rounds": rounds,
        "group": group,
        "hosts": hosts,
        "tcnet": tcnet_emb,
        "p2s": p2s_emb,
        "tcnet_chosen": tcnet_chosen,
        "p2s_chosen": p2s_chosen,
    }


def eval_predictions_vs_orig(
    pred: np.ndarray,
    orig_confs: dict[str, np.ndarray],
    y: np.ndarray,
    rounds: np.ndarray,
    group: np.ndarray,
    scorer: Scorer,
    targets: tuple[str, ...] = ALL_EVAL,
) -> dict[str, dict]:
    out = {}
    for g in targets:
        m = group == g
        c = scorer.confusions(y[m], pred[m], rounds[m])
        out[g] = scorer.row(c, orig_confs[g])
    return out


def run_single_side_experiments(data: dict, side: str, drawn: dict[int, np.ndarray]) -> dict:
    y, rounds, group = data["y"], data["rounds"], data["group"]
    n_cls = len(data["apps"])
    train_m = group == "BASE-train"
    scorer = Scorer(n_cls)
    out: dict = {}

    for bname, X, chosen in (
        ("tcnet_lr", data["tcnet"], data["tcnet_chosen"]),
        ("p2s_lr", data["p2s"], data["p2s_chosen"]),
    ):
        t0 = time.perf_counter()
        orig_pred = ec.lr(chosen["C"], chosen["class_weight"]).fit(X[train_m], y[train_m]).predict(X)
        orig_confs = {g: scorer.confusions(y[group == g], orig_pred[group == g], rounds[group == g]) for g in ALL_EVAL}
        orig_f1 = {g: ec.f1_from_confusion(orig_confs[g].sum(0)) for g in ALL_EVAL}

        # 1. Full 11x11 Zero-Shot Cross-Condition Transfer (k in {1, 5})
        xfer_matrix: dict[str, dict] = {}
        for k in (1, 5):
            xfer_matrix[f"k{k}"] = {}
            for src in ALL_CONDS:
                pred = np.full(len(y), -1, dtype=np.int64)
                for r, d in drawn.items():
                    added = np.isin(rounds, d[:k]) & (group == src)
                    fit = train_m | added
                    rows = np.flatnonzero((rounds == r) & (group != "BASE-train"))
                    pred[rows] = ec.lr(chosen["C"], chosen["class_weight"]).fit(X[fit], y[fit]).predict(X[rows])
                xfer_matrix[f"k{k}"][src] = eval_predictions_vs_orig(pred, orig_confs, y, rounds, group, scorer)

        # 2. Multi-Condition Simultaneous Adaptation (k in {1, 3, 5})
        multi_res: dict[str, dict] = {}
        for mname, srcs in MULTI_SETS.items():
            multi_res[mname] = {}
            ks_use = (1, 3) if mname == "ALL_11" else (1, 3, 5)
            for k in ks_use:
                pred = np.full(len(y), -1, dtype=np.int64)
                for r, d in drawn.items():
                    added = np.isin(rounds, d[:k]) & np.isin(group, srcs)
                    fit = train_m | added
                    rows = np.flatnonzero((rounds == r) & (group != "BASE-train"))
                    pred[rows] = ec.lr(chosen["C"], chosen["class_weight"]).fit(X[fit], y[fit]).predict(X[rows])
                multi_res[mname][f"k{k}"] = eval_predictions_vs_orig(pred, orig_confs, y, rounds, group, scorer)

        out[bname] = {
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "orig_f1": orig_f1,
            "cross_condition": xfer_matrix,
            "multi_condition": multi_res,
        }

        print(f"\n=== [{side.upper()} | {bname}] Key Zero-Shot Cross-Condition Transfer (k=5, Macro-F1 %) ===")
        print(f"  {'Src -> Tgt':20s} | {'Tgt Orig':>8s} | {'ZeroShot':>8s} | {'Delta [95% CI]':>21s} | {'SameCond k5':>11s} | {'BASE@k5':>7s}")
        for src, tgt in KEY_XFER_PAIRS:
            row = xfer_matrix["k5"][src][tgt]
            same = xfer_matrix["k5"][tgt][tgt]
            base = xfer_matrix["k5"][src]["BASE-test"]
            print(
                f"  {src + ' -> ' + tgt:20s} | {orig_f1[tgt]*100:7.1f}% | {row['macro_f1']*100:7.1f}% | "
                f"{row['diff']*100:+6.1f} [{row['ci95'][0]*100:+5.1f}, {row['ci95'][1]*100:+5.1f}] | "
                f"{same['macro_f1']*100:10.1f}% | {base['macro_f1']*100:6.1f}%"
            )

        print(f"\n=== [{side.upper()} | {bname}] Multi-Condition Simultaneous Adaptation (Macro-F1 %) ===")
        print(f"  {'Adapt Set (k)':22s} | {'BASE':>6s} | {'RTT100':>6s} | {'RTT200':>6s} | {'BW5':>6s} | {'BW1':>6s} | {'LOSS5':>6s} | {'Mean11':>6s}")
        print(
            f"  {'Original (k=0)':22s} | {orig_f1['BASE-test']*100:5.1f}% | {orig_f1['RTT100']*100:5.1f}% | "
            f"{orig_f1['RTT200']*100:5.1f}% | {orig_f1['BW5']*100:5.1f}% | {orig_f1['BW1']*100:5.1f}% | "
            f"{orig_f1['LOSS5']*100:5.1f}% | {np.mean([orig_f1[c] for c in ALL_CONDS])*100:5.1f}%"
        )
        for mname, md in multi_res.items():
            for kk in ("k1", "k3", "k5"):
                if kk not in md:
                    continue
                r = md[kk]
                m11 = np.mean([r[c]["macro_f1"] for c in ALL_CONDS])
                print(
                    f"  {f'{mname} ({kk})':22s} | {r['BASE-test']['macro_f1']*100:5.1f}% | "
                    f"{r['RTT100']['macro_f1']*100:5.1f}% | {r['RTT200']['macro_f1']*100:5.1f}% | "
                    f"{r['BW5']['macro_f1']*100:5.1f}% | {r['BW1']['macro_f1']*100:5.1f}% | "
                    f"{r['LOSS5']['macro_f1']*100:5.1f}% | {m11*100:5.1f}%"
                )

    return out


def run_cross_vantage(data_n: dict, data_c: dict, drawn: dict[int, np.ndarray]) -> dict:
    """Adapt on source tap (BASE-train + k_shot target sessions from source tap), evaluate on target tap."""
    out: dict = {}
    focus = ("RTT200", "BW1", "LOSS5")

    for dir_name, src_d, tgt_d in (("N_to_C", data_n, data_c), ("C_to_N", data_c, data_n)):
        out[dir_name] = {}
        n_cls = len(tgt_d["apps"])
        scorer = Scorer(n_cls)
        tr_src = src_d["group"] == "BASE-train"
        tr_tgt = tgt_d["group"] == "BASE-train"

        for bname, key, chosen_key in (("tcnet_lr", "tcnet", "tcnet_chosen"), ("p2s_lr", "p2s", "p2s_chosen")):
            Xs, ys, rs, gs = src_d[key], src_d["y"], src_d["rounds"], src_d["group"]
            Xt, yt, rt, gt = tgt_d[key], tgt_d["y"], tgt_d["rounds"], tgt_d["group"]
            chosen = tgt_d[chosen_key]

            # Reference: target-tap original (trained on target BASE-train only)
            orig_pred = ec.lr(chosen["C"], chosen["class_weight"]).fit(Xt[tr_tgt], yt[tr_tgt]).predict(Xt)
            orig_confs = {g: scorer.confusions(yt[gt == g], orig_pred[gt == g], rt[gt == g]) for g in ("BASE-test",) + focus}

            # Arm 1: Pure cross-vantage (trained on SRC BASE-train + k SRC target sessions -> eval on TGT)
            # Arm 2: Hybrid (trained on TGT BASE-train + k SRC target sessions -> eval on TGT)
            res_b: dict = {"pure_src_to_tgt": {}, "tgt_base_plus_src_shots": {}}
            for arm in ("pure_src_to_tgt", "tgt_base_plus_src_shots"):
                for cond in focus:
                    res_b[arm][cond] = {}
                    for k in (0, 1, 5):
                        pred = np.full(len(yt), -1, dtype=np.int64)
                        for r, d in drawn.items():
                            rows_t = np.flatnonzero((rt == r) & np.isin(gt, (cond, "BASE-test")))
                            if k == 0:
                                X_fit = Xs[tr_src] if arm == "pure_src_to_tgt" else Xt[tr_tgt]
                                y_fit = ys[tr_src] if arm == "pure_src_to_tgt" else yt[tr_tgt]
                            else:
                                add_s = np.isin(rs, d[:k]) & (gs == cond)
                                if arm == "pure_src_to_tgt":
                                    X_fit = np.vstack([Xs[tr_src], Xs[add_s]])
                                    y_fit = np.concatenate([ys[tr_src], ys[add_s]])
                                else:
                                    X_fit = np.vstack([Xt[tr_tgt], Xs[add_s]])
                                    y_fit = np.concatenate([yt[tr_tgt], ys[add_s]])
                            pred[rows_t] = ec.lr(chosen["C"], chosen["class_weight"]).fit(X_fit, y_fit).predict(Xt[rows_t])
                        res_b[arm][cond][f"k{k}"] = eval_predictions_vs_orig(
                            pred, orig_confs, yt, rt, gt, scorer, targets=("BASE-test", cond)
                        )
            out[dir_name][bname] = res_b

            print(f"\n=== Cross-Vantage [{dir_name} | {bname}] (Macro-F1 % on Target Tap) ===")
            for arm in ("pure_src_to_tgt", "tgt_base_plus_src_shots"):
                for cond in focus:
                    k0 = res_b[arm][cond]["k0"][cond]["macro_f1"] * 100
                    k1 = res_b[arm][cond]["k1"][cond]["macro_f1"] * 100
                    k5 = res_b[arm][cond]["k5"][cond]
                    b5 = res_b[arm][cond]["k5"]["BASE-test"]["macro_f1"] * 100
                    print(
                        f"  {arm:24s} | {cond:6s} | k0={k0:5.1f}% -> k1={k1:5.1f}% -> k5={k5['macro_f1']*100:5.1f}% "
                        f"(vs tgt orig: {k5['diff']*100:+5.1f}pp [{k5['ci95'][0]*100:+5.1f},{k5['ci95'][1]*100:+5.1f}]) | BASE@k5={b5:5.1f}%"
                    )
    return out


def run_14class_transfer(data: dict, side: str, drawn: dict[int, np.ndarray]) -> dict:
    """Few-shot & cross-condition transfer on the non-saturated 14-class (>=30) sub-service task (TCNET)."""
    hosts, rounds, group, X = data["hosts"], data["rounds"], data["group"], data["tcnet"]
    train_all = group == "BASE-train"
    # Select hosts with >=15 >=30-pkt flows in BASE-train (14-class sub-service definition)
    u_hosts = sorted(np.unique(hosts).tolist())
    classes_14 = [h for h in u_hosts if int((train_all & (hosts == h)).sum()) >= 15]
    n14 = len(classes_14)
    keep = np.isin(hosts, classes_14)
    Xk, rk, gk = X[keep], rounds[keep], group[keep]
    yk = np.array([classes_14.index(h) for h in hosts[keep]], dtype=np.int64)
    tr_m = gk == "BASE-train"
    scorer = Scorer(n14)

    c_best, w_best = ec.choose_lr(Xk[tr_m], yk[tr_m], rk[tr_m], n14)
    orig_pred = ec.lr(c_best, w_best).fit(Xk[tr_m], yk[tr_m]).predict(Xk)
    orig_confs = {g: scorer.confusions(yk[gk == g], orig_pred[gk == g], rk[gk == g]) for g in ALL_EVAL}
    orig_f1 = {g: ec.f1_from_confusion(orig_confs[g].sum(0)) for g in ALL_EVAL}

    scenarios = {
        "RTT100_self": ("RTT100",),
        "RTT200_self": ("RTT200",),
        "BW1_self": ("BW1",),
        "LOSS5_self": ("LOSS5",),
        "RTT200+BW1_multi": ("RTT200", "BW1"),
        "RTT200+BW1+LOSS5_multi": ("RTT200", "BW1", "LOSS5"),
    }
    res: dict = {"classes": classes_14, "chosen": {"C": c_best, "class_weight": w_best}, "orig_f1": orig_f1, "scenarios": {}}
    focus_eval = ("BASE-test", "RTT100", "RTT200", "BW5", "BW1", "LOSS5")

    print(f"\n=== [{side.upper()} | 14-Class Non-Saturated Sub-Service Transfer (TCNET+LR, BASE={orig_f1['BASE-test']*100:.1f}%)] ===")
    print(f"  {'Scenario (k)':26s} | {'BASE':>6s} | {'RTT100':>6s} | {'RTT200':>6s} | {'BW5':>6s} | {'BW1':>6s} | {'LOSS5':>6s}")
    print(
        f"  {'Original (k=0)':26s} | " + " | ".join(f"{orig_f1[g]*100:5.1f}%" for g in focus_eval)
    )
    for sname, srcs in scenarios.items():
        res["scenarios"][sname] = {}
        for k in (1, 5):
            pred = np.full(len(yk), -1, dtype=np.int64)
            for r, d in drawn.items():
                added = np.isin(rk, d[:k]) & np.isin(gk, srcs)
                fit = tr_m | added
                rows = np.flatnonzero((rk == r) & np.isin(gk, focus_eval))
                pred[rows] = ec.lr(c_best, w_best).fit(Xk[fit], yk[fit]).predict(Xk[rows])
            ev = eval_predictions_vs_orig(pred, orig_confs, yk, rk, gk, scorer, targets=focus_eval)
            res["scenarios"][sname][f"k{k}"] = ev
            print(
                f"  {f'{sname} (k={k})':26s} | " + " | ".join(f"{ev[g]['macro_f1']*100:5.1f}%" for g in focus_eval)
            )
    return res


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("phase_dir", type=Path, default=Path("data/controlled/main"), nargs="?")
    p.add_argument("--model-dir", default="checkpoints/pretrained")
    p.add_argument("--p2s-checkpoint", default="checkpoints/cesnet_l_p2s_transformer_k30_nofs_demb_e15.pt")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, default=Path("results/p1_cross_condition_transfer.json"))
    args = p.parse_args(argv)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    t0 = time.perf_counter()
    data_n = load_side(args.phase_dir, "n", args.model_dir, args.p2s_checkpoint, args.device)
    data_c = load_side(args.phase_dir, "c", args.model_dir, args.p2s_checkpoint, args.device)
    drawn = ac.adaptation_rounds()

    report = {
        "protocol": "40-round LORO, identical adaptation_rounds (seed 0), 2000 paired round bootstraps",
        "side_n": run_single_side_experiments(data_n, "n", drawn),
        "side_c": run_single_side_experiments(data_c, "c", drawn),
        "cross_vantage": run_cross_vantage(data_n, data_c, drawn),
        "subservice_14class_n": run_14class_transfer(data_n, "n", drawn),
        "subservice_14class_c": run_14class_transfer(data_c, "c", drawn),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "provenance": collect_provenance({
            "flows_n": args.phase_dir / "flows_n.npz",
            "flows_c": args.phase_dir / "flows_c.npz",
            "p2s_checkpoint": args.p2s_checkpoint,
            "model_dir": args.model_dir,
        }),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nSaved -> {args.out} ({report['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
