#!/usr/bin/env python3
"""14-class (>=30 pkts) non-saturated sub-service geometry, multi-anchor, and cross-vantage benchmark.

Computes the three analyses previously run only on 5-app so that the 14-class
sub-service benchmark can serve as the primary benchmark throughout the paper:
  1. 14-class Representation Geometry (BASE-test, RTT100, RTT200, BW1, LOSS5, JIT20)
     at taps N and C: Fisher ratio, intra-class radius, min centroid margin,
     Silhouette, global-translation-only recovery, own-centroid nearest-centroid F1,
     paired Linear CKA vs BASE-test, and 40-round LORO Oracle LR.
  2. 14-class Cross-Vantage Transfer (N -> C and C -> N) for RTT100, RTT200, BW1, LOSS5
     at k in {0, 1, 5}.
  3. 14-class Full 11-Condition Mean Macro-F1 for Multi-Condition Anchors
     (RTT200+BW1 at k={1,3,5}, RTT200+BW1+LOSS5 at k=3, ALL_11 at k=3).

Usage:
    uv run python scripts/p2_subservice14_supplement.py data/controlled/main
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix, silhouette_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapt_controlled as ac  # noqa: E402
import evaluate_controlled as ec  # noqa: E402
import evaluate_controlled_p0 as p0  # noqa: E402
from analyze_controlled_features import Scorer  # noqa: E402
from analyze_loss_geometry import linear_cka  # noqa: E402
from p1_cross_condition_transfer import ALL_CONDS, ALL_EVAL, eval_predictions_vs_orig  # noqa: E402

from quic_p2s.data.preprocess import PPI_MAX_LEN  # noqa: E402
from quic_p2s.provenance import collect as collect_provenance  # noqa: E402

FOCUS_GEOM = ("BASE-test", "RTT100", "RTT200", "BW1", "LOSS5", "JIT20")


def load_14class_side(phase: Path, side: str, model_dir: str) -> dict:
    z = np.load(phase / f"flows_{side}.npz", allow_pickle=False)
    ref = json.loads((phase / f"main_result_{side}.json").read_text(encoding="utf-8"))
    keep = (z["packets"] >= PPI_MAX_LEN) & ~np.isin(z["dir"], ref["logged_out_sessions"])
    ppi = z["ppi"][keep]
    rounds = z["round"][keep]
    group = np.where(z["condition"] == "BASE", np.char.add("BASE-", z["role"]), z["condition"])[keep]
    hosts = np.array([p0.canonical_host(h) for h in z["host"][keep]])

    train_all = group == "BASE-train"
    u_hosts = sorted(np.unique(hosts).tolist())
    classes_14 = [h for h in u_hosts if int((train_all & (hosts == h)).sum()) >= 15]
    keep14 = np.isin(hosts, classes_14)

    ppi14 = ppi[keep14]
    r14 = rounds[keep14]
    g14 = group[keep14]
    y14 = np.array([classes_14.index(h) for h in hosts[keep14]], dtype=np.int64)
    emb14 = ec.embed(ppi14, model_dir)

    tr_m = g14 == "BASE-train"
    c_best, w_best = ec.choose_lr(emb14[tr_m], y14[tr_m], r14[tr_m], len(classes_14))
    return {
        "side": side,
        "classes": classes_14,
        "n_cls": len(classes_14),
        "X": emb14,
        "y": y14,
        "rounds": r14,
        "group": g14,
        "chosen": {"C": c_best, "class_weight": w_best},
    }


def cm_f1(y_true: np.ndarray, y_pred: np.ndarray, n_cls: int) -> float:
    return float(ec.f1_from_confusion(confusion_matrix(y_true, y_pred, labels=list(range(n_cls)))))


def compute_geometry_14(data: dict) -> dict:
    X, y, rounds, group, n_cls = data["X"], data["y"], data["rounds"], data["group"], data["n_cls"]
    c_best, w_best = data["chosen"]["C"], data["chosen"]["class_weight"]
    tr_m = group == "BASE-train"

    scaler = StandardScaler().fit(X[tr_m])
    Z = scaler.transform(X)
    clf_base = ec.lr(c_best, w_best).fit(X[tr_m], y[tr_m])
    # Fit a direct LR on Z for global translation evaluation
    clf_z = ec.lr(c_best, w_best)
    # clf_z already has StandardScaler inside ec.lr; use raw X global shift instead:
    mu_base_x = X[tr_m].mean(axis=0, keepdims=True)
    # Per-class mean in BASE-test for paired CKA
    base_m = group == "BASE-test"
    base_pair = {}
    for r in np.unique(rounds[base_m]):
        for c in range(n_cls):
            m = base_m & (rounds == r) & (y == c)
            if m.any():
                base_pair[(int(r), c)] = Z[m].mean(axis=0)

    out = {}
    print(f"\n=== [14-Class Geometry | Tap {data['side'].upper()}] ===")
    print(f"  {'Cond':10s} | {'Orig':>6s} | {'GlobTr':>6s} | {'NC_Own':>6s} | {'Fisher':>6s} | {'IntraR':>6s} | {'MinMrg':>6s} | {'Silh':>6s} | {'CKA_L':>6s} | {'Oracle':>6s}")

    for cond in FOCUS_GEOM:
        cm = group == cond
        Xc, Zc, yc, rc = X[cm], Z[cm], y[cm], rounds[cm]

        # 1. Original LR
        pred_orig = clf_base.predict(Xc)
        orig_f1 = cm_f1(yc, pred_orig, n_cls)

        # 2. Global translation only (subtract single mean shift vector)
        delta_mu = Xc.mean(axis=0, keepdims=True) - mu_base_x
        pred_gt = clf_base.predict(Xc - delta_mu)
        globtr_f1 = cm_f1(yc, pred_gt, n_cls)

        # 3. Class centroids in Z space (for classes present in cond)
        present = [c for c in range(n_cls) if np.any(yc == c)]
        centroids = np.array([Zc[yc == c].mean(axis=0) for c in present])
        # Nearest-centroid (own centroids)
        dists = cdist(Zc, centroids, metric="euclidean")
        pred_nc = np.array([present[i] for i in dists.argmin(axis=1)])
        nc_f1 = cm_f1(yc, pred_nc, n_cls)

        # 4. Class-balanced Fisher ratio tr(S_B) / tr(S_W), IntraR, MinMrg, Silhouette
        grand = centroids.mean(axis=0, keepdims=True)
        sb = float(np.mean(np.sum((centroids - grand) ** 2, axis=1)))
        intra_vars = []
        intra_rads = []
        for idx, c in enumerate(present):
            diff = Zc[yc == c] - centroids[idx]
            sq = np.sum(diff ** 2, axis=1)
            intra_vars.append(float(np.mean(sq)))
            intra_rads.append(float(np.mean(np.sqrt(sq))))
        sw = float(np.mean(intra_vars))
        fisher = sb / max(sw, 1e-12)
        intra_r = float(np.mean(intra_rads))
        pw = cdist(centroids, centroids, metric="euclidean")
        np.fill_diagonal(pw, np.inf)
        min_mrg = float(pw.min())
        silh = float(silhouette_score(Zc, yc))

        # 5. Paired Linear CKA vs BASE-test on shared (round, class) cells
        A_list, B_list = [], []
        for (r, c), vec_b in base_pair.items():
            m = (rc == r) & (yc == c)
            if m.any():
                A_list.append(vec_b)
                B_list.append(Zc[m].mean(axis=0))
        cka_l = linear_cka(np.vstack(A_list), np.vstack(B_list))

        # 6. 40-round LORO Oracle LR (BASE-train + 39 rounds of cond)
        pred_or = np.full(len(yc), -1, dtype=np.int64)
        for r in np.unique(rc):
            te = rc == r
            tr_c = ~te
            X_fit = np.vstack([X[tr_m], Xc[tr_c]])
            y_fit = np.concatenate([y[tr_m], yc[tr_c]])
            pred_or[te] = ec.lr(c_best, w_best).fit(X_fit, y_fit).predict(Xc[te])
        oracle_f1 = cm_f1(yc, pred_or, n_cls)

        out[cond] = {
            "n_flows": int(cm.sum()),
            "n_present_classes": len(present),
            "orig_f1": round(orig_f1, 6),
            "globtr_f1": round(globtr_f1, 6),
            "nc_own_f1": round(nc_f1, 6),
            "fisher": round(fisher, 4),
            "intra_r": round(intra_r, 4),
            "min_mrg": round(min_mrg, 4),
            "silhouette": round(silh, 4),
            "cka_linear": round(cka_l, 4),
            "cka_pairs": len(A_list),
            "oracle_lr_f1": round(oracle_f1, 6),
        }
        print(
            f"  {cond:10s} | {orig_f1*100:5.1f}% | {globtr_f1*100:5.1f}% | {nc_f1*100:5.1f}% | "
            f"{fisher:6.2f} | {intra_r:6.2f} | {min_mrg:6.2f} | {silh:6.3f} | {cka_l:6.3f} | {oracle_f1*100:5.1f}%"
        )
    return out


def compute_cross_vantage_14(data_n: dict, data_c: dict, drawn: dict[int, np.ndarray]) -> dict:
    assert data_n["classes"] == data_c["classes"], "14-class lists differ between N and C!"
    n_cls = data_n["n_cls"]
    scorer = Scorer(n_cls)
    focus = ("RTT100", "RTT200", "BW1", "LOSS5")
    out = {}

    for dir_name, src, tgt in (("N_to_C", data_n, data_c), ("C_to_N", data_c, data_n)):
        Xs, ys, rs, gs = src["X"], src["y"], src["rounds"], src["group"]
        Xt, yt, rt, gt = tgt["X"], tgt["y"], tgt["rounds"], tgt["group"]
        tr_src = gs == "BASE-train"
        tr_tgt = gt == "BASE-train"
        chosen = tgt["chosen"]

        orig_pred = ec.lr(chosen["C"], chosen["class_weight"]).fit(Xt[tr_tgt], yt[tr_tgt]).predict(Xt)
        orig_confs = {g: scorer.confusions(yt[gt == g], orig_pred[gt == g], rt[gt == g]) for g in ALL_EVAL}

        res_dir = {}
        print(f"\n=== [14-Class Cross-Vantage | {dir_name}] (Macro-F1 % on Target Tap) ===")
        for arm in ("pure_src_to_tgt", "tgt_base_plus_src_shots"):
            res_dir[arm] = {}
            for cond in focus:
                res_dir[arm][cond] = {}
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
                    res_dir[arm][cond][f"k{k}"] = eval_predictions_vs_orig(
                        pred, orig_confs, yt, rt, gt, scorer, targets=("BASE-test", cond)
                    )
                k0 = res_dir[arm][cond]["k0"][cond]["macro_f1"] * 100
                k1 = res_dir[arm][cond]["k1"][cond]["macro_f1"] * 100
                k5 = res_dir[arm][cond]["k5"][cond]
                b5 = res_dir[arm][cond]["k5"]["BASE-test"]["macro_f1"] * 100
                print(
                    f"  {arm:24s} | {cond:6s} | k0={k0:5.1f}% -> k1={k1:5.1f}% -> k5={k5['macro_f1']*100:5.1f}% "
                    f"(vs tgt orig: {k5['diff']*100:+5.1f}pp [{k5['ci95'][0]*100:+5.1f},{k5['ci95'][1]*100:+5.1f}]) | BASE@k5={b5:5.1f}%"
                )
        out[dir_name] = res_dir
    return out


def compute_multi_all11_14(data: dict, drawn: dict[int, np.ndarray]) -> dict:
    X, y, rounds, group, n_cls = data["X"], data["y"], data["rounds"], data["group"], data["n_cls"]
    c_best, w_best = data["chosen"]["C"], data["chosen"]["class_weight"]
    tr_m = group == "BASE-train"
    scorer = Scorer(n_cls)

    orig_pred = ec.lr(c_best, w_best).fit(X[tr_m], y[tr_m]).predict(X)
    orig_confs = {g: scorer.confusions(y[group == g], orig_pred[group == g], rounds[group == g]) for g in ALL_EVAL}
    orig_f1 = {g: ec.f1_from_confusion(orig_confs[g].sum(0)) for g in ALL_EVAL}
    orig_m11 = float(np.mean([orig_f1[c] for c in ALL_CONDS]))

    configs = [
        ("RTT200+BW1", ("RTT200", "BW1"), (1, 3, 5)),
        ("RTT200+BW1+LOSS5", ("RTT200", "BW1", "LOSS5"), (3,)),
        ("ALL_11", ALL_CONDS, (3,)),
    ]
    out = {"orig_f1": orig_f1, "orig_mean11": orig_m11, "multi": {}}
    print(f"\n=== [14-Class Full 11-Condition Multi-Anchor | Tap {data['side'].upper()}] ===")
    print(f"  Original (k=0)        | BASE={orig_f1['BASE-test']*100:5.1f}% | RTT100={orig_f1['RTT100']*100:5.1f}% | RTT200={orig_f1['RTT200']*100:5.1f}% | BW1={orig_f1['BW1']*100:5.1f}% | LOSS5={orig_f1['LOSS5']*100:5.1f}% | Mean11={orig_m11*100:5.1f}%")

    for name, srcs, ks in configs:
        out["multi"][name] = {}
        for k in ks:
            pred = np.full(len(y), -1, dtype=np.int64)
            for r, d in drawn.items():
                added = np.isin(rounds, d[:k]) & np.isin(group, srcs)
                fit = tr_m | added
                rows = np.flatnonzero((rounds == r) & np.isin(group, ALL_EVAL))
                pred[rows] = ec.lr(c_best, w_best).fit(X[fit], y[fit]).predict(X[rows])
            ev = eval_predictions_vs_orig(pred, orig_confs, y, rounds, group, scorer, targets=ALL_EVAL)
            m11 = float(np.mean([ev[c]["macro_f1"] for c in ALL_CONDS]))
            out["multi"][name][f"k{k}"] = {"mean_11": m11, "per_cond": {g: {"macro_f1": ev[g]["macro_f1"], "diff": ev[g]["diff"], "ci95": ev[g]["ci95"]} for g in ALL_EVAL}}
            print(
                f"  {f'{name} (k={k})':21s} | BASE={ev['BASE-test']['macro_f1']*100:5.1f}% | RTT100={ev['RTT100']['macro_f1']*100:5.1f}% | "
                f"RTT200={ev['RTT200']['macro_f1']*100:5.1f}% | BW1={ev['BW1']['macro_f1']*100:5.1f}% | LOSS5={ev['LOSS5']['macro_f1']*100:5.1f}% | Mean11={m11*100:5.1f}%"
            )
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("phase_dir", type=Path, default=Path("data/controlled/main"), nargs="?")
    p.add_argument("--model-dir", default="checkpoints/pretrained")
    p.add_argument("--out", type=Path, default=Path("results/p2_subservice14_supplement.json"))
    args = p.parse_args(argv)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    t0 = time.perf_counter()
    data_n = load_14class_side(args.phase_dir, "n", args.model_dir)
    data_c = load_14class_side(args.phase_dir, "c", args.model_dir)
    drawn = ac.adaptation_rounds()

    report = {
        "classes_14": data_n["classes"],
        "geometry_n": compute_geometry_14(data_n),
        "geometry_c": compute_geometry_14(data_c),
        "cross_vantage_14": compute_cross_vantage_14(data_n, data_c, drawn),
        "multi_all11_n": compute_multi_all11_14(data_n, drawn),
        "multi_all11_c": compute_multi_all11_14(data_c, drawn),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "provenance": collect_provenance({
            "flows_n": args.phase_dir / "flows_n.npz",
            "flows_c": args.phase_dir / "flows_c.npz",
            "model_dir": args.model_dir,
        }),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nSaved -> {args.out} ({report['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
