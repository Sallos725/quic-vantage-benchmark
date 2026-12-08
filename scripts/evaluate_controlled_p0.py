#!/usr/bin/env python3
"""Variable-length (all-flow / session-level) and 14/18-class sub-service benchmark evaluation.

Addresses two Part II limitations using the existing 2,600-session controlled captures
(``data/controlled/main/flows_{n,c}.npz``) without re-parsing PCAPs:
  1. Survivorship bias from excluding <30-packet flows (19-32% per condition):
     Evaluates padding-masking ``p2s_transformer`` checkpoints (L k=30, XS k in {5, 10, 30})
     and raw-PPI controls across ALL flows, >=30 flows, <30 flows, and session-level
     probability aggregation (all-flow vs >=30-only sessions).
  2. 100.0% baseline ceiling on 5-app classification:
     Defines an 18-class fine-grained sub-service/host task (merging CDN edge nodes under
     ``*.googlevideo.com`` and ``*.c.youtube.com``) yielding an ~88% non-saturated baseline,
     plus a >=30-eligible host subset enabling direct comparison with ``30pktTCNET_256``.

All evaluations are post-hoc/exploratory revision diagnostics using the exact 40-round
paired bootstrap protocol (2,000 resamples, seed 0) of ``scripts/evaluate_controlled.py``.

Usage:
    uv run python scripts/evaluate_controlled_p0.py data/controlled/main --side n --device cpu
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_controlled as ec  # noqa: E402

from quic_p2s.data.preprocess import PPI_DIR_POS, PPI_IPT_POS, PPI_MAX_LEN, PPI_SIZE_POS  # noqa: E402
from quic_p2s.engine import load_checkpoint  # noqa: E402
from quic_p2s.provenance import collect as collect_provenance  # noqa: E402

P2S_MODELS = {
    "p2s_L_k30": "checkpoints/cesnet_l_p2s_transformer_k30_nofs_demb_e15.pt",
    "p2s_XS_k30": "checkpoints/cesnet_p2s_transformer_k30_nofs_demb.pt",
    "p2s_XS_k10": "checkpoints/cesnet_p2s_transformer_k10_nofs_demb.pt",
    "p2s_XS_k5": "checkpoints/cesnet_p2s_transformer_k5_nofs_demb.pt",
}

ALL_GROUPS = ("BASE-test",) + ec.CONDITIONS


def canonical_host(host: str) -> str:
    """Merge dynamic CDN edge hostnames while preserving functional sub-service roles."""
    h = str(host).lower().rstrip(".")
    if h.endswith(".googlevideo.com"):
        return "*.googlevideo.com"
    if h.endswith(".c.youtube.com"):
        return "*.c.youtube.com"
    return h


def extract_p2s_features(ppi: np.ndarray, checkpoint: str, device: str = "cpu") -> np.ndarray:
    """Extract penultimate representation before final linear layer (supports arbitrary padding)."""
    model, _ = load_checkpoint(checkpoint, map_location="cpu")
    dev = torch.device(device)
    model.to(dev).eval()
    grabbed: list[torch.Tensor] = []
    hook = model.classifier[-1].register_forward_hook(
        lambda _m, inp, _out: grabbed.append(inp[0].detach().cpu())
    )
    with torch.inference_mode():
        for i in range(0, len(ppi), 1024):
            batch = torch.from_numpy(ppi[i : i + 1024]).float().to(dev)
            model(batch)
    hook.remove()
    return torch.cat(grabbed, dim=0).numpy()


def raw_features_k(ppi: np.ndarray, k: int) -> np.ndarray:
    sub = ppi[:, :, :k]
    return np.concatenate(
        [np.log1p(np.maximum(sub[:, PPI_IPT_POS], 0)), sub[:, PPI_DIR_POS], sub[:, PPI_SIZE_POS]],
        axis=1,
    )


def paired_bootstrap_f1(
    per_round: dict[str, np.ndarray],
    draws: np.ndarray,
    class_subset: list[int] | None = None,
) -> dict[str, dict]:
    """Compute point Macro-F1, accuracy, per-class recall/F1, and paired bootstrap delta vs BASE-test."""

    def cm_f1(cm: np.ndarray) -> float:
        if class_subset is not None:
            cm_s = cm[np.ix_(class_subset, class_subset)]
            # For subset (e.g. 3 apps with <30 flows), compute recall/precision over full cols for true subset
            tp = np.diag(cm)[class_subset].astype(np.float64)
            denom = cm.sum(0)[class_subset] + cm.sum(1)[class_subset]
            return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)))
        return ec.f1_from_confusion(cm)

    base_cm = per_round["BASE-test"].sum(0)
    base_f1 = cm_f1(base_cm)
    base_boot = np.array([cm_f1(per_round["BASE-test"][d].sum(0)) for d in draws])

    out: dict[str, dict] = {}
    for g in ALL_GROUPS:
        cm = per_round[g].sum(0)
        f1 = cm_f1(cm)
        acc = float(np.trace(cm) / max(cm.sum(), 1))
        tp = np.diag(cm).astype(np.float64)
        p_denom = cm.sum(0)
        r_denom = cm.sum(1)
        per_cls_f1 = np.where((p_denom + r_denom) > 0, 2 * tp / np.maximum(p_denom + r_denom, 1), 0.0)
        per_cls_rec = np.where(r_denom > 0, tp / np.maximum(r_denom, 1), 0.0)
        row: dict = {
            "count": int(cm.sum()),
            "macro_f1": f1,
            "accuracy": acc,
            "per_class_f1": [float(v) for v in per_cls_f1],
            "per_class_recall": [float(v) for v in per_cls_rec],
        }
        if g != "BASE-test":
            diff = f1 - base_f1
            boot = np.array([cm_f1(per_round[g][d].sum(0)) for d in draws]) - base_boot
            lo, hi = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
            row["diff"] = float(diff)
            row["ci95"] = [lo, hi]
        out[g] = row
    return out


def aggregate_sessions(
    dirs: np.ndarray,
    y: np.ndarray,
    rounds: np.ndarray,
    group: np.ndarray,
    probs: np.ndarray,
    mask: np.ndarray,
    n_classes: int,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Aggregate flow-level probabilities to session-level soft-vote predictions."""
    # Map each session dir -> indices
    idx = np.flatnonzero(mask)
    sess_map: dict[str, list[int]] = {}
    for i in idx:
        sess_map.setdefault(str(dirs[i]), []).append(int(i))

    s_y, s_pred, s_round, s_group = [], [], [], []
    for d, rows in sess_map.items():
        r0 = rows[0]
        s_y.append(int(y[r0]))
        s_round.append(int(rounds[r0]))
        s_group.append(str(group[r0]))
        mean_prob = probs[rows].mean(axis=0)
        s_pred.append(int(np.argmax(mean_prob)))

    s_y_a = np.asarray(s_y, dtype=np.int64)
    s_pred_a = np.asarray(s_pred, dtype=np.int64)
    s_round_a = np.asarray(s_round, dtype=np.int64)
    s_group_a = np.asarray(s_group)

    per_round = {}
    counts = {}
    for g in ALL_GROUPS:
        m = s_group_a == g
        per_round[g] = ec.round_confusions(s_y_a[m], s_pred_a[m], s_round_a[m], n_classes)
        counts[g] = int(m.sum())
    return per_round, counts


def evaluate_5class_varlen(
    z,
    used: np.ndarray,
    group: np.ndarray,
    feats: dict[str, np.ndarray],
    tcnet_emb: np.ndarray,
    draws: np.ndarray,
    schedule_counts: dict[str, int],
) -> dict:
    """Task A: 5-class variable-length & survivorship-bias evaluation."""
    apps = [str(a) for a in z["apps"]]
    n = len(apps)
    y = z["app"]
    rounds = z["round"]
    dirs = z["dir"]
    pkts = z["packets"]
    ge30 = used & (pkts >= PPI_MAX_LEN)
    lt30 = used & (pkts < PPI_MAX_LEN)
    train_all = used & (group == "BASE-train")
    train_ge30 = ge30 & (group == "BASE-train")

    # Apps that actually have <30 flows (YouTube, Spotify, Discord)
    lt30_apps = [i for i in range(n) if int((lt30 & (y == i)).sum()) > 0]

    # Session coverage stats: how many sessions have >=1 flow vs >=1 (>=30-pkt) flow
    coverage: dict[str, dict] = {}
    for g in ("BASE-train",) + ALL_GROUPS:
        m_all = used & (group == g)
        m_ge = ge30 & (group == g)
        s_all = len(set(dirs[m_all].tolist()))
        s_ge = len(set(dirs[m_ge].tolist()))
        per_app_sess = {}
        for i, a in enumerate(apps):
            sa = len(set(dirs[m_all & (y == i)].tolist()))
            sg = len(set(dirs[m_ge & (y == i)].tolist()))
            per_app_sess[a] = {"sessions_all": sa, "sessions_ge30": sg, "sessions_dropped_by_ge30": sa - sg}
        coverage[g] = {
            "scheduled_sessions": schedule_counts.get(g, 0),
            "sessions_with_any_flow": s_all,
            "sessions_with_ge30_flow": s_ge,
            "sessions_dropped_by_ge30": s_all - s_ge,
            "flows_all": int(m_all.sum()),
            "flows_ge30": int(m_ge.sum()),
            "flows_lt30": int((lt30 & (group == g)).sum()),
            "per_app": per_app_sess,
        }

    models_out: dict[str, dict] = {}

    # 1. Variable-length models trained on ALL BASE-train flows
    for name, X in feats.items():
        t0 = time.perf_counter()
        if name.endswith("_hgb"):
            clf = HistGradientBoostingClassifier(random_state=0).fit(X[train_all], y[train_all])
            chosen = None
        else:
            c, w = ec.choose_lr(X[train_all], y[train_all], rounds[train_all], n)
            clf = ec.lr(c, w).fit(X[train_all], y[train_all])
            chosen = {"C": c, "class_weight": w}

        probs = clf.predict_proba(X)
        pred = np.argmax(probs, axis=1)

        pr_all = {g: ec.round_confusions(y[used & (group == g)], pred[used & (group == g)], rounds[used & (group == g)], n) for g in ALL_GROUPS}
        pr_ge30 = {g: ec.round_confusions(y[ge30 & (group == g)], pred[ge30 & (group == g)], rounds[ge30 & (group == g)], n) for g in ALL_GROUPS}
        pr_lt30 = {g: ec.round_confusions(y[lt30 & (group == g)], pred[lt30 & (group == g)], rounds[lt30 & (group == g)], n) for g in ALL_GROUPS}
        pr_sess_all, sess_cnt_all = aggregate_sessions(dirs, y, rounds, group, probs, used, n)
        pr_sess_ge30, sess_cnt_ge30 = aggregate_sessions(dirs, y, rounds, group, probs, ge30, n)

        models_out[name] = {
            "trained_on": "BASE-train (all flows)",
            "chosen": chosen,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "all_flows": paired_bootstrap_f1(pr_all, draws),
            "ge30_flows": paired_bootstrap_f1(pr_ge30, draws),
            "lt30_flows_3app": paired_bootstrap_f1(pr_lt30, draws, class_subset=lt30_apps),
            "session_all_flows": paired_bootstrap_f1(pr_sess_all, draws),
            "session_ge30_flows": paired_bootstrap_f1(pr_sess_ge30, draws),
            "session_counts_all": sess_cnt_all,
            "session_counts_ge30": sess_cnt_ge30,
        }
        a = models_out[name]["all_flows"]
        sa = models_out[name]["session_all_flows"]
        print(
            f"[5-class] {name:16s} | ALL BASE={a['BASE-test']['macro_f1']*100:5.1f}% "
            f"RTT200={a['RTT200']['diff']*100:+5.1f}pp BW1={a['BW1']['diff']*100:+5.1f}pp LOSS5={a['LOSS5']['diff']*100:+5.1f}pp | "
            f"SESS BASE={sa['BASE-test']['macro_f1']*100:5.1f}% RTT200={sa['RTT200']['diff']*100:+5.1f}pp "
            f"BW1={sa['BW1']['diff']*100:+5.1f}pp LOSS5={sa['LOSS5']['diff']*100:+5.1f}pp"
        )

    # 2. Also train p2s_L_k30 on >=30 only vs all flows, plus 30pktTCNET_256 on >=30 only (for direct apples-to-apples)
    for name, X in [("tcnet_30pkt_ge30", tcnet_emb), ("p2s_L_k30_ge30only", feats["p2s_L_k30"])]:
        t0 = time.perf_counter()
        c, w = ec.choose_lr(X[train_ge30], y[train_ge30], rounds[train_ge30], n)
        clf = ec.lr(c, w).fit(X[train_ge30], y[train_ge30])
        probs = np.zeros((len(y), n), dtype=np.float64)
        probs[ge30] = clf.predict_proba(X[ge30])
        pred = np.argmax(probs, axis=1)
        pr_ge30 = {g: ec.round_confusions(y[ge30 & (group == g)], pred[ge30 & (group == g)], rounds[ge30 & (group == g)], n) for g in ALL_GROUPS}
        pr_sess_ge30, sess_cnt_ge30 = aggregate_sessions(dirs, y, rounds, group, probs, ge30, n)
        models_out[name] = {
            "trained_on": "BASE-train (>=30 flows only)",
            "chosen": {"C": c, "class_weight": w},
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "ge30_flows": paired_bootstrap_f1(pr_ge30, draws),
            "session_ge30_flows": paired_bootstrap_f1(pr_sess_ge30, draws),
            "session_counts_ge30": sess_cnt_ge30,
        }

    return {
        "apps": apps,
        "lt30_apps": [apps[i] for i in lt30_apps],
        "coverage": coverage,
        "models": models_out,
    }


def evaluate_subservice(
    z,
    used: np.ndarray,
    group: np.ndarray,
    feats: dict[str, np.ndarray],
    tcnet_emb: np.ndarray,
    draws: np.ndarray,
) -> dict:
    """Task B: Fine-grained 18-class sub-service (all flows) & 14-class (>=30 flows) evaluation."""
    rounds = z["round"]
    pkts = z["packets"]
    hosts = np.array([canonical_host(h) for h in z["host"]])
    classes_18 = sorted(np.unique(hosts[used]).tolist())
    n18 = len(classes_18)
    y18 = np.array([classes_18.index(h) for h in hosts], dtype=np.int64)

    train_all = used & (group == "BASE-train")
    per_class_counts_18 = {
        c: {
            "total": int((used & (y18 == i)).sum()),
            "base_train": int((train_all & (y18 == i)).sum()),
            "base_test": int((used & (group == "BASE-test") & (y18 == i)).sum()),
            "ge30_base_train": int((train_all & (pkts >= PPI_MAX_LEN) & (y18 == i)).sum()),
            "lt30_share": float((used & (pkts < PPI_MAX_LEN) & (y18 == i)).sum() / max((used & (y18 == i)).sum(), 1)),
        }
        for i, c in enumerate(classes_18)
    }

    models_18: dict[str, dict] = {}
    for name, X in feats.items():
        t0 = time.perf_counter()
        if name.endswith("_hgb"):
            clf = HistGradientBoostingClassifier(random_state=0).fit(X[train_all], y18[train_all])
            chosen = None
        else:
            c, w = ec.choose_lr(X[train_all], y18[train_all], rounds[train_all], n18)
            clf = ec.lr(c, w).fit(X[train_all], y18[train_all])
            chosen = {"C": c, "class_weight": w}
        pred = clf.predict(X)
        pr_all = {g: ec.round_confusions(y18[used & (group == g)], pred[used & (group == g)], rounds[used & (group == g)], n18) for g in ALL_GROUPS}
        models_18[name] = {
            "chosen": chosen,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "groups": paired_bootstrap_f1(pr_all, draws),
        }
        g = models_18[name]["groups"]
        print(
            f"[18-class] {name:16s} | BASE={g['BASE-test']['macro_f1']*100:5.1f}% "
            f"RTT200={g['RTT200']['macro_f1']*100:5.1f}% ({g['RTT200']['diff']*100:+5.1f}pp) "
            f"BW1={g['BW1']['macro_f1']*100:5.1f}% ({g['BW1']['diff']*100:+5.1f}pp) "
            f"LOSS5={g['LOSS5']['macro_f1']*100:5.1f}% ({g['LOSS5']['diff']*100:+5.1f}pp)"
        )

    # Also >=30-eligible subset (hosts with >=15 >=30-pkt flows in BASE-train) for direct 30pktTCNET_256 comparison
    classes_ge30 = [c for c in classes_18 if per_class_counts_18[c]["ge30_base_train"] >= 15]
    n_ge = len(classes_ge30)
    in_ge_cls = np.isin(hosts, classes_ge30)
    ge_mask = used & (pkts >= PPI_MAX_LEN) & in_ge_cls
    y_ge = np.array([classes_ge30.index(h) if h in classes_ge30 else -1 for h in hosts], dtype=np.int64)
    train_ge = ge_mask & (group == "BASE-train")

    models_ge: dict[str, dict] = {}
    for name, X in [
        ("tcnet_30pkt", tcnet_emb),
        ("p2s_L_k30", feats["p2s_L_k30"]),
        ("p2s_XS_k30", feats["p2s_XS_k30"]),
        ("raw_k30_lr", feats["raw_k30_lr"]),
        ("raw_k30_hgb", feats["raw_k30_hgb"]),
    ]:
        t0 = time.perf_counter()
        if name.endswith("_hgb"):
            clf = HistGradientBoostingClassifier(random_state=0).fit(X[train_ge], y_ge[train_ge])
            chosen = None
        else:
            c, w = ec.choose_lr(X[train_ge], y_ge[train_ge], rounds[train_ge], n_ge)
            clf = ec.lr(c, w).fit(X[train_ge], y_ge[train_ge])
            chosen = {"C": c, "class_weight": w}
        pred = np.full(len(y_ge), -1, dtype=np.int64)
        pred[ge_mask] = clf.predict(X[ge_mask])
        pr_ge = {g: ec.round_confusions(y_ge[ge_mask & (group == g)], pred[ge_mask & (group == g)], rounds[ge_mask & (group == g)], n_ge) for g in ALL_GROUPS}
        models_ge[name] = {
            "chosen": chosen,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "groups": paired_bootstrap_f1(pr_ge, draws),
        }
        g = models_ge[name]["groups"]
        print(
            f"[{n_ge}-cls >=30] {name:14s} | BASE={g['BASE-test']['macro_f1']*100:5.1f}% "
            f"RTT200={g['RTT200']['macro_f1']*100:5.1f}% ({g['RTT200']['diff']*100:+5.1f}pp) "
            f"BW1={g['BW1']['macro_f1']*100:5.1f}% ({g['BW1']['diff']*100:+5.1f}pp) "
            f"LOSS5={g['LOSS5']['macro_f1']*100:5.1f}% ({g['LOSS5']['diff']*100:+5.1f}pp)"
        )

    return {
        "task_18class_all_flows": {
            "classes": classes_18,
            "per_class_counts": per_class_counts_18,
            "models": models_18,
        },
        "task_ge30_subservice": {
            "classes": classes_ge30,
            "num_classes": n_ge,
            "models": models_ge,
        },
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("phase_dir", type=Path, default=Path("data/controlled/main"), nargs="?")
    p.add_argument("--side", choices=("n", "c"), default="n")
    p.add_argument("--model-dir", default="checkpoints/pretrained")
    p.add_argument("--device", default="cpu", help="Device for p2s embedding extraction (cpu avoids GPU contention)")
    args = p.parse_args(argv)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    phase = args.phase_dir
    z = np.load(phase / f"flows_{args.side}.npz", allow_pickle=False)
    ref = json.loads((phase / f"main_result_{args.side}.json").read_text(encoding="utf-8"))
    schedule = json.loads((phase / "schedule.json").read_text(encoding="utf-8"))["sessions"]

    schedule_counts: dict[str, int] = {}
    for s in schedule:
        g = f"BASE-{s['role']}" if s["condition"] == "BASE" else s["condition"]
        schedule_counts[g] = schedule_counts.get(g, 0) + 1

    used = ~np.isin(z["dir"], ref["logged_out_sessions"]) if ref["logged_out_sessions"] else np.ones(len(z["app"]), bool)
    group = np.where(z["condition"] == "BASE", np.char.add("BASE-", z["role"]), z["condition"])
    ppi = z["ppi"]

    print(f"=== Variable-Length & Sub-Service Evaluation: {phase} (side={args.side}, total={int(used.sum())} flows, device={args.device}) ===")
    t0 = time.perf_counter()
    feats: dict[str, np.ndarray] = {}
    for name, ckpt in P2S_MODELS.items():
        feats[name] = extract_p2s_features(ppi, ckpt, device=args.device)
    feats["raw_k30_lr"] = raw_features_k(ppi, 30)
    feats["raw_k30_hgb"] = feats["raw_k30_lr"]
    feats["raw_k10_hgb"] = raw_features_k(ppi, 10)
    feats["raw_k5_hgb"] = raw_features_k(ppi, 5)

    # Extract 30pktTCNET_256 embeddings on >=30 flows (CPU)
    ge30 = used & (z["packets"] >= PPI_MAX_LEN)
    tcnet_emb = np.zeros((len(ppi), 256), dtype=np.float32)
    tcnet_emb[ge30] = ec.embed(ppi[ge30], args.model_dir)
    print(f"Feature extraction completed in {time.perf_counter() - t0:.1f}s")

    draws = np.random.default_rng(ec.SEED).integers(1, ec.ROUNDS + 1, size=(ec.BOOTSTRAP, ec.ROUNDS))

    varlen = evaluate_5class_varlen(z, used, group, feats, tcnet_emb, draws, schedule_counts)
    subservice = evaluate_subservice(z, used, group, feats, tcnet_emb, draws)

    report = {
        "side": args.side,
        "protocol": "post-hoc revision diagnostic (40-round paired bootstrap, 2000 draws, seed 0)",
        "varlen_5class": varlen,
        "subservice": subservice,
        "provenance": collect_provenance(
            {
                "flows": phase / f"flows_{args.side}.npz",
                "main_result": phase / f"main_result_{args.side}.json",
                "model_dir": args.model_dir,
            }
        ),
    }
    out_path = phase / f"p0_varlen_subtask_{args.side}.json"
    out_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
