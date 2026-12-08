#!/usr/bin/env python3
"""Representation geometry, linear CKA, oracle ceiling, and packet-shift dispersion diagnostics.

Quantifies WHY frozen ``30pktTCNET_256`` (+ ``p2s_transformer L``) embeddings recover
immediately under ``RTT200`` (k_shot=1: 58.2% -> 99.1% at C) yet barely recover under
``LOSS5`` (95.0% -> 95.9% at C, 95.8% -> 96.4% at N).

Diagnostics computed for BASE-test and all 11 controlled conditions at taps N and C:
  1. Class geometry (standardized BASE-train space & raw space):
     - Class-balanced intra-class trace variance & mean centroid radius
     - Inter-class mean/min centroid margin, closest app pair, Fisher ratio tr(S_B)/tr(S_W)
     - Silhouette score (overall + per-app)
     - Nearest-centroid Macro-F1 using BASE-train centroids vs condition's own centroids
  2. Affine/parallel shift vs nonlinear collapse:
     - Pairwise cosine similarity among per-class centroid shift vectors (Delta mu_a)
     - Global-translation-only recovery Macro-F1 (subtracting 1 mean vector, unmodified BASE LR)
     - Orthogonal Procrustes centroid constellation residual
  3. Paired representation similarity:
     - Session-paired (round, app) Linear CKA and RBF CKA vs BASE-test
     - Mean cosine similarity to BASE-test class centroids
  4. Oracle ceilings (40-round LORO on frozen embeddings):
     - Target-only LORO LR & MLP (2-layer)
     - BASE-train + 39-round Target LORO LR & MLP (2-layer)
  5. Input-level packet-shift diagnostics (raw 30-packet PPI):
     - Direction-sequence Levenshtein dispersion (within-condition & vs BASE-test medoid)
     - Position-aligned exact byte-size agreement vs order-agnostic size multiset cosine
     - Index standard deviation of first 3 large (>=1000 B) packets per app

Usage:
    uv run python scripts/analyze_loss_geometry.py data/controlled/main --side n --device cpu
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
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.distance import cdist, pdist
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_controlled as ec  # noqa: E402

from quic_p2s.data.preprocess import PPI_DIR_POS, PPI_MAX_LEN, PPI_SIZE_POS  # noqa: E402
from quic_p2s.engine import load_checkpoint  # noqa: E402
from quic_p2s.provenance import collect as collect_provenance  # noqa: E402

ALL_GROUPS = ("BASE-test",) + ec.CONDITIONS
FOCUS_GROUPS = ("BASE-test", "RTT100", "RTT200", "BW1", "LOSS1", "LOSS5", "JIT20")


def extract_p2s_l(ppi: np.ndarray, ckpt: str, device: str = "cpu") -> np.ndarray:
    model, _ = load_checkpoint(ckpt, map_location="cpu")
    dev = torch.device(device)
    model.to(dev).eval()
    grabbed: list[torch.Tensor] = []
    hook = model.classifier[-1].register_forward_hook(
        lambda _m, inp, _out: grabbed.append(inp[0].detach().cpu())
    )
    with torch.inference_mode():
        for i in range(0, len(ppi), 1024):
            model(torch.from_numpy(ppi[i : i + 1024]).float().to(dev))
    hook.remove()
    return torch.cat(grabbed, dim=0).numpy()


def hsic_unbiased_or_linear(K: np.ndarray, L: np.ndarray) -> float:
    """Centered Kernel Alignment (CKA) between two (n, n) Gram matrices."""
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    Kc = H @ K @ H
    Lc = H @ L @ H
    num = float(np.sum(Kc * Lc))
    den = float(np.sqrt(np.sum(Kc * Kc) * np.sum(Lc * Lc)))
    return num / max(den, 1e-12)


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    # Use feature-space formulation when n > d or standard Gram when n <= d
    K = Xc @ Xc.T
    L = Yc @ Yc.T
    return hsic_unbiased_or_linear(K, L)


def rbf_cka(X: np.ndarray, Y: np.ndarray, sigma_scale: float = 1.0) -> float:
    dX = cdist(X, X, metric="sqeuclidean")
    dY = cdist(Y, Y, metric="sqeuclidean")
    medX = float(np.median(dX[dX > 0])) if np.any(dX > 0) else 1.0
    medY = float(np.median(dY[dY > 0])) if np.any(dY > 0) else 1.0
    K = np.exp(-dX / (2.0 * sigma_scale * sigma_scale * medX))
    L = np.exp(-dY / (2.0 * sigma_scale * sigma_scale * medY))
    return hsic_unbiased_or_linear(K, L)


def levenshtein_1d(a: np.ndarray, b: np.ndarray) -> int:
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def session_mean_embeddings(
    X: np.ndarray, y: np.ndarray, rounds: np.ndarray
) -> dict[tuple[int, int], np.ndarray]:
    """Mean embedding per (round, app) for 1-to-1 session-paired CKA across conditions."""
    buckets: dict[tuple[int, int], list[int]] = {}
    for idx, (r, a) in enumerate(zip(rounds, y)):
        buckets.setdefault((int(r), int(a)), []).append(idx)
    return {k: X[v].mean(axis=0) for k, v in buckets.items()}


def analyze_embedding_space(
    X_raw: np.ndarray,
    y: np.ndarray,
    rounds: np.ndarray,
    group: np.ndarray,
    apps: list[str],
    chosen: dict,
    run_oracle: bool = True,
) -> dict:
    """Compute geometry, shift alignment, CKA, and Oracle ceilings for one embedding space."""
    n_cls = len(apps)
    train_m = group == "BASE-train"
    base_test_m = group == "BASE-test"

    # Fit BASE-train StandardScaler and BASE-train LR (identical to main analysis)
    scaler = StandardScaler().fit(X_raw[train_m])
    X_std = scaler.transform(X_raw)
    base_lr = ec.lr(chosen["C"], chosen["class_weight"]).fit(X_raw[train_m], y[train_m])

    # Reference centroids in standardized space & raw L2-normalized space
    mu_train_std = np.stack([X_std[train_m & (y == i)].mean(axis=0) for i in range(n_cls)])
    mu_btest_std = np.stack([X_std[base_test_m & (y == i)].mean(axis=0) for i in range(n_cls)])
    mu_btest_raw = np.stack([X_raw[base_test_m & (y == i)].mean(axis=0) for i in range(n_cls)])
    mu_btest_raw_norm = mu_btest_raw / np.maximum(np.linalg.norm(mu_btest_raw, axis=1, keepdims=True), 1e-12)

    # Session-paired reference embeddings for BASE-test
    sess_btest_std = session_mean_embeddings(X_std[base_test_m], y[base_test_m], rounds[base_test_m])
    sess_btest_raw = session_mean_embeddings(X_raw[base_test_m], y[base_test_m], rounds[base_test_m])

    cond_out: dict[str, dict] = {}
    for g in ALL_GROUPS:
        m = group == g
        Xg_std, Xg_raw, yg, rg = X_std[m], X_raw[m], y[m], rounds[m]

        # 1. Per-class centroids, intra-class variance/radius, inter-class margin
        mus = np.stack([Xg_std[yg == i].mean(axis=0) for i in range(n_cls)])
        intra_vars, intra_rads = [], []
        for i in range(n_cls):
            diff_i = Xg_std[yg == i] - mus[i]
            sq = np.sum(diff_i * diff_i, axis=1)
            intra_vars.append(float(np.mean(sq)))
            intra_rads.append(float(np.mean(np.sqrt(sq))))

        # Pairwise centroid distances
        pmat = cdist(mus, mus, metric="euclidean")
        tri_i, tri_j = np.triu_indices(n_cls, k=1)
        pair_dists = pmat[tri_i, tri_j]
        min_idx = int(np.argmin(pair_dists))
        closest_pair = f"{apps[tri_i[min_idx]]}--{apps[tri_j[min_idx]]}"

        # Balanced Fisher ratio: tr(S_B) / tr(S_W)
        grand_mu = mus.mean(axis=0)
        tr_sb = float(np.mean(np.sum((mus - grand_mu) ** 2, axis=1)))
        tr_sw = float(np.mean(intra_vars))
        fisher_ratio = tr_sb / max(tr_sw, 1e-12)

        # Specific Drive-Docs and Docs-YouTube margins
        idx_yt, idx_dr, idx_do = apps.index("youtube"), apps.index("google-drive"), apps.index("google-docs")
        pair_margins = {
            "drive_docs": float(pmat[idx_dr, idx_do]),
            "docs_youtube": float(pmat[idx_do, idx_yt]),
            "drive_youtube": float(pmat[idx_dr, idx_yt]),
        }

        # Silhouette (overall and per-app)
        sil_all = float(silhouette_score(Xg_std, yg))
        sil_samples = silhouette_samples(Xg_std, yg)
        sil_per_app = {apps[i]: float(sil_samples[yg == i].mean()) for i in range(n_cls)}
        sil_balanced = float(np.mean(list(sil_per_app.values())))

        # Nearest-centroid Macro-F1: BASE-train centroids vs condition's own centroids
        nc_base_pred = np.argmin(cdist(Xg_std, mu_train_std), axis=1)
        nc_own_pred = np.argmin(cdist(Xg_std, mus), axis=1)
        nc_base_f1 = ec.macro_f1(yg, nc_base_pred, n_cls)
        nc_own_f1 = ec.macro_f1(yg, nc_own_pred, n_cls)

        # 2. Shift geometry vs BASE-test
        deltas = mus - mu_btest_std  # [5, D]
        delta_norms = np.linalg.norm(deltas, axis=1)
        delta_unit = deltas / np.maximum(delta_norms[:, None], 1e-12)
        cos_mat = delta_unit @ delta_unit.T
        shift_cos_mean = float(np.mean(cos_mat[tri_i, tri_j]))
        shift_cos_min = float(np.min(cos_mat[tri_i, tri_j]))

        # Global single-vector translation recovery (subtract mean shift across 5 classes, score with UNMODIFIED BASE LR!)
        mean_shift_raw = np.mean(
            np.stack([Xg_raw[yg == i].mean(axis=0) for i in range(n_cls)]) - mu_btest_raw,
            axis=0,
        )
        orig_f1 = ec.macro_f1(yg, base_lr.predict(Xg_raw), n_cls)
        trans_f1 = ec.macro_f1(yg, base_lr.predict(Xg_raw - mean_shift_raw[None, :]), n_cls)

        # Orthogonal Procrustes alignment on centered 5-class centroids
        A_c = mus - mus.mean(axis=0, keepdims=True)
        B_c = mu_btest_std - mu_btest_std.mean(axis=0, keepdims=True)
        R, _ = orthogonal_procrustes(A_c, B_c)
        proc_rel_resid = float(np.linalg.norm(A_c @ R - B_c) / max(np.linalg.norm(B_c), 1e-12))

        # 3. Cosine similarity to BASE-test class centroids (raw L2-normalized embeddings)
        Xg_raw_norm = Xg_raw / np.maximum(np.linalg.norm(Xg_raw, axis=1, keepdims=True), 1e-12)
        cos_own = np.sum(Xg_raw_norm * mu_btest_raw_norm[yg], axis=1)
        cos_per_app = {apps[i]: float(cos_own[yg == i].mean()) for i in range(n_cls)}
        cos_mean = float(np.mean(list(cos_per_app.values())))

        # 4. Session-paired Linear & RBF CKA vs BASE-test
        sess_g_std = session_mean_embeddings(Xg_std, yg, rg)
        sess_g_raw = session_mean_embeddings(Xg_raw, yg, rg)
        common_keys = sorted(set(sess_btest_std.keys()) & set(sess_g_std.keys()))
        P_base_std = np.stack([sess_btest_std[k] for k in common_keys])
        P_g_std = np.stack([sess_g_std[k] for k in common_keys])
        P_base_raw = np.stack([sess_btest_raw[k] for k in common_keys])
        P_g_raw = np.stack([sess_g_raw[k] for k in common_keys])
        cka_lin_std = linear_cka(P_base_std, P_g_std)
        cka_rbf_std = rbf_cka(P_base_std, P_g_std)
        cka_lin_raw = linear_cka(P_base_raw, P_g_raw)
        cka_rbf_raw = rbf_cka(P_base_raw, P_g_raw)

        row = {
            "flows": int(m.sum()),
            "orig_base_lr_f1": orig_f1,
            "global_translation_recovery_f1": trans_f1,
            "global_translation_gain_pp": (trans_f1 - orig_f1) * 100.0,
            "nc_base_centroid_f1": nc_base_f1,
            "nc_own_centroid_f1": nc_own_f1,
            "intra_var_trace": tr_sw,
            "intra_var_per_app": {apps[i]: intra_vars[i] for i in range(n_cls)},
            "intra_radius_mean": float(np.mean(intra_rads)),
            "inter_margin_mean": float(np.mean(pair_dists)),
            "inter_margin_min": float(np.min(pair_dists)),
            "closest_pair": closest_pair,
            "pair_margins": pair_margins,
            "fisher_ratio": fisher_ratio,
            "min_margin_over_radius": float(np.min(pair_dists) / max(np.mean(intra_rads), 1e-12)),
            "silhouette_overall": sil_all,
            "silhouette_balanced": sil_balanced,
            "silhouette_per_app": sil_per_app,
            "shift_magnitude_mean": float(np.mean(delta_norms)),
            "shift_magnitude_per_app": {apps[i]: float(delta_norms[i]) for i in range(n_cls)},
            "shift_direction_cosine_mean": shift_cos_mean,
            "shift_direction_cosine_min": shift_cos_min,
            "procrustes_rel_residual": proc_rel_resid,
            "centroid_cosine_mean": cos_mean,
            "centroid_cosine_per_app": cos_per_app,
            "paired_sessions_for_cka": len(common_keys),
            "cka_linear_std": cka_lin_std,
            "cka_rbf_std": cka_rbf_std,
            "cka_linear_raw": cka_lin_raw,
            "cka_rbf_raw": cka_rbf_raw,
        }

        # 5. Oracle ceilings on focus conditions (40-round LORO)
        if run_oracle and g in FOCUS_GROUPS:
            # Target-only LORO LR & MLP
            c_t, w_t = ec.choose_lr(Xg_raw, yg, rg, n_cls)
            pred_t_lr = ec.loro_predict(lambda: ec.lr(c_t, w_t), Xg_raw, yg, rg)
            pred_t_mlp = ec.loro_predict(
                lambda: make_pipeline(
                    StandardScaler(),
                    MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-2, max_iter=500, early_stopping=False, random_state=0),
                ),
                Xg_raw,
                yg,
                rg,
            )
            # BASE-train + 39-round Target LORO LR & MLP
            pred_bt_lr = np.empty_like(yg)
            pred_bt_mlp = np.empty_like(yg)
            X_tr_base, y_tr_base = X_raw[train_m], y[train_m]
            for r in np.unique(rg):
                te = rg == r
                X_fit = np.vstack([X_tr_base, Xg_raw[~te]])
                y_fit = np.concatenate([y_tr_base, yg[~te]])
                pred_bt_lr[te] = ec.lr(chosen["C"], chosen["class_weight"]).fit(X_fit, y_fit).predict(Xg_raw[te])
                pred_bt_mlp[te] = make_pipeline(
                    StandardScaler(),
                    MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-2, max_iter=500, early_stopping=False, random_state=0),
                ).fit(X_fit, y_fit).predict(Xg_raw[te])
            row["oracle_39round"] = {
                "target_only_lr_f1": ec.macro_f1(yg, pred_t_lr, n_cls),
                "target_only_mlp_f1": ec.macro_f1(yg, pred_t_mlp, n_cls),
                "base_plus_target_lr_f1": ec.macro_f1(yg, pred_bt_lr, n_cls),
                "base_plus_target_mlp_f1": ec.macro_f1(yg, pred_bt_mlp, n_cls),
                "target_only_lr_chosen": {"C": c_t, "class_weight": w_t},
            }
        cond_out[g] = row
    return cond_out


def analyze_packet_shift(
    ppi: np.ndarray, y: np.ndarray, group: np.ndarray, apps: list[str]
) -> dict:
    """Quantify sequence-index shift vs order-agnostic packet-size preservation across conditions."""
    n_cls = len(apps)
    btest_m = group == "BASE-test"

    # Compute BASE-test medoid direction sequence, mean position-exact sizes, and mean size histogram per app
    bins = np.linspace(0, 1500, 31)  # 50-byte bins
    base_dir_medoid: dict[int, np.ndarray] = {}
    base_size_hist: dict[int, np.ndarray] = {}
    base_size_seq_med: dict[int, np.ndarray] = {}

    for i in range(n_cls):
        sub = ppi[btest_m & (y == i)]
        dirs = sub[:, PPI_DIR_POS, :]  # [n, 30]
        # Find medoid under L1/Levenshtein
        n_s = len(dirs)
        dmat = np.zeros((n_s, n_s), dtype=np.float32)
        for a in range(n_s):
            for b in range(a + 1, n_s):
                d = levenshtein_1d(dirs[a], dirs[b])
                dmat[a, b] = dmat[b, a] = d
        base_dir_medoid[i] = dirs[int(np.argmin(dmat.mean(axis=1)))]
        sizes = sub[:, PPI_SIZE_POS, :]
        hists = np.stack([np.histogram(row, bins=bins)[0].astype(np.float64) for row in sizes])
        mean_h = hists.mean(axis=0)
        base_size_hist[i] = mean_h / max(np.linalg.norm(mean_h), 1e-12)
        base_size_seq_med[i] = np.median(sizes, axis=0)

    out: dict[str, dict] = {}
    for g in FOCUS_GROUPS:
        m = group == g
        per_app: dict[str, dict] = {}
        for i, app in enumerate(apps):
            sub = ppi[m & (y == i)]
            dirs = sub[:, PPI_DIR_POS, :]
            sizes = sub[:, PPI_SIZE_POS, :]

            # 1. Direction Levenshtein distance to BASE-test medoid (mean + std)
            lev_to_base = np.array([levenshtein_1d(d, base_dir_medoid[i]) for d in dirs], dtype=np.float64)
            # Within-condition pairwise direction Levenshtein (dispersion/heterogeneity!)
            sample_n = min(len(dirs), 60)
            rng = np.random.default_rng(0)
            s_idx = rng.choice(len(dirs), size=sample_n, replace=False) if len(dirs) > sample_n else np.arange(len(dirs))
            within_lev = []
            for a in range(len(s_idx)):
                for b in range(a + 1, len(s_idx)):
                    within_lev.append(levenshtein_1d(dirs[s_idx[a]], dirs[s_idx[b]]))
            within_lev_mean = float(np.mean(within_lev)) if within_lev else 0.0

            # 2. Exact positional size match vs order-agnostic size histogram cosine
            pos_size_l1 = float(np.mean(np.abs(sizes - base_size_seq_med[i][None, :])))
            pos_exact_within_20b = float(np.mean(np.abs(sizes - base_size_seq_med[i][None, :]) <= 20.0))
            hists = np.stack([np.histogram(row, bins=bins)[0].astype(np.float64) for row in sizes])
            hists_norm = hists / np.maximum(np.linalg.norm(hists, axis=1, keepdims=True), 1e-12)
            bag_size_cos = float(np.mean(hists_norm @ base_size_hist[i]))

            # 3. Position std of 1st, 2nd, 3rd large (>=1000 B) packets (index smearing!)
            large_pos_stds = []
            for k_ord in range(3):
                positions = []
                for row in sizes:
                    idx_l = np.flatnonzero(row >= 1000.0)
                    if len(idx_l) > k_ord:
                        positions.append(int(idx_l[k_ord]))
                if len(positions) >= 5:
                    large_pos_stds.append(float(np.std(positions)))
            large_idx_std = float(np.mean(large_pos_stds)) if large_pos_stds else 0.0

            per_app[app] = {
                "dir_lev_to_base_mean": float(lev_to_base.mean()),
                "dir_lev_to_base_std": float(lev_to_base.std()),
                "dir_lev_within_cond_mean": within_lev_mean,
                "pos_size_l1_to_base": pos_size_l1,
                "pos_size_match_20b": pos_exact_within_20b,
                "bag_of_sizes_cosine": bag_size_cos,
                "large_pkt_index_std": large_idx_std,
            }
        # Macro averages across 5 apps
        macro = {
            k: float(np.mean([per_app[a][k] for a in apps]))
            for k in next(iter(per_app.values())).keys()
        }
        out[g] = {"macro": macro, "per_app": per_app}
    return out


def print_summary(side: str, label: str, geom: dict) -> None:
    print(f"\n=== {label} (side={side}) ===")
    print(
        f"  {'Cond':9s} | {'OrigLR':>6s} {'GlobTr':>6s} {'NC_Bas':>6s} {'NC_Own':>6s} | "
        f"{'Fisher':>6s} {'IntraR':>6s} {'MinMrg':>6s} {'SilBal':>6s} | "
        f"{'ShCos':>6s} {'ProcR':>6s} {'CKA_L':>6s} {'CKA_R':>6s} | {'OrLR':>6s} {'OrMLP':>6s}"
    )
    for g in FOCUS_GROUPS:
        r = geom[g]
        o = r.get("oracle_39round", {})
        print(
            f"  {g:9s} | {r['orig_base_lr_f1']*100:5.1f}% {r['global_translation_recovery_f1']*100:5.1f}% "
            f"{r['nc_base_centroid_f1']*100:5.1f}% {r['nc_own_centroid_f1']*100:5.1f}% | "
            f"{r['fisher_ratio']:6.2f} {r['intra_radius_mean']:6.2f} {r['inter_margin_min']:6.2f} {r['silhouette_balanced']:6.3f} | "
            f"{r['shift_direction_cosine_mean']:+6.3f} {r['procrustes_rel_residual']:6.3f} "
            f"{r['cka_linear_std']:6.3f} {r['cka_rbf_std']:6.3f} | "
            f"{o.get('base_plus_target_lr_f1', 0)*100:5.1f}% {o.get('base_plus_target_mlp_f1', 0)*100:5.1f}%"
        )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("phase_dir", type=Path, default=Path("data/controlled/main"), nargs="?")
    p.add_argument("--side", choices=("n", "c"), default="n")
    p.add_argument("--model-dir", default="checkpoints/pretrained")
    p.add_argument("--p2s-checkpoint", default="checkpoints/cesnet_l_p2s_transformer_k30_nofs_demb_e15.pt")
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    t0 = time.perf_counter()
    phase = args.phase_dir
    z = np.load(phase / f"flows_{args.side}.npz", allow_pickle=False)
    ref = json.loads((phase / f"main_result_{args.side}.json").read_text(encoding="utf-8"))
    apps = [str(a) for a in z["apps"]]
    keep = (z["packets"] >= PPI_MAX_LEN) & ~np.isin(z["dir"], ref["logged_out_sessions"])

    ppi = z["ppi"][keep]
    y = z["app"][keep]
    rounds = z["round"][keep]
    group = np.where(z["condition"] == "BASE", np.char.add("BASE-", z["role"]), z["condition"])[keep]

    tcnet_chosen = ref["classifiers"]["main: frozen embedding + LR"]["chosen"]
    p2s_chosen = ref["classifiers"].get("auxiliary: L checkpoint + LR", {}).get("chosen") or {"C": 1.0, "class_weight": None}

    print(f"Extracting embeddings for {len(ppi)} >=30-pkt flows (side={args.side})...")
    tcnet_emb = ec.embed(ppi, args.model_dir)
    p2s_emb = extract_p2s_l(ppi, args.p2s_checkpoint, device=args.device)

    tcnet_geom = analyze_embedding_space(tcnet_emb, y, rounds, group, apps, tcnet_chosen, run_oracle=True)
    p2s_geom = analyze_embedding_space(p2s_emb, y, rounds, group, apps, p2s_chosen, run_oracle=True)
    pkt_shift = analyze_packet_shift(ppi, y, group, apps)

    print_summary(args.side, "30pktTCNET_256 (256-D)", tcnet_geom)
    print_summary(args.side, "p2s_transformer L (128-D)", p2s_geom)

    print(f"\n=== Packet-Shift Diagnostics (side={args.side}, Macro across 5 apps) ===")
    print(f"  {'Cond':9s} | {'LevToBase':>9s} {'WithinLev':>9s} {'PosL1':>7s} {'Pos20B':>7s} {'BagCos':>7s} {'LgIdxStd':>8s}")
    for g in FOCUS_GROUPS:
        m = pkt_shift[g]["macro"]
        print(
            f"  {g:9s} | {m['dir_lev_to_base_mean']:9.2f} {m['dir_lev_within_cond_mean']:9.2f} "
            f"{m['pos_size_l1_to_base']:7.1f} {m['pos_size_match_20b']*100:6.1f}% "
            f"{m['bag_of_sizes_cosine']:7.4f} {m['large_pkt_index_std']:8.2f}"
        )

    report = {
        "side": args.side,
        "apps": apps,
        "flows_ge30": int(len(ppi)),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "tcnet_256": tcnet_geom,
        "p2s_L_128": p2s_geom,
        "packet_shift": pkt_shift,
        "provenance": collect_provenance(
            {
                "flows": phase / f"flows_{args.side}.npz",
                "main_result": phase / f"main_result_{args.side}.json",
                "p2s_checkpoint": args.p2s_checkpoint,
                "model_dir": args.model_dir,
            }
        ),
    }
    out_path = phase / f"p0_geometry_{args.side}.json"
    out_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nSaved -> {out_path} ({report['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
