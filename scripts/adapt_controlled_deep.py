#!/usr/bin/env python3
"""Few-shot adaptation hierarchy: linear head, 2-layer MLP, last-block LoRA, and partial fine-tuning.

Disentangles whether ``LOSS5``'s weak few-shot recovery stems from:
  (1) Linear decision boundary limitation on frozen embeddings (MLP > LR),
  (2) Frozen representation information loss / packet-shift sensitivity (LoRA/FT > MLP), or
  (3) Few-shot sample complexity of stochastic packet drops (tested alongside Oracle ceiling
      in ``analyze_loss_geometry.py`` and a zero-shot synthetic 5% drop augmentation control).

Evaluates a clean 2x3 (+LoRA) matrix under the EXACT 40-round leave-one-round-out protocol
and ``adaptation_rounds()`` (seed 0) of ``scripts/adapt_controlled.py`` for k_shot in {1, 3, 5}:
  - Backbone 1 (``30pktTCNET_256``):
      ``tcnet_lr``          Frozen 256-D + StandardScaler + LR
      ``tcnet_mlp``         Frozen 256-D + StandardScaler + 2-layer MLP adapter
      ``tcnet_partial_ft``  Last Conv Bottleneck (``cnn_ppi[3]``) + ``mlp_shared`` + ``fc`` + head (LP-FT)
  - Backbone 2 (``p2s_transformer L``, k=30):
      ``p2s_lr``            Frozen 128-D + StandardScaler + LR
      ``p2s_mlp``           Frozen 128-D + StandardScaler + 2-layer MLP adapter
      ``p2s_lora``          Last Transformer block (``encoder.layers[-1]``) LoRA (r=8) + ``attn_pool`` + head
      ``p2s_lastblock_ft``  Last Transformer block + ``encoder.norm`` + ``attn_pool`` + head (LP-FT)

Mathematically exact feature caching is used for all strictly frozen prefix layers
(``encoder.layers[:-1]`` for ``p2s_transformer``, ``cnn_ppi[:3]`` for ``30pktTCNET_256``),
giving identical gradients/outputs to full-backbone forward passes at ~10x higher speed.

Usage:
    uv run python scripts/adapt_controlled_deep.py data/controlled/main --side n --device cuda
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapt_controlled as ac  # noqa: E402
import evaluate_controlled as ec  # noqa: E402
from analyze_controlled_features import Scorer  # noqa: E402

from quic_p2s.data import perturb  # noqa: E402
from quic_p2s.data.preprocess import PPI_MAX_LEN, preprocess_ppi  # noqa: E402
from quic_p2s.engine import load_checkpoint  # noqa: E402
from quic_p2s.provenance import collect as collect_provenance  # noqa: E402

TARGET_CONDITIONS = ("RTT200", "LOSS5", "BW1")
KS = (1, 3, 5)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Models: 2-layer MLP Adapter, LoRA Linear, Cached Last-Block Wrappers
# ---------------------------------------------------------------------------

class MLPAdapter(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LoRALinear(nn.Module):
    """Drop-in LoRA wrapper around a frozen ``nn.Linear`` layer."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scaling = alpha / float(r)
        self.drop = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scaling)


class LoRAMultiheadAttention(nn.Module):
    """Wraps a frozen ``nn.MultiheadAttention`` with LoRA adapters on Q, K, V and out_proj."""

    def __init__(self, base_attn: nn.MultiheadAttention, r: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.embed_dim = base_attn.embed_dim
        self.num_heads = base_attn.num_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.dropout_p = base_attn.dropout

        # Copy frozen QKV projections from combined in_proj_weight / in_proj_bias
        w_q, w_k, w_v = base_attn.in_proj_weight.detach().chunk(3, dim=0)
        b_q, b_k, b_v = base_attn.in_proj_bias.detach().chunk(3, dim=0)
        self.q_proj = LoRALinear(self._make_linear(w_q, b_q), r=r, alpha=alpha)
        self.k_proj = LoRALinear(self._make_linear(w_k, b_k), r=r, alpha=alpha)
        self.v_proj = LoRALinear(self._make_linear(w_v, b_v), r=r, alpha=alpha)
        out_lin = self._make_linear(base_attn.out_proj.weight.detach(), base_attn.out_proj.bias.detach())
        self.out_proj = LoRALinear(out_lin, r=r, alpha=alpha)

    @staticmethod
    def _make_linear(weight: torch.Tensor, bias: torch.Tensor) -> nn.Linear:
        lin = nn.Linear(weight.shape[1], weight.shape[0], bias=True)
        with torch.no_grad():
            lin.weight.copy_(weight)
            lin.bias.copy_(bias)
        return lin

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, D = x.shape
        q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        attn_mask = None
        if key_padding_mask is not None:
            # Broadcast [B, 1, 1, L] boolean mask (True = keep for SDPA, False = mask out)
            attn_mask = (~key_padding_mask)[:, None, None, :]
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout_p if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(out)


class P2SLastBlockAdapter(nn.Module):
    """Exact tail of ``Packet2SourceTransformer`` starting at ``encoder.layers[-1]``."""

    def __init__(self, base_model: nn.Module, num_classes: int, use_lora: bool = False, lora_r: int = 8) -> None:
        super().__init__()
        self.use_lora = use_lora
        last_layer = copy.deepcopy(base_model.encoder.layers[-1])
        self.enc_norm = copy.deepcopy(base_model.encoder.norm)
        self.attn_pool = copy.deepcopy(base_model.attn_pool)
        self.head_norm = copy.deepcopy(base_model.classifier[0])
        self.head_drop = nn.Dropout(0.1)
        self.head = nn.Linear(base_model.d_model, num_classes)

        if use_lora:
            # Decompose Pre-Norm TransformerEncoderLayer with LoRA on self-attn + FFN
            self.norm1 = last_layer.norm1
            self.norm2 = last_layer.norm2
            self.dropout1 = last_layer.dropout1
            self.dropout2 = last_layer.dropout2
            self.dropout_ffn = last_layer.dropout
            self.activation = last_layer.activation
            self.self_attn = LoRAMultiheadAttention(last_layer.self_attn, r=lora_r, alpha=lora_r * 2.0)
            self.linear1 = LoRALinear(last_layer.linear1, r=lora_r, alpha=lora_r * 2.0)
            self.linear2 = LoRALinear(last_layer.linear2, r=lora_r, alpha=lora_r * 2.0)
            # Freeze layer norms in LoRA mode; keep LoRA weights, attn_pool, and head trainable
            for m in (self.norm1, self.norm2, self.enc_norm, self.head_norm):
                for p in m.parameters():
                    p.requires_grad = False
        else:
            self.last_layer = last_layer

    def forward_features(self, h_pre: torch.Tensor, safe_pad_mask: torch.Tensor) -> torch.Tensor:
        if self.use_lora:
            x = h_pre
            sa = self.self_attn(self.norm1(x), key_padding_mask=safe_pad_mask)
            x = x + self.dropout1(sa)
            ff = self.linear2(self.dropout_ffn(self.activation(self.linear1(self.norm2(x)))))
            h = self.enc_norm(x + self.dropout2(ff))
        else:
            h = self.enc_norm(self.last_layer(h_pre, src_key_padding_mask=safe_pad_mask))
        attn_scores = self.attn_pool(h).squeeze(-1)
        attn_scores = attn_scores.float().masked_fill(safe_pad_mask, float("-inf"))
        attn_weights = torch.softmax(attn_scores, dim=1).to(h.dtype)
        pooled = (h * attn_weights.unsqueeze(-1)).sum(dim=1)
        return self.head_norm(pooled)

    def forward(self, h_pre: torch.Tensor, safe_pad_mask: torch.Tensor) -> torch.Tensor:
        return self.head(self.head_drop(self.forward_features(h_pre, safe_pad_mask)))

    def param_groups(self, backbone_lr: float, head_lr: float) -> list[dict]:
        head_ids = {id(p) for p in self.head.parameters()}
        bb_params = [p for p in self.parameters() if p.requires_grad and id(p) not in head_ids]
        hd_params = [p for p in self.head.parameters() if p.requires_grad]
        return [{"params": bb_params, "lr": backbone_lr}, {"params": hd_params, "lr": head_lr}]


class TCNETLastBlockAdapter(nn.Module):
    """Exact tail of ``30pktTCNET_256`` starting at ``backbone_model.cnn_ppi[3]``."""

    def __init__(self, base_tcnet: nn.Module, num_classes: int) -> None:
        super().__init__()
        self.last_conv = copy.deepcopy(base_tcnet.backbone_model.cnn_ppi[3])
        self.global_pool = copy.deepcopy(base_tcnet.backbone_model.cnn_ppi_global_pool)
        self.mlp_shared = copy.deepcopy(base_tcnet.backbone_model.mlp_shared)
        self.fc = copy.deepcopy(base_tcnet.fc)
        self.bn = copy.deepcopy(base_tcnet.bn)
        self.head_drop = nn.Dropout(0.1)
        self.head = nn.Linear(256, num_classes)

    def freeze_bn_stats(self) -> None:
        """Keep BatchNorm layers in eval mode so small few-shot batches do not corrupt running stats."""
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                m.eval()

    def forward_features(self, h_pre: torch.Tensor) -> torch.Tensor:
        x = self.last_conv(h_pre)
        x = self.global_pool(x)
        x = self.mlp_shared(x)
        x = self.bn(self.fc(x))
        return x

    def forward(self, h_pre: torch.Tensor) -> torch.Tensor:
        return self.head(self.head_drop(self.forward_features(h_pre)))

    def param_groups(self, backbone_lr: float, head_lr: float) -> list[dict]:
        head_ids = {id(p) for p in self.head.parameters()}
        bb_params = [p for p in self.parameters() if p.requires_grad and id(p) not in head_ids]
        hd_params = [p for p in self.head.parameters() if p.requires_grad]
        return [{"params": bb_params, "lr": backbone_lr}, {"params": hd_params, "lr": head_lr}]


# ---------------------------------------------------------------------------
# Feature Prefix Extraction (Mathematically Exact Caching)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def cache_p2s_prefix(ppi: np.ndarray, ckpt: str, device: torch.device) -> tuple[nn.Module, torch.Tensor, torch.Tensor, np.ndarray]:
    """Run strictly frozen prefix (stem + encoder.layers[:-1]) once; also return frozen 128-D embeddings."""
    model, _ = load_checkpoint(ckpt, map_location="cpu")
    model.to(device).eval()

    h_pre_list, mask_list, emb_list = [], [], []
    for i in range(0, len(ppi), 1024):
        batch = torch.from_numpy(ppi[i : i + 1024]).float().to(device)
        features, pad_mask = preprocess_ppi(batch, max_packets=model.max_packets, ppi_prescaled=model.ppi_prescaled)
        seq_len = features.shape[-1]
        x = model.packet_embed(features.transpose(1, 2))
        if model.ppi_embedding == "discrete":
            x = x + model.discrete_embed(batch[:, :, :seq_len])
        x = x + model.pos_embed(torch.arange(seq_len, device=device)).unsqueeze(0)
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        x = model.stem_norm(x + model.conv_stem(x.transpose(1, 2)).transpose(1, 2))
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        all_masked = pad_mask.all(dim=1)
        safe_pad_mask = pad_mask.clone() if all_masked.any() else pad_mask
        if all_masked.any():
            safe_pad_mask[all_masked, 0] = False

        # Run all layers except the last
        h = x
        for layer in model.encoder.layers[:-1]:
            h = layer(h, src_key_padding_mask=safe_pad_mask)
        h_pre_list.append(h.cpu())
        mask_list.append(safe_pad_mask.cpu())

        # Also finish final layer to get exact frozen 128-D embedding
        h_last = model.encoder.norm(model.encoder.layers[-1](h, src_key_padding_mask=safe_pad_mask))
        scores = model.attn_pool(h_last).squeeze(-1).float().masked_fill(safe_pad_mask, float("-inf"))
        pooled = (h_last * torch.softmax(scores, dim=1).to(h_last.dtype).unsqueeze(-1)).sum(dim=1)
        emb = model.classifier[0](pooled)
        emb_list.append(emb.cpu())

    return model.cpu(), torch.cat(h_pre_list, dim=0), torch.cat(mask_list, dim=0), torch.cat(emb_list, dim=0).numpy()


@torch.inference_mode()
def cache_tcnet_prefix(ppi: np.ndarray, model_dir: str, device: torch.device) -> tuple[nn.Module, torch.Tensor, np.ndarray]:
    """Run strictly frozen prefix of 30pktTCNET_256 (embeddings + cnn_ppi[:3]) once; return cached features & 256-D embeddings."""
    from cesnet_models.models import Model_30pktTCNET_256_Weights, model_30pktTCNET_256

    weights = Model_30pktTCNET_256_Weights.CESNET_QUIC22_Week46_Domains
    tcnet = model_30pktTCNET_256(weights=weights, model_dir=model_dir).to(device).eval()
    transformed = np.asarray(weights.transforms["ppi_transform"](ppi.astype(np.float32).copy()), dtype=np.float32)

    h_pre_list: list[torch.Tensor] = []
    emb_list: list[torch.Tensor] = []

    def hook_fn(_mod, _inp, out):
        h_pre_list.append(out.detach().cpu())

    hook = tcnet.backbone_model.cnn_ppi[2].register_forward_hook(hook_fn)
    for i in range(0, len(transformed), 1024):
        x = torch.from_numpy(transformed[i : i + 1024]).float().to(device)
        emb_list.append(tcnet(x).detach().cpu())
    hook.remove()
    return tcnet.cpu(), torch.cat(h_pre_list, dim=0), torch.cat(emb_list, dim=0).numpy()


# ---------------------------------------------------------------------------
# Fast PyTorch Few-Shot Trainers
# ---------------------------------------------------------------------------

def train_predict_mlp(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_eval: np.ndarray,
    num_classes: int,
    hidden_dim: int,
    device: torch.device,
    seed: int = 0,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
) -> np.ndarray:
    set_seed(seed)
    scaler = StandardScaler().fit(X_fit)
    xtr = torch.from_numpy(scaler.transform(X_fit)).float().to(device)
    ytr = torch.from_numpy(y_fit).long().to(device)
    xev = torch.from_numpy(scaler.transform(X_eval)).float().to(device)

    model = MLPAdapter(X_fit.shape[1], hidden_dim, num_classes, dropout=0.2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n = len(xtr)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.inference_mode():
        return model(xev).argmax(dim=1).cpu().numpy()


def train_predict_p2s_tail(
    base_model: nn.Module,
    h_pre_all: torch.Tensor,
    mask_all: torch.Tensor,
    fit_idx: np.ndarray,
    y_all: np.ndarray,
    eval_idx: np.ndarray,
    num_classes: int,
    device: torch.device,
    use_lora: bool,
    seed: int = 0,
    warmup_epochs: int = 10,
    ft_epochs: int = 25,
    batch_size: int = 64,
) -> np.ndarray:
    set_seed(seed)
    tail = P2SLastBlockAdapter(base_model, num_classes, use_lora=use_lora, lora_r=8).to(device)

    h_fit = h_pre_all[fit_idx].to(device)
    m_fit = mask_all[fit_idx].to(device)
    y_fit = torch.from_numpy(y_all[fit_idx]).long().to(device)
    n = len(h_fit)

    # Stage 1 (LP warmup): freeze tail backbone, warm up linear head so initial gradients are aligned
    with torch.inference_mode():
        tail.eval()
        feats_init = tail.forward_features(h_fit, m_fit)
    opt_lp = torch.optim.AdamW(tail.head.parameters(), lr=5e-3, weight_decay=1e-2)
    tail.head.train()
    for _ in range(warmup_epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt_lp.zero_grad(set_to_none=True)
            loss = F.cross_entropy(tail.head(feats_init[idx]), y_fit[idx])
            loss.backward()
            opt_lp.step()

    # Stage 2: Joint LoRA or last-block fine-tuning
    bb_lr = 2e-3 if use_lora else 3e-4
    opt = torch.optim.AdamW(tail.param_groups(backbone_lr=bb_lr, head_lr=2e-3), weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft_epochs)
    tail.train()
    for _ in range(ft_epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(tail(h_fit[idx], m_fit[idx]), y_fit[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tail.parameters(), 1.0)
            opt.step()
        sched.step()

    tail.eval()
    preds = []
    with torch.inference_mode():
        for i in range(0, len(eval_idx), 512):
            sl = eval_idx[i : i + 512]
            logits = tail(h_pre_all[sl].to(device), mask_all[sl].to(device))
            preds.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds)


def train_predict_tcnet_tail(
    base_tcnet: nn.Module,
    h_pre_all: torch.Tensor,
    fit_idx: np.ndarray,
    y_all: np.ndarray,
    eval_idx: np.ndarray,
    num_classes: int,
    device: torch.device,
    seed: int = 0,
    warmup_epochs: int = 10,
    ft_epochs: int = 25,
    batch_size: int = 64,
) -> np.ndarray:
    set_seed(seed)
    tail = TCNETLastBlockAdapter(base_tcnet, num_classes).to(device)

    h_fit = h_pre_all[fit_idx].to(device)
    y_fit = torch.from_numpy(y_all[fit_idx]).long().to(device)
    n = len(h_fit)

    # Stage 1 (LP warmup)
    with torch.inference_mode():
        tail.eval()
        feats_init = tail.forward_features(h_fit)
    opt_lp = torch.optim.AdamW(tail.head.parameters(), lr=5e-3, weight_decay=1e-2)
    tail.head.train()
    for _ in range(warmup_epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt_lp.zero_grad(set_to_none=True)
            loss = F.cross_entropy(tail.head(feats_init[idx]), y_fit[idx])
            loss.backward()
            opt_lp.step()

    # Stage 2: Partial fine-tuning of last conv block + mlp_shared + fc + bn (keep BN running stats frozen)
    opt = torch.optim.AdamW(tail.param_groups(backbone_lr=3e-4, head_lr=2e-3), weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft_epochs)
    tail.train()
    tail.freeze_bn_stats()
    for _ in range(ft_epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(tail(h_fit[idx]), y_fit[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tail.parameters(), 1.0)
            opt.step()
        sched.step()

    tail.eval()
    preds = []
    with torch.inference_mode():
        for i in range(0, len(eval_idx), 512):
            sl = eval_idx[i : i + 512]
            logits = tail(h_pre_all[sl].to(device))
            preds.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds)


# ---------------------------------------------------------------------------
# Zero-Shot Synthetic 5% Loss Augmentation Control
# ---------------------------------------------------------------------------

def run_synthetic_loss_aug_control(
    ppi: np.ndarray,
    y: np.ndarray,
    rounds: np.ndarray,
    group: np.ndarray,
    n_cls: int,
    model_dir: str,
    p2s_ckpt: str,
    tcnet_chosen: dict,
    p2s_chosen: dict,
    device: torch.device,
) -> dict:
    """Zero-shot control: augment BASE-train with 3x synthetic 5% packet drop, test on real LOSS5 & BASE-test."""
    train_m = group == "BASE-train"
    eval_m = np.isin(group, ("BASE-test", "LOSS5", "RTT200"))
    ppi_tr, y_tr = ppi[train_m], y[train_m]
    rng = np.random.default_rng(42)
    aug_ppis = [ppi_tr]
    aug_ys = [y_tr]
    for _ in range(3):
        dropped, _ = perturb.drop_packets(ppi_tr, 0.05, rng)
        aug_ppis.append(dropped)
        aug_ys.append(y_tr)
    ppi_aug = np.concatenate(aug_ppis, axis=0)
    y_aug = np.concatenate(aug_ys, axis=0)

    ppi_ev = ppi[eval_m]
    y_ev = y[eval_m]
    g_ev = group[eval_m]

    # Extract embeddings on augmented train + eval
    ppi_comb = np.concatenate([ppi_aug, ppi_ev], axis=0)
    n_aug = len(ppi_aug)

    tcnet_base, tcnet_h, tcnet_emb = cache_tcnet_prefix(ppi_comb, model_dir, device)
    p2s_base, p2s_h, p2s_m, p2s_emb = cache_p2s_prefix(ppi_comb, p2s_ckpt, device)

    idx_fit = np.arange(n_aug)
    idx_ev = np.arange(n_aug, len(ppi_comb))
    y_comb = np.concatenate([y_aug, y_ev])

    preds = {
        "tcnet_lr": ec.lr(tcnet_chosen["C"], tcnet_chosen["class_weight"]).fit(tcnet_emb[:n_aug], y_aug).predict(tcnet_emb[n_aug:]),
        "tcnet_mlp": train_predict_mlp(tcnet_emb[:n_aug], y_aug, tcnet_emb[n_aug:], n_cls, 128, device, seed=0),
        "tcnet_partial_ft": train_predict_tcnet_tail(tcnet_base, tcnet_h, idx_fit, y_comb, idx_ev, n_cls, device, seed=0),
        "p2s_lr": ec.lr(p2s_chosen["C"], p2s_chosen["class_weight"]).fit(p2s_emb[:n_aug], y_aug).predict(p2s_emb[n_aug:]),
        "p2s_mlp": train_predict_mlp(p2s_emb[:n_aug], y_aug, p2s_emb[n_aug:], n_cls, 64, device, seed=0),
        "p2s_lastblock_ft": train_predict_p2s_tail(p2s_base, p2s_h, p2s_m, idx_fit, y_comb, idx_ev, n_cls, device, use_lora=False, seed=0),
    }

    out: dict[str, dict] = {}
    for mname, pr in preds.items():
        out[mname] = {
            g: ec.macro_f1(y_ev[g_ev == g], pr[g_ev == g], n_cls)
            for g in ("BASE-test", "LOSS5", "RTT200")
        }
    return out


# ---------------------------------------------------------------------------
# Main 40-Round LORO Runner
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("phase_dir", type=Path, default=Path("data/controlled/main"), nargs="?")
    p.add_argument("--side", choices=("n", "c"), default="n")
    p.add_argument("--model-dir", default="checkpoints/pretrained")
    p.add_argument("--p2s-checkpoint", default="checkpoints/cesnet_l_p2s_transformer_k30_nofs_demb_e15.pt")
    p.add_argument("--device", default="auto")
    p.add_argument("--conditions", nargs="+", default=list(TARGET_CONDITIONS))
    p.add_argument("--smoke", action="store_true", help="Run only 3 rounds for quick verification")
    args = p.parse_args(argv)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    t_start = time.perf_counter()

    phase = args.phase_dir
    z = np.load(phase / f"flows_{args.side}.npz", allow_pickle=False)
    ref = json.loads((phase / f"main_result_{args.side}.json").read_text(encoding="utf-8"))
    apps = [str(a) for a in z["apps"]]
    n_cls = len(apps)
    keep = (z["packets"] >= PPI_MAX_LEN) & ~np.isin(z["dir"], ref["logged_out_sessions"])

    ppi = z["ppi"][keep]
    y = z["app"][keep]
    rounds = z["round"][keep]
    group = np.where(z["condition"] == "BASE", np.char.add("BASE-", z["role"]), z["condition"])[keep]
    train_m = group == "BASE-train"
    train_idx = np.flatnonzero(train_m)

    tcnet_chosen = ref["classifiers"]["main: frozen embedding + LR"]["chosen"]
    p2s_chosen = ref["classifiers"].get("auxiliary: L checkpoint + LR", {}).get("chosen") or {"C": 1.0, "class_weight": None}

    print(f"=== Deep Adaptation Hierarchy: {phase} (side={args.side}, device={device}, flows={len(ppi)}) ===")
    t0 = time.perf_counter()
    tcnet_base, tcnet_h, tcnet_emb = cache_tcnet_prefix(ppi, args.model_dir, device)
    p2s_base, p2s_h, p2s_m, p2s_emb = cache_p2s_prefix(ppi, args.p2s_checkpoint, device)
    print(f"Prefix feature caching done in {time.perf_counter() - t0:.1f}s "
          f"(tcnet_h={tuple(tcnet_h.shape)}, p2s_h={tuple(p2s_h.shape)})")

    drawn_all = ac.adaptation_rounds()
    eval_rounds = sorted(drawn_all.keys())[:3] if args.smoke else sorted(drawn_all.keys())
    scorer = Scorer(n_cls)
    conds = tuple(args.conditions)
    all_eval_groups = ("BASE-test",) + conds

    def fit_and_predict(method: str, fit_idx: np.ndarray, eval_idx: np.ndarray, seed: int) -> np.ndarray:
        if method == "tcnet_lr":
            return ec.lr(tcnet_chosen["C"], tcnet_chosen["class_weight"]).fit(tcnet_emb[fit_idx], y[fit_idx]).predict(tcnet_emb[eval_idx])
        if method == "tcnet_mlp":
            return train_predict_mlp(tcnet_emb[fit_idx], y[fit_idx], tcnet_emb[eval_idx], n_cls, 128, device, seed=seed)
        if method == "tcnet_partial_ft":
            return train_predict_tcnet_tail(tcnet_base, tcnet_h, fit_idx, y, eval_idx, n_cls, device, seed=seed)
        if method == "p2s_lr":
            return ec.lr(p2s_chosen["C"], p2s_chosen["class_weight"]).fit(p2s_emb[fit_idx], y[fit_idx]).predict(p2s_emb[eval_idx])
        if method == "p2s_mlp":
            return train_predict_mlp(p2s_emb[fit_idx], y[fit_idx], p2s_emb[eval_idx], n_cls, 64, device, seed=seed)
        if method == "p2s_lora":
            return train_predict_p2s_tail(p2s_base, p2s_h, p2s_m, fit_idx, y, eval_idx, n_cls, device, use_lora=True, seed=seed)
        if method == "p2s_lastblock_ft":
            return train_predict_p2s_tail(p2s_base, p2s_h, p2s_m, fit_idx, y, eval_idx, n_cls, device, use_lora=False, seed=seed)
        raise ValueError(method)

    methods = (
        "tcnet_lr",
        "tcnet_mlp",
        "tcnet_partial_ft",
        "p2s_lr",
        "p2s_mlp",
        "p2s_lora",
        "p2s_lastblock_ft",
    )

    report: dict = {
        "side": args.side,
        "apps": apps,
        "conditions": list(conds),
        "ks": list(KS),
        "smoke": args.smoke,
        "methods": {},
    }

    for method in methods:
        tm0 = time.perf_counter()
        # Original (k=0, trained on BASE-train only)
        eval_mask_all = np.isin(group, all_eval_groups)
        eval_all_idx = np.flatnonzero(eval_mask_all)
        orig_pred = np.full(len(y), -1, dtype=np.int64)
        orig_pred[eval_all_idx] = fit_and_predict(method, train_idx, eval_all_idx, seed=0)

        # Adapted predictions per (cond, k) and control (k=5)
        target_pred = {(c, k): np.full(len(y), -1, dtype=np.int64) for c in conds for k in KS}
        ctrl5_pred = np.full(len(y), -1, dtype=np.int64)

        for r in eval_rounds:
            d = drawn_all[r]
            # Control k=5 (adds 5 BASE-test rounds)
            added_ctrl = np.flatnonzero(np.isin(rounds, d[:5]) & (group == "BASE-test"))
            fit_ctrl = np.concatenate([train_idx, added_ctrl])
            rows_ctrl = np.flatnonzero((rounds == r) & np.isin(group, all_eval_groups))
            if len(rows_ctrl):
                ctrl5_pred[rows_ctrl] = fit_and_predict(method, fit_ctrl, rows_ctrl, seed=r)

            # Target arms for each condition and k in {1, 3, 5}
            for c in conds:
                rows_c = np.flatnonzero((rounds == r) & np.isin(group, (c, "BASE-test")))
                if not len(rows_c):
                    continue
                for k in KS:
                    added_t = np.flatnonzero(np.isin(rounds, d[:k]) & (group == c))
                    fit_t = np.concatenate([train_idx, added_t])
                    target_pred[(c, k)][rows_c] = fit_and_predict(method, fit_t, rows_c, seed=r * 10 + k)

        # Score across evaluated rounds
        def confs(pred_arr: np.ndarray, g: str) -> np.ndarray:
            m = (group == g) & np.isin(rounds, eval_rounds)
            return scorer.confusions(y[m], pred_arr[m], rounds[m])

        base0 = confs(orig_pred, "BASE-test")
        out_m: dict = {
            "elapsed_s": round(time.perf_counter() - tm0, 2),
            "base_test_orig_f1": ec.f1_from_confusion(base0.sum(0)),
            "base_test_ctrl5": scorer.row(confs(ctrl5_pred, "BASE-test"), base0),
            "conditions": {},
        }
        print(f"\n[{method}] ({out_m['elapsed_s']:.1f}s) | BASE-test orig={out_m['base_test_orig_f1']*100:.1f}%")
        print(f"  {'Cond':7s} | {'Orig':>6s} | {'k=1':>6s} {'k=3':>6s} {'k=5':>6s} | {'Ctrl5':>6s} | {'k5-Orig [95% CI]':>22s} | {'BASE@k5':>7s}")
        for c in conds:
            orig_c = confs(orig_pred, c)
            ctrl5_c = confs(ctrl5_pred, c)
            c_entry: dict = {
                "original": scorer.row(orig_c, orig_c),
                "control_k5": scorer.row(ctrl5_c, orig_c),
                "k": {},
            }
            for k in KS:
                tk_c = confs(target_pred[(c, k)], c)
                tk_b = confs(target_pred[(c, k)], "BASE-test")
                c_entry["k"][str(k)] = {
                    "target": scorer.row(tk_c, orig_c),
                    "target_minus_ctrl5": scorer.row(tk_c, ctrl5_c),
                    "baseline_after_target": scorer.row(tk_b, base0),
                }
            out_m["conditions"][c] = c_entry
            k5 = c_entry["k"]["5"]["target"]
            b5 = c_entry["k"]["5"]["baseline_after_target"]
            print(
                f"  {c:7s} | {c_entry['original']['macro_f1']*100:5.1f}% | "
                f"{c_entry['k']['1']['target']['macro_f1']*100:5.1f}% "
                f"{c_entry['k']['3']['target']['macro_f1']*100:5.1f}% "
                f"{k5['macro_f1']*100:5.1f}% | {c_entry['control_k5']['macro_f1']*100:5.1f}% | "
                f"{k5['diff']*100:+6.1f} [{k5['ci95'][0]*100:+5.1f}, {k5['ci95'][1]*100:+5.1f}] | "
                f"{b5['macro_f1']*100:6.1f}%"
            )
        report["methods"][method] = out_m

    # Zero-shot synthetic 5% loss augmentation control
    print("\nRunning zero-shot synthetic 5% loss augmentation control (k_shot=0)...")
    report["synthetic_loss5_aug_k0"] = run_synthetic_loss_aug_control(
        ppi, y, rounds, group, n_cls, args.model_dir, args.p2s_checkpoint, tcnet_chosen, p2s_chosen, device
    )
    for mname, scores in report["synthetic_loss5_aug_k0"].items():
        print(
            f"  [loss_aug k=0] {mname:18s} | BASE={scores['BASE-test']*100:5.1f}% "
            f"LOSS5={scores['LOSS5']*100:5.1f}% RTT200={scores['RTT200']*100:5.1f}%"
        )

    report["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    report["provenance"] = collect_provenance(
        {
            "flows": phase / f"flows_{args.side}.npz",
            "main_result": phase / f"main_result_{args.side}.json",
            "p2s_checkpoint": args.p2s_checkpoint,
            "model_dir": args.model_dir,
        }
    )
    suffix = "_smoke" if args.smoke else ""
    out_path = phase / f"p0_adapt_deep_{args.side}{suffix}.json"
    out_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nSaved -> {out_path} ({report['total_elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
