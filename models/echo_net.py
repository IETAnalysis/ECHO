"""Core ECHO architecture, dataset loader, bounded UDA loss, and threshold calibrators."""

import glob
import math
import os
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


class MultiScaleResBlock1D(nn.Module):
    """Multi-scale 1D residual block with parallel kernel sizes {3, 5, 7}."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        c_sub = out_channels // 3
        self.conv3 = nn.Conv1d(in_channels, c_sub, kernel_size=3, padding=1, bias=False)
        self.conv5 = nn.Conv1d(in_channels, c_sub, kernel_size=5, padding=2, bias=False)
        self.conv7 = nn.Conv1d(in_channels, out_channels - 2 * c_sub, kernel_size=7, padding=3, bias=False)
        self.norm = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv_out = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm_out = nn.BatchNorm1d(out_channels)
        self.shortcut = (
            nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.norm(torch.cat([self.conv3(x), self.conv5(x), self.conv7(x)], dim=1)))
        return self.relu(self.norm_out(self.conv_out(out)) + self.shortcut(x))


class PositionalEncoding(nn.Module):
    """Sinusoidal absolute positional encoding for temporal traffic sequences."""

    def __init__(self, d_model: int, max_len: int = 100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class CosFace(nn.Module):
    """Additive cosine margin hyperspherical classification head (Eqs. 9-11)."""

    def __init__(self, in_features: int, out_features: int, s: float = 32.0, m: float = 0.20):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(
        self, x: torch.Tensor, labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cosine = F.linear(F.normalize(x, p=2, dim=1), F.normalize(self.weight, p=2, dim=1))
        if labels is None:
            return cosine * self.s, cosine
        one_hot = torch.zeros_like(cosine).scatter_(1, labels.view(-1, 1).long(), 1.0)
        return (cosine - one_hot * self.m) * self.s, cosine


class TrafficUnifiedEngine(nn.Module):
    """Dual-stream payload-agnostic hyperspherical encoder with CosFace head."""

    def __init__(
        self,
        seq_len: int = 30,
        num_classes: int = 180,
        stat_dim: int = 50,
        feat_dim: int = 384,
        s: float = 32.0,
        m: float = 0.20,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.num_classes = num_classes
        self.stem = nn.Sequential(
            MultiScaleResBlock1D(3, 128),
            MultiScaleResBlock1D(128, feat_dim),
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, feat_dim))
        self.pos_encoder = PositionalEncoding(d_model=feat_dim, max_len=100)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feat_dim,
            nhead=8,
            dim_feedforward=1024,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=3)
        self.stat_encoder = nn.Sequential(
            nn.BatchNorm1d(stat_dim),
            nn.Linear(stat_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, feat_dim),
        )
        self.fusion_fc = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.BatchNorm1d(feat_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.classifier = CosFace(feat_dim, num_classes, s=s, m=m)
        # Learnable log-variances s_k = log(eta_k^2) for cloud UDA (Eq. 17)
        self.log_vars = nn.Parameter(torch.zeros(3))

    def freeze_encoder(self) -> None:
        """Freeze dual-stream encoder parameters; keep only metric head & log_vars trainable."""
        for name, param in self.named_parameters():
            param.requires_grad = ("classifier" in name) or ("log_vars" in name)

    def extract_features(self, seq_x: torch.Tensor, stat_x: torch.Tensor) -> torch.Tensor:
        batch_size = seq_x.size(0)
        iat = torch.log1p(torch.relu(seq_x[:, :, 0:1]))
        size = seq_x[:, :, 1:2] / 1500.0
        direction = (seq_x[:, :, 2:3] + 1.0) / 2.0
        seq_norm = torch.nan_to_num(torch.cat([iat, size, direction], dim=-1), nan=0.0).permute(0, 2, 1)

        seq_emb = self.stem(seq_norm).permute(0, 2, 1)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        seq_feat = self.transformer(self.pos_encoder(torch.cat((cls_tokens, seq_emb), dim=1)))
        cls_feat = seq_feat[:, 0, :]

        stat_clean = torch.nan_to_num(stat_x, nan=0.0)
        stat_norm = torch.sign(stat_clean) * torch.log1p(torch.abs(stat_clean))
        stat_feat = self.stat_encoder(stat_norm)
        return self.fusion_fc(torch.cat([cls_feat, stat_feat], dim=1))

    def forward(
        self,
        seq_x: torch.Tensor,
        stat_x: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        return_cos: bool = False,
    ):
        fused_feat = self.extract_features(seq_x, stat_x)
        logits, cosines = self.classifier(fused_feat, labels)
        if return_cos:
            return logits, fused_feat, cosines
        return logits, fused_feat


def compute_bounded_uda_loss(
    loss_margin: torch.Tensor,
    loss_target: torch.Tensor,
    loss_ood: torch.Tensor,
    log_vars: torch.Tensor,
) -> torch.Tensor:
    """Strictly bounded, unconstrained homoscedastic uncertainty loss (Eq. 17).

    L_UDA = sum_{k=1}^3 [ exp(-s_k) * L_k + log(1 + exp(s_k)) ] > 0.
    """
    losses = torch.stack([loss_margin, loss_target, loss_ood])
    return (torch.exp(-log_vars) * losses + F.softplus(log_vars)).sum()


def compute_uniform_ood_loss(cosines_ood: torch.Tensor, scale: float = 32.0) -> torch.Tensor:
    """Non-negative uniform-target OOD cross-entropy loss (Eq. 16, >= log C)."""
    logits_ood = cosines_ood * scale
    uniform_dist = torch.full_like(logits_ood, 1.0 / logits_ood.size(1))
    return F.cross_entropy(logits_ood, uniform_dist)


def calibrate_thresholds(
    scores_by_class: Dict[int, Iterable[float]],
    num_classes: int,
    k_coef: float = 3.0,
    tau_min: float = 0.50,
    mode: str = "mean_std",
    min_samples: int = 5,
) -> Tuple[Dict[int, float], float]:
    """Calibrate per-class dynamic angular thresholds using Mean/Std or Median/MAD.

    Returns:
        thresholds: dict mapping class index -> calibrated threshold tau_c.
        floor_hit_rate: percentage of classes that reached the static floor tau_min.
    """
    thresholds: Dict[int, float] = {}
    floor_hits = 0
    for c in range(num_classes):
        vals = np.asarray(list(scores_by_class.get(c, [])), dtype=np.float64)
        if len(vals) < min_samples:
            thresholds[c] = float(tau_min)
            floor_hits += 1
            continue
        if mode == "mean_std":
            raw_tau = float(vals.mean() - k_coef * vals.std())
        elif mode == "median_mad":
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            raw_tau = med - 1.4826 * k_coef * mad
        else:
            raise ValueError(f"Unsupported threshold mode: {mode}")
        if raw_tau <= tau_min:
            floor_hits += 1
        thresholds[c] = max(raw_tau, float(tau_min))

    floor_hit_rate = (floor_hits / max(1, num_classes)) * 100.0
    return thresholds, floor_hit_rate


class TrafficDataset(Dataset):
    """Loads preprocessed bimodal .pt feature files from a directory."""

    def __init__(self, data_dir: str, allowed_files: Optional[List[str]] = None):
        self.seqs, self.stats, self.labels = [], [], []
        pt_files = sorted(glob.glob(os.path.join(data_dir, "*.pt")))
        if allowed_files is not None:
            allowed_set = set(allowed_files)
            pt_files = [f for f in pt_files if os.path.basename(f) in allowed_set]

        for fpath in pt_files:
            data = torch.load(fpath, weights_only=False)
            self.seqs.append(data["seq"].float())
            self.stats.append(data["stats"].float())
            self.labels.append(data["labels"].long())

        if self.seqs:
            self.seqs = torch.cat(self.seqs, dim=0)
            self.stats = torch.cat(self.stats, dim=0)
            self.labels = torch.cat(self.labels, dim=0)
        else:
            self.seqs = torch.empty((0, 30, 3), dtype=torch.float32)
            self.stats = torch.empty((0, 50), dtype=torch.float32)
            self.labels = torch.empty((0,), dtype=torch.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.seqs[idx], self.stats[idx], self.labels[idx]
