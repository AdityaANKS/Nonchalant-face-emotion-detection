"""Self-supervised pretraining on unlabeled subtle facial AU dynamics.

Solves nonchalant-face data scarcity by learning representations from abundant
unlabeled video via:
1. Masked temporal span reconstruction (recovering hidden micro-AU dynamics).
2. Contrastive invariance (InfoNCE) across augmented views (jitter, scaling, dropout).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from nonchalant_affect.training.datasets import (
    MultimodalAffectDataset,
    VISUAL_FEATURE_DIM,
    load_manifest,
)


class VisualMicroEncoder(nn.Module):
    """Temporal Conv + Transformer encoder for subtle facial AU dynamics."""

    def __init__(
        self,
        input_dim: int = VISUAL_FEATURE_DIM,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.embed_dim = embed_dim

        self.conv_stem = nn.Sequential(
            nn.Conv1d(input_dim, embed_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1),
        )
        self.norm_in = nn.LayerNorm(embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, T, D)`` facial sequence into ``(B, T, embed_dim)`` tokens."""
        # Conv1d expects (B, D, T)
        h = self.conv_stem(x.transpose(1, 2)).transpose(1, 2)
        h = self.norm_in(h)
        return self.transformer(h)


class FacialMicroSSLModel(nn.Module):
    """Self-supervised Masked Reconstruction + Contrastive Projection wrapper."""

    def __init__(
        self,
        input_dim: int = VISUAL_FEATURE_DIM,
        embed_dim: int = 64,
        proj_dim: int = 32,
    ) -> None:
        super().__init__()
        self.encoder = VisualMicroEncoder(input_dim=input_dim, embed_dim=embed_dim)
        self.reconstruct_head = nn.Linear(embed_dim, input_dim)
        self.proj_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, proj_dim),
        )

    @staticmethod
    def _augment_view(x: torch.Tensor, mask_prob: float = 0.2) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply random temporal span masking + micro-noise jitter."""
        b, t, d = x.shape
        noise = torch.randn_like(x) * 0.015
        scale = 1.0 + (torch.rand((b, 1, d), device=x.device) - 0.5) * 0.15
        aug = x * scale + noise

        mask = torch.rand((b, t), device=x.device) < mask_prob
        aug_masked = aug.clone()
        aug_masked[mask] = 0.0
        return aug_masked, mask

    def forward_ssl(
        self,
        x: torch.Tensor,
        temperature: float = 0.2,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute combined masked-reconstruction MSE + InfoNCE contrastive loss."""
        view1, mask1 = self._augment_view(x, mask_prob=0.22)
        view2, _ = self._augment_view(x, mask_prob=0.15)

        tok1 = self.encoder(view1)
        tok2 = self.encoder(view2)

        # 1. Masked reconstruction loss (focus on masked frames, fallback to all if none)
        pred_x = self.reconstruct_head(tok1)
        if mask1.any():
            recon_loss = F.mse_loss(pred_x[mask1], x[mask1])
        else:
            recon_loss = F.mse_loss(pred_x, x)

        # 2. Pooled contrastive InfoNCE loss between two stochastic views
        z1 = F.normalize(self.proj_head(tok1.mean(dim=1)), dim=-1)
        z2 = F.normalize(self.proj_head(tok2.mean(dim=1)), dim=-1)
        logits = torch.matmul(z1, z2.T) / temperature
        targets = torch.arange(x.size(0), device=x.device)
        contrast_loss = 0.5 * (
            F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)
        )

        total_loss = recon_loss + 0.25 * contrast_loss
        metrics = {
            "total_loss": float(total_loss.detach().cpu()),
            "recon_loss": float(recon_loss.detach().cpu()),
            "contrast_loss": float(contrast_loss.detach().cpu()),
        }
        return total_loss, metrics


@dataclass(slots=True)
class SSLTrainingSummary:
    """Summary returned after self-supervised pretraining."""

    epochs: int
    final_loss: float
    checkpoint_path: str
    device: str


def pretrain_ssl(
    manifest_path: str | Path,
    checkpoint_out: str | Path,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 1e-3,
    embed_dim: int = 64,
    device: str | None = None,
) -> SSLTrainingSummary:
    """Pretrain ``VisualMicroEncoder`` on unlabeled facial AU sequences."""
    records = load_manifest(manifest_path)
    dataset = MultimodalAffectDataset(records, require_labels=False)
    if len(dataset) < 2:
        raise ValueError("SSL pretraining requires at least 2 sequence samples.")

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True, drop_last=False)

    model = FacialMicroSSLModel(input_dim=VISUAL_FEATURE_DIM, embed_dim=embed_dim).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    final_loss = 0.0
    model.train()
    for _ in range(epochs):
        epoch_loss = 0.0
        steps = 0
        for batch in loader:
            vis = batch["visual"].to(dev)
            if vis.size(0) < 2:
                continue
            optimizer.zero_grad()
            loss, _ = model.forward_ssl(vis)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
            steps += 1
        final_loss = epoch_loss / max(1, steps)

    ckpt_path = Path(checkpoint_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "embed_dim": embed_dim,
            "input_dim": VISUAL_FEATURE_DIM,
            "encoder_state_dict": model.encoder.state_dict(),
        },
        ckpt_path,
    )
    return SSLTrainingSummary(
        epochs=epochs,
        final_loss=final_loss,
        checkpoint_path=str(ckpt_path),
        device=str(dev),
    )
