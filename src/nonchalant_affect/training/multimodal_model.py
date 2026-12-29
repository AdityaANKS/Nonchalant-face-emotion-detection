"""Cross-modal attention architecture fusing subtle facial dynamics, rPPG physiology, and voice."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from nonchalant_affect.training.datasets import (
    AUDIO_FEATURE_DIM,
    MultimodalAffectDataset,
    PHYS_FEATURE_DIM,
    STATE_LABELS,
    VISUAL_FEATURE_DIM,
    load_manifest,
)
from nonchalant_affect.training.ssl_pretrain import VisualMicroEncoder


class SequenceContextEncoder(nn.Module):
    """Encodes slower-horizon rPPG physiology or vocal acoustic dynamics."""

    def __init__(
        self,
        input_dim: int,
        embed_dim: int = 64,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=embed_dim,
            num_layers=num_layers,
            batch_first=True,
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.proj(seq))
        out, _ = self.gru(h)
        return out


class AudioConv1DEncoder(nn.Module):
    """Multi-scale Conv1D + GRU encoder over MFCC, pitch, jitter, and spectral-tilt dynamics."""

    def __init__(
        self,
        input_dim: int = AUDIO_FEATURE_DIM,
        embed_dim: int = 64,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.conv_fast = nn.Conv1d(input_dim, embed_dim, kernel_size=3, padding=1)
        self.conv_phrase = nn.Conv1d(embed_dim, embed_dim, kernel_size=5, padding=2)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(0.1)
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=embed_dim,
            num_layers=num_layers,
            batch_first=True,
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        # seq: (B, T, D) -> temporal Conv1D -> (B, T, E)
        x = seq.transpose(1, 2)
        h = F.gelu(self.conv_fast(x))
        h = h + F.gelu(self.conv_phrase(h))
        h = self.norm(h.transpose(1, 2))
        h = self.dropout(h)
        out, _ = self.gru(h)
        return out


# Backward-compatible alias
PhysiologicalEncoder = SequenceContextEncoder


class NonchalantMultimodalNet(nn.Module):
    """Trimodal cross-attention model bridging fast facial cues, rolling rPPG, and subtle voice."""

    def __init__(
        self,
        visual_dim: int = VISUAL_FEATURE_DIM,
        phys_dim: int = PHYS_FEATURE_DIM,
        audio_dim: int = AUDIO_FEATURE_DIM,
        embed_dim: int = 64,
        num_states: int = len(STATE_LABELS),
    ) -> None:
        super().__init__()
        self.visual_encoder = VisualMicroEncoder(input_dim=visual_dim, embed_dim=embed_dim)
        self.phys_encoder = SequenceContextEncoder(input_dim=phys_dim, embed_dim=embed_dim)
        self.audio_encoder = AudioConv1DEncoder(input_dim=audio_dim, embed_dim=embed_dim)

        # Visual queries attend jointly over physiological + vocal context tokens
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=4,
            dropout=0.1,
            batch_first=True,
        )
        self.fusion_norm = nn.LayerNorm(embed_dim * 2)

        self.shared_mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.arousal_head = nn.Linear(embed_dim, 1)
        self.valence_head = nn.Linear(embed_dim, 1)
        self.suppression_head = nn.Linear(embed_dim, 1)
        self.state_head = nn.Linear(embed_dim, num_states)

    def load_ssl_visual_weights(self, ssl_checkpoint_path: str | Path) -> None:
        """Initialize visual micro-expression encoder from SSL pretrained weights."""
        ckpt = torch.load(ssl_checkpoint_path, map_location="cpu", weights_only=True)
        self.visual_encoder.load_state_dict(ckpt["encoder_state_dict"])

    def encode_context_kv(
        self,
        phys: torch.Tensor,
        audio: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project and cache multi-head (K, V) tensors for slow phys/audio context tokens."""
        phys_tokens = self.phys_encoder(phys)
        if audio is not None:
            audio_tokens = self.audio_encoder(audio)
            context_tokens = torch.cat([phys_tokens, audio_tokens], dim=1)
        else:
            context_tokens = phys_tokens

        e_dim = self.cross_attn.embed_dim
        n_heads = self.cross_attn.num_heads
        head_dim = e_dim // n_heads
        w_in = self.cross_attn.in_proj_weight
        b_in = self.cross_attn.in_proj_bias

        w_k = w_in[e_dim : 2 * e_dim]
        w_v = w_in[2 * e_dim :]
        b_k = b_in[e_dim : 2 * e_dim] if b_in is not None else None
        b_v = b_in[2 * e_dim :] if b_in is not None else None

        bsz, ctx_len, _ = context_tokens.shape
        k_proj = F.linear(context_tokens, w_k, b_k).view(bsz, ctx_len, n_heads, head_dim).transpose(1, 2)
        v_proj = F.linear(context_tokens, w_v, b_v).view(bsz, ctx_len, n_heads, head_dim).transpose(1, 2)
        return k_proj, v_proj

    def forward_with_cached_kv(
        self,
        visual: torch.Tensor,
        cached_kv: Tuple[torch.Tensor, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Run fast visual encoding + cross-attention against cached (K, V) context tensors."""
        vis_tokens = self.visual_encoder(visual)  # (B, Tv, E)
        k_proj, v_proj = cached_kv

        e_dim = self.cross_attn.embed_dim
        n_heads = self.cross_attn.num_heads
        head_dim = e_dim // n_heads
        w_q = self.cross_attn.in_proj_weight[:e_dim]
        b_q = self.cross_attn.in_proj_bias[:e_dim] if self.cross_attn.in_proj_bias is not None else None

        bsz, vis_len, _ = vis_tokens.shape
        q_proj = F.linear(vis_tokens, w_q, b_q).view(bsz, vis_len, n_heads, head_dim).transpose(1, 2)
        drop_p = self.cross_attn.dropout if self.training else 0.0
        attn_heads = F.scaled_dot_product_attention(q_proj, k_proj, v_proj, dropout_p=drop_p)
        attn_flat = attn_heads.transpose(1, 2).contiguous().view(bsz, vis_len, e_dim)
        attended_ctx = self.cross_attn.out_proj(attn_flat)

        vis_pooled = vis_tokens.mean(dim=1)
        ctx_pooled = attended_ctx.mean(dim=1)
        fused = self.fusion_norm(torch.cat([vis_pooled, ctx_pooled], dim=-1))
        feat = self.shared_mlp(fused)
        return {
            "arousal": torch.sigmoid(self.arousal_head(feat)).squeeze(-1),
            "valence": torch.tanh(self.valence_head(feat)).squeeze(-1),
            "suppression": torch.sigmoid(self.suppression_head(feat)).squeeze(-1),
            "state_logits": self.state_head(feat),
        }

    def forward(
        self,
        visual: torch.Tensor,
        phys: torch.Tensor,
        audio: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        vis_tokens = self.visual_encoder(visual)  # (B, Tv, E)
        phys_tokens = self.phys_encoder(phys)     # (B, Tp, E)

        if audio is not None:
            audio_tokens = self.audio_encoder(audio)
            context_tokens = torch.cat([phys_tokens, audio_tokens], dim=1)
        else:
            context_tokens = phys_tokens

        attended_ctx, _ = self.cross_attn(
            query=vis_tokens,
            key=context_tokens,
            value=context_tokens,
        )
        vis_pooled = vis_tokens.mean(dim=1)
        ctx_pooled = attended_ctx.mean(dim=1)

        fused = self.fusion_norm(torch.cat([vis_pooled, ctx_pooled], dim=-1))
        feat = self.shared_mlp(fused)

        return {
            "arousal": torch.sigmoid(self.arousal_head(feat)).squeeze(-1),
            "valence": torch.tanh(self.valence_head(feat)).squeeze(-1),
            "suppression": torch.sigmoid(self.suppression_head(feat)).squeeze(-1),
            "state_logits": self.state_head(feat),
        }


@dataclass(slots=True)
class MultimodalTrainSummary:
    """Training and validation summary for NonchalantMultimodalNet."""

    epochs: int
    train_loss: float
    val_loss: float
    val_state_acc: float
    val_arousal_mae: float
    checkpoint_path: str
    device: str


def train_multimodal(
    manifest_path: str | Path,
    checkpoint_out: str | Path,
    ssl_checkpoint: Optional[str | Path] = None,
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 1e-3,
    embed_dim: int = 64,
    val_fraction: float = 0.2,
    device: str | None = None,
) -> MultimodalTrainSummary:
    """Fine-tune the trimodal cross-attention network (optionally from SSL weights)."""
    records = load_manifest(manifest_path)
    dataset = MultimodalAffectDataset(records, require_labels=True)
    if len(dataset) < 4:
        raise ValueError("Supervised multimodal training needs at least 4 labeled samples.")

    n_val = max(1, int(round(len(dataset) * val_fraction)))
    n_train = max(1, len(dataset) - n_val)
    train_ds, val_ds = random_split(
        dataset,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_loader = DataLoader(train_ds, batch_size=min(batch_size, n_train), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, n_val), shuffle=False)

    model = NonchalantMultimodalNet(embed_dim=embed_dim).to(dev)
    if ssl_checkpoint is not None and Path(ssl_checkpoint).exists():
        model.load_ssl_visual_weights(ssl_checkpoint)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    last_train_loss = 0.0
    for _ in range(epochs):
        model.train()
        total = 0.0
        steps = 0
        for batch in train_loader:
            vis = batch["visual"].to(dev)
            phys = batch["phys"].to(dev)
            audio = batch["audio"].to(dev)
            ar = batch["arousal"].to(dev)
            val = batch["valence"].to(dev)
            sup = batch["suppression"].to(dev)

            optimizer.zero_grad()
            preds = model(vis, phys, audio)
            loss = (
                F.smooth_l1_loss(preds["arousal"], ar)
                + F.smooth_l1_loss(preds["valence"], val)
                + F.smooth_l1_loss(preds["suppression"], sup)
            )
            if "state_label" in batch:
                loss = loss + 0.5 * F.cross_entropy(
                    preds["state_logits"], batch["state_label"].to(dev)
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total += float(loss.detach().cpu())
            steps += 1
        last_train_loss = total / max(1, steps)

    model.eval()
    val_loss_sum = 0.0
    val_steps = 0
    arousal_abs_err = 0.0
    correct = 0
    total_eval = 0
    with torch.no_grad():
        for batch in val_loader:
            vis = batch["visual"].to(dev)
            phys = batch["phys"].to(dev)
            audio = batch["audio"].to(dev)
            ar = batch["arousal"].to(dev)
            val = batch["valence"].to(dev)
            sup = batch["suppression"].to(dev)
            preds = model(vis, phys, audio)

            loss = (
                F.smooth_l1_loss(preds["arousal"], ar)
                + F.smooth_l1_loss(preds["valence"], val)
                + F.smooth_l1_loss(preds["suppression"], sup)
            )
            if "state_label" in batch:
                st = batch["state_label"].to(dev)
                loss = loss + 0.5 * F.cross_entropy(preds["state_logits"], st)
                correct += int((preds["state_logits"].argmax(dim=-1) == st).sum().item())

            arousal_abs_err += float(torch.abs(preds["arousal"] - ar).sum().item())
            total_eval += vis.size(0)
            val_loss_sum += float(loss.cpu())
            val_steps += 1

    ckpt_path = Path(checkpoint_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "embed_dim": embed_dim,
            "model_state_dict": model.state_dict(),
            "state_labels": STATE_LABELS,
        },
        ckpt_path,
    )

    return MultimodalTrainSummary(
        epochs=epochs,
        train_loss=last_train_loss,
        val_loss=val_loss_sum / max(1, val_steps),
        val_state_acc=correct / max(1, total_eval),
        val_arousal_mae=arousal_abs_err / max(1, total_eval),
        checkpoint_path=str(ckpt_path),
        device=str(dev),
    )
