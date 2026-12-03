"""Tests for Path 2 self-supervised pretraining and cross-modal attention fine-tuning."""

from pathlib import Path

from nonchalant_affect.training.datasets import generate_synthetic_multimodal_dataset
from nonchalant_affect.training.multimodal_model import train_multimodal
from nonchalant_affect.training.ssl_pretrain import pretrain_ssl


def test_ssl_pretrain_and_multimodal_fusion_end_to_end(tmp_path: Path) -> None:
    unl_man, lbl_man = generate_synthetic_multimodal_dataset(
        tmp_path / "data",
        n_unlabeled=40,
        n_labeled=80,
        seed=11,
    )

    ssl_ckpt = tmp_path / "ssl_encoder.pt"
    ssl_summary = pretrain_ssl(
        manifest_path=unl_man,
        checkpoint_out=ssl_ckpt,
        epochs=4,
        batch_size=16,
        embed_dim=32,
        device="cpu",
    )
    assert ssl_ckpt.exists()
    assert ssl_summary.final_loss >= 0.0

    fusion_ckpt = tmp_path / "fusion.pt"
    trn_summary = train_multimodal(
        manifest_path=lbl_man,
        checkpoint_out=fusion_ckpt,
        ssl_checkpoint=ssl_ckpt,
        epochs=18,
        batch_size=16,
        embed_dim=32,
        device="cpu",
    )
    assert fusion_ckpt.exists()
    assert trn_summary.val_state_acc >= 0.65
    assert trn_summary.val_arousal_mae < 0.25


def test_cli_synth_demo(tmp_path: Path) -> None:
    from nonchalant_affect.apps.cli import main

    rc = main(
        [
            "synth-demo",
            "--work-dir",
            str(tmp_path / "cli_demo"),
            "--epochs-ssl",
            "2",
            "--epochs-fusion",
            "3",
        ]
    )
    assert rc == 0
    assert (tmp_path / "cli_demo" / "ssl_encoder.pt").exists()
    assert (tmp_path / "cli_demo" / "multimodal_fusion.pt").exists()
