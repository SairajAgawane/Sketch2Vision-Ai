"""
Sketch2Vision-FaceGAN v2 - Sharp Fine-Tuning Engine
Fine-tunes the generator with rebalanced multi-loss optimization (low L1, strong edge & Laplacian sharpness),
on-the-fly sketch domain augmentation, and produces 'facegan_generator_v2_sharp.keras'.
"""
import os
import sys
import time
import json
import tempfile
from pathlib import Path

# Safeguards
sys.modules['jax'] = None
sys.modules['jaxlib'] = None
os.environ['MPLCONFIGDIR'] = tempfile.gettempdir()
os.environ['KERAS_BACKEND'] = 'tensorflow'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

from architecture import build_facegan_discriminator
from losses import FaceGANLosses

sys.path.insert(0, os.path.abspath("backend"))
from dataset import pair_sketches_and_photos, create_dataset

def save_epoch_preview(generator, val_ds, epoch: int, output_dir: Path):
    """Saves validation preview comparison triplet for visual tracking."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for v_sketch, v_photo in val_ds.take(1):
        v_fake = generator(v_sketch, training=False)
        
        s_disp = (v_sketch[0].numpy() + 1.0) / 2.0
        p_disp = (v_photo[0].numpy() + 1.0) / 2.0
        f_disp = (v_fake[0].numpy() + 1.0) / 2.0

        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        axs[0].imshow(s_disp)
        axs[0].set_title("Input Sketch", fontsize=11, fontweight="bold")
        axs[0].axis("off")

        axs[1].imshow(p_disp)
        axs[1].set_title("Real Photo Target", fontsize=11, fontweight="bold")
        axs[1].axis("off")

        axs[2].imshow(f_disp)
        axs[2].set_title(f"FaceGAN v2 Sharp (Epoch {epoch})", fontsize=11, fontweight="bold")
        axs[2].axis("off")

        plt.tight_layout()
        plt.savefig(output_dir / f"epoch_v2_{epoch:03d}.png", dpi=150)
        plt.close(fig)
        break

def train_facegan_v2(
    epochs: int = 10,
    batch_size: int = 2,
    lr: float = 1e-4,
    base_checkpoint: str = "models/checkpoints_facegan/facegan_generator_best.keras",
    checkpoint_dir: str = "models/checkpoints_facegan",
    preview_dir: str = "facegan_v2_training_outputs",
    dataset_dir: str = "dataset_facegan"
):
    print("=" * 80)
    print(" Sketch2Vision-FaceGAN v2: High-Sharpness Fine-Tuning")
    print(" Rebalanced Loss: Reduced L1, Enhanced Laplacian & Multi-Scale Perceptual Sharpness")
    print("=" * 80)

    # 1. Dataset
    ds_path = Path(dataset_dir)
    train_s = str(ds_path / "train" / "sketches")
    train_p = str(ds_path / "train" / "photos")
    val_s = str(ds_path / "val" / "sketches")
    val_p = str(ds_path / "val" / "photos")

    train_pairs = pair_sketches_and_photos(train_s, train_p)
    val_pairs = pair_sketches_and_photos(val_s, val_p)

    print(f"[Dataset] Train pairs: {len(train_pairs)} | Val pairs: {len(val_pairs)}")
    train_ds = create_dataset(train_pairs, batch_size=batch_size, is_training=True, augment=True)
    val_ds = create_dataset(val_pairs, batch_size=1, is_training=False, augment=False)

    # 2. Load Base Generator Checkpoint (Without Overwriting)
    base_ckpt_path = Path(base_checkpoint)
    if not base_ckpt_path.exists():
        raise FileNotFoundError(f"Base generator checkpoint not found: {base_checkpoint}")

    print(f"[Model] Loading existing weights from: {base_ckpt_path}")
    generator = keras.models.load_model(str(base_ckpt_path), compile=False)
    discriminator = build_facegan_discriminator()

    gen_optimizer = keras.optimizers.Adam(learning_rate=lr, beta_1=0.5)
    disc_optimizer = keras.optimizers.Adam(learning_rate=lr, beta_1=0.5)

    loss_engine = FaceGANLosses(
        lambda_l1=25.0,
        lambda_edge=15.0,
        lambda_laplacian=10.0,
        lambda_perceptual=5.0,
        lambda_adv=2.0
    )

    ckpt_path = Path(checkpoint_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    prev_path = Path(preview_dir)
    prev_path.mkdir(parents=True, exist_ok=True)

    v2_sharp_path = ckpt_path / "facegan_generator_v2_sharp.keras"
    history_v2_path = ckpt_path / "training_history_v2.json"

    @tf.function
    def train_step(sketch, photo):
        with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
            fake_photo = generator(sketch, training=True)

            disc_real = discriminator([sketch, photo], training=True)
            disc_fake = discriminator([sketch, fake_photo], training=True)

            gen_total, gen_adv, l1_loss, edge_loss, lap_loss = loss_engine.generator_loss(
                disc_fake, fake_photo, photo
            )
            disc_total, disc_real_loss, disc_fake_loss = loss_engine.discriminator_loss(
                disc_real, disc_fake
            )

        gen_grads = gen_tape.gradient(gen_total, generator.trainable_variables)
        disc_grads = disc_tape.gradient(disc_total, discriminator.trainable_variables)

        gen_optimizer.apply_gradients(zip(gen_grads, generator.trainable_variables))
        disc_optimizer.apply_gradients(zip(disc_grads, discriminator.trainable_variables))

        return gen_total, disc_total, l1_loss, edge_loss, lap_loss

    # Load existing history if available
    history_v2 = []
    start_epoch = 0
    if history_v2_path.exists():
        try:
            with open(history_v2_path, "r", encoding="utf-8") as f:
                history_v2 = json.load(f)
            start_epoch = len(history_v2)
            print(f"[Resume] Found {start_epoch} prior fine-tuning epochs in {history_v2_path}")
        except Exception:
            history_v2 = []

    print(f"\n[Training] Starting fine-tuning from epoch {start_epoch + 1} to {epochs}...")
    best_loss = float("inf")

    for epoch in range(start_epoch + 1, epochs + 1):
        t0 = time.time()
        g_losses, d_losses, l1_losses, e_losses, lap_losses = [], [], [], [], []

        for s_batch, p_batch in train_ds:
            g_l, d_l, l1_l, e_l, lap_l = train_step(s_batch, p_batch)
            g_losses.append(float(g_l))
            d_losses.append(float(d_l))
            l1_losses.append(float(l1_l))
            e_losses.append(float(e_l))
            lap_losses.append(float(lap_l))

        avg_g = sum(g_losses) / len(g_losses)
        avg_d = sum(d_losses) / len(d_losses)
        avg_l1 = sum(l1_losses) / len(l1_losses)
        avg_e = sum(e_losses) / len(e_losses)
        avg_lap = sum(lap_losses) / len(lap_losses)
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:02d}/{epochs:02d} [{elapsed:.1f}s] - "
            f"G_Total: {avg_g:.4f} | D_Loss: {avg_d:.4f} | "
            f"L1: {avg_l1:.4f} | Edge: {avg_e:.4f} | LapSharp: {avg_lap:.4f}",
            flush=True
        )

        history_v2.append({
            "epoch": epoch,
            "g_loss": round(avg_g, 4),
            "d_loss": round(avg_d, 4),
            "l1_loss": round(avg_l1, 4),
            "edge_loss": round(avg_e, 4),
            "laplacian_loss": round(avg_lap, 4),
            "time_sec": round(elapsed, 1)
        })

        # Save validation preview
        save_epoch_preview(generator, val_ds, epoch, prev_path)

        # Save checkpoint
        if avg_g < best_loss or epoch == epochs:
            best_loss = avg_g
            generator.save(str(v2_sharp_path))
            print(f"  --> Saved Sharp Generator v2 Checkpoint to: {v2_sharp_path}", flush=True)

        # Persist history each epoch
        with open(history_v2_path, "w", encoding="utf-8") as f:
            json.dump(history_v2, f, indent=2)

    print(f"\n[Done] Fine-tuning completed! Saved history to: {history_v2_path}", flush=True)

if __name__ == "__main__":
    train_facegan_v2(epochs=10, batch_size=2, lr=1e-4)
