"""
Sketch2Vision-FaceGAN - Complete Model Training Engine
Trains the proprietary Sketch2Vision-FaceGAN model with compound multi-loss optimization,
validation monitoring, checkpoint management, and progression visualization.
"""
import os
import sys
import time
import json
import argparse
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

from architecture import build_facegan_generator, build_facegan_discriminator
from losses import FaceGANLosses
from dataset_prep import prepare_facegan_dataset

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
        axs[2].set_title(f"Sketch2Vision-FaceGAN (Epoch {epoch})", fontsize=11, fontweight="bold")
        axs[2].axis("off")

        plt.tight_layout()
        plt.savefig(output_dir / f"epoch_{epoch:03d}.png", dpi=150)
        plt.close(fig)
        break

def train_sketch2vision_facegan(
    epochs: int = 30,
    batch_size: int = 2,
    lr: float = 2e-4,
    lambda_l1: float = 100.0,
    lambda_edge: float = 10.0,
    dataset_dir: str = "dataset_facegan",
    checkpoint_dir: str = "models/checkpoints_facegan",
    preview_dir: str = "facegan_training_outputs",
    resume: bool = False
):
    print("=" * 80)
    print(" Sketch2Vision-FaceGAN: Proprietary Deep Generative Model Training")
    print("=" * 80)

    # 1. Dataset Verification
    ds_path = Path(dataset_dir)
    if not ds_path.exists():
        print(f"[Dataset] '{dataset_dir}' not found. Preparing from raw sources...")
        prepare_facegan_dataset(output_dir=dataset_dir)

    train_s = str(ds_path / "train" / "sketches")
    train_p = str(ds_path / "train" / "photos")
    val_s = str(ds_path / "val" / "sketches")
    val_p = str(ds_path / "val" / "photos")

    train_pairs = pair_sketches_and_photos(train_s, train_p)
    val_pairs = pair_sketches_and_photos(val_s, val_p)

    print(f"[Dataset] Train pairs: {len(train_pairs)} | Val pairs: {len(val_pairs)}")
    assert len(train_pairs) > 0, "No training pairs found!"

    train_ds = create_dataset(train_pairs, batch_size=batch_size, is_training=True, augment=True)
    val_ds = create_dataset(val_pairs, batch_size=1, is_training=False, augment=False)

    # 2. Build Models
    ckpt_path = Path(checkpoint_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    prev_path = Path(preview_dir)
    prev_path.mkdir(parents=True, exist_ok=True)

    generator = build_facegan_generator()
    discriminator = build_facegan_discriminator()

    gen_optimizer = keras.optimizers.Adam(learning_rate=lr, beta_1=0.5)
    disc_optimizer = keras.optimizers.Adam(learning_rate=lr, beta_1=0.5)

    loss_engine = FaceGANLosses(lambda_l1=lambda_l1, lambda_edge=lambda_edge)

    # Checkpoint Manager for safe resumption
    checkpoint = tf.train.Checkpoint(
        generator=generator,
        discriminator=discriminator,
        gen_optimizer=gen_optimizer,
        disc_optimizer=disc_optimizer
    )
    checkpoint_manager = tf.train.CheckpointManager(
        checkpoint, directory=str(ckpt_path / "tf_ckpts"), max_to_keep=3
    )

    start_epoch = 0
    if resume and checkpoint_manager.latest_checkpoint:
        checkpoint.restore(checkpoint_manager.latest_checkpoint)
        print(f"[Resume] Restored weights from {checkpoint_manager.latest_checkpoint}")
        try:
            start_epoch = int(checkpoint_manager.latest_checkpoint.split("-")[-1])
        except Exception:
            start_epoch = 0

    best_g_loss = float("inf")
    best_model_path = ckpt_path / "facegan_generator_best.keras"
    latest_model_path = ckpt_path / "facegan_generator_latest.keras"
    history_log_path = ckpt_path / "training_history.json"

    history_log = []
    if history_log_path.exists() and resume:
        try:
            with open(history_log_path, "r") as f:
                history_log = json.load(f)
        except Exception:
            history_log = []

    @tf.function
    def train_step(sketch, photo):
        with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
            fake_photo = generator(sketch, training=True)

            disc_real = discriminator([sketch, photo], training=True)
            disc_fake = discriminator([sketch, fake_photo], training=True)

            gen_total, gen_adv, l1_loss, edge_loss = loss_engine.generator_loss(disc_fake, fake_photo, photo)
            disc_total, disc_real_loss, disc_fake_loss = loss_engine.discriminator_loss(disc_real, disc_fake)

        gen_grads = gen_tape.gradient(gen_total, generator.trainable_variables)
        disc_grads = disc_tape.gradient(disc_total, discriminator.trainable_variables)

        gen_optimizer.apply_gradients(zip(gen_grads, generator.trainable_variables))
        disc_optimizer.apply_gradients(zip(disc_grads, discriminator.trainable_variables))

        return gen_total, disc_total, l1_loss, edge_loss

    print(f"\n[Training] Starting Sketch2Vision-FaceGAN training from epoch {start_epoch + 1} to {epochs}...")

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        g_losses, d_losses, l1_losses, edge_losses = [], [], [], []

        for sketch_batch, photo_batch in train_ds:
            g_l, d_l, l1_l, e_l = train_step(sketch_batch, photo_batch)
            g_losses.append(float(g_l))
            d_losses.append(float(d_l))
            l1_losses.append(float(l1_l))
            edge_losses.append(float(e_l))

        avg_g = sum(g_losses) / len(g_losses)
        avg_d = sum(d_losses) / len(d_losses)
        avg_l1 = sum(l1_losses) / len(l1_losses)
        avg_edge = sum(edge_losses) / len(edge_losses)
        elapsed = time.time() - t0

        print(
            f"Epoch [{epoch + 1:02d}/{epochs:02d}] | "
            f"G_Loss: {avg_g:.4f} (L1: {avg_l1:.4f}, Edge: {avg_edge:.4f}) | "
            f"D_Loss: {avg_d:.4f} | Time: {elapsed:.1f}s"
        )

        # Save Visual Preview
        save_epoch_preview(generator, val_ds, epoch + 1, prev_path)

        # Log metrics
        epoch_record = {
            "epoch": epoch + 1,
            "g_loss": round(avg_g, 4),
            "d_loss": round(avg_d, 4),
            "l1_loss": round(avg_l1, 4),
            "edge_loss": round(avg_edge, 4),
            "time_sec": round(elapsed, 1)
        }
        history_log.append(epoch_record)

        # Checkpoint saving
        checkpoint_manager.save(checkpoint_number=epoch + 1)
        generator.save(str(latest_model_path))

        if avg_g < best_g_loss:
            best_g_loss = avg_g
            generator.save(str(best_model_path))
            print(f"  --> Saved new BEST Sketch2Vision-FaceGAN generator (Loss: {best_g_loss:.4f})")

        with open(history_log_path, "w") as f:
            json.dump(history_log, f, indent=2)

    print("\n" + "=" * 80)
    print(" Sketch2Vision-FaceGAN Training Completed Successfully!")
    print(f"  Best Generator: {best_model_path}")
    print(f"  Latest Generator: {latest_model_path}")
    print(f"  History Log: {history_log_path}")
    print("=" * 80)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sketch2Vision-FaceGAN Training")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    args = parser.parse_args()

    train_sketch2vision_facegan(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        resume=args.resume
    )
