"""
Sketch2Vision AI - Pix2Pix cGAN Training Engine
Supports configurable epochs, batch size, loss tracking, checkpointing, and resuming.
"""
import os
import sys
import time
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

from generator import build_generator
from discriminator import build_discriminator
from dataset import (
    pair_sketches_and_photos,
    split_pairs,
    create_dataset
)

LAMBDA_L1_DEFAULT = 100.0

def make_loss_functions(lambda_l1: float = LAMBDA_L1_DEFAULT):
    bce = keras.losses.BinaryCrossentropy(from_logits=True)

    def generator_loss(disc_fake_output, gen_output, target_photo):
        # Adversarial loss: trick discriminator into predicting 1s
        gan_loss = bce(tf.ones_like(disc_fake_output), disc_fake_output)
        # Mean absolute error (L1 distance) between generated photo and target
        l1_loss = tf.reduce_mean(tf.abs(target_photo - gen_output))
        total_gen_loss = gan_loss + (lambda_l1 * l1_loss)
        return total_gen_loss, gan_loss, l1_loss

    def discriminator_loss(disc_real_output, disc_fake_output):
        # Real loss: classify real photo as 1
        real_loss = bce(tf.ones_like(disc_real_output), disc_real_output)
        # Fake loss: classify generated photo as 0
        fake_loss = bce(tf.zeros_like(disc_fake_output), disc_fake_output)
        total_disc_loss = real_loss + fake_loss
        return total_disc_loss

    return generator_loss, discriminator_loss

def save_sample_triplet(generator, val_ds, epoch: int, output_dir: Path):
    """Generates and saves a preview triplet: (Sketch, Real Photo, Generated)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for v_sketch, v_photo in val_ds.take(1):
        v_fake = generator(v_sketch, training=False)
        
        # Denormalize to [0, 1] for matplotlib display
        s_disp = (v_sketch[0] + 1.0) / 2.0
        p_disp = (v_photo[0] + 1.0) / 2.0
        f_disp = (v_fake[0] + 1.0) / 2.0

        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        axs[0].imshow(s_disp)
        axs[0].set_title("Input Sketch")
        axs[0].axis("off")

        axs[1].imshow(p_disp)
        axs[1].set_title("Real Photo")
        axs[1].axis("off")

        axs[2].imshow(f_disp)
        axs[2].set_title(f"Generated (Epoch {epoch})")
        axs[2].axis("off")

        save_path = output_dir / f"epoch_{epoch:03d}.png"
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close(fig)
        break

def train(
    epochs: int = 100,
    batch_size: int = 1,
    lr: float = 2e-4,
    lambda_l1: float = 100.0,
    sketches_dir: str = "dataset/sketches",
    photos_dir: str = "dataset/photographs",
    checkpoint_dir: str = "models/checkpoints",
    output_preview_dir: str = "outputs_pix2pix",
    resume: bool = False
):
    print("=" * 60)
    print(" Sketch2Vision AI - Pix2Pix cGAN Training Engine")
    print("=" * 60)

    # 1. Dataset Discovery
    # Fallback to pix2pix-face-sketch-to-photo if local dataset empty
    if not (Path(sketches_dir).exists() and len(os.listdir(sketches_dir)) > 0):
        alt_sketches = "pix2pix-face-sketch-to-photo/sketches"
        alt_photos = "pix2pix-face-sketch-to-photo/photos"
        if Path(alt_sketches).exists() and Path(alt_photos).exists():
            print(f"[Dataset] Using existing CUFS dataset from '{alt_sketches}' & '{alt_photos}'")
            sketches_dir = alt_sketches
            photos_dir = alt_photos

    pairs = pair_sketches_and_photos(sketches_dir, photos_dir)
    if not pairs:
        print("[Error] No paired sketch-photo samples found! Please place matched pairs in dataset folders.")
        return

    print(f"[Dataset] Found {len(pairs)} matched sketch-photo pairs.")
    train_pairs, val_pairs = split_pairs(pairs, train_ratio=0.8, seed=42)
    print(f"[Dataset] Training pairs: {len(train_pairs)} | Validation pairs: {len(val_pairs)}")

    train_ds = create_dataset(train_pairs, batch_size=batch_size, is_training=True, augment=True)
    val_ds = create_dataset(val_pairs, batch_size=1, is_training=False, augment=False)

    # 2. Build Models
    ckpt_path = Path(checkpoint_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    out_dir = Path(output_preview_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    generator = build_generator()
    discriminator = build_discriminator()

    gen_optimizer = keras.optimizers.Adam(learning_rate=lr, beta_1=0.5)
    disc_optimizer = keras.optimizers.Adam(learning_rate=lr, beta_1=0.5)

    generator_loss, discriminator_loss = make_loss_functions(lambda_l1)

    # Checkpoint setup for resuming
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
        # Extract epoch from path if available
        try:
            start_epoch = int(checkpoint_manager.latest_checkpoint.split("-")[-1])
        except Exception:
            start_epoch = 0

    best_g_loss = float("inf")
    best_gen_path = ckpt_path / "pix2pix_generator_best.keras"
    latest_gen_path = ckpt_path / "pix2pix_generator_latest.keras"

    @tf.function
    def train_step(sketch, photo):
        with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
            fake_photo = generator(sketch, training=True)

            disc_real = discriminator([sketch, photo], training=True)
            disc_fake = discriminator([sketch, fake_photo], training=True)

            gen_total_loss, gan_loss, l1_loss = generator_loss(disc_fake, fake_photo, photo)
            disc_total_loss = discriminator_loss(disc_real, disc_fake)

        gen_grads = gen_tape.gradient(gen_total_loss, generator.trainable_variables)
        disc_grads = disc_tape.gradient(disc_total_loss, discriminator.trainable_variables)

        gen_optimizer.apply_gradients(zip(gen_grads, generator.trainable_variables))
        disc_optimizer.apply_gradients(zip(disc_grads, discriminator.trainable_variables))

        return gen_total_loss, disc_total_loss, gan_loss, l1_loss

    print(f"[Training] Starting training from epoch {start_epoch + 1} to {epochs}...")
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        g_losses, d_losses = [], []

        for sketch_batch, photo_batch in train_ds:
            g_loss, d_loss, _, _ = train_step(sketch_batch, photo_batch)
            g_losses.append(float(g_loss))
            d_losses.append(float(d_loss))

        avg_g = sum(g_losses) / len(g_losses)
        avg_d = sum(d_losses) / len(d_losses)
        elapsed = time.time() - t0

        print(
            f"Epoch [{epoch + 1}/{epochs}] | "
            f"G_Loss: {avg_g:.4f} | D_Loss: {avg_d:.4f} | Time: {elapsed:.1f}s"
        )

        # Save sample visual preview
        save_sample_triplet(generator, val_ds, epoch + 1, out_dir)

        # Save checkpoints
        checkpoint_manager.save(checkpoint_number=epoch + 1)
        generator.save(str(latest_gen_path))

        if avg_g < best_g_loss:
            best_g_loss = avg_g
            generator.save(str(best_gen_path))
            print(f"  --> Saved new BEST generator checkpoint (G_Loss: {best_g_loss:.4f})")

    print("[Training] Training completed successfully!")
    print(f"[Checkpoints] Best Model: {best_gen_path}")
    print(f"[Checkpoints] Latest Model: {latest_gen_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sketch2Vision AI - GAN Training")
    parser.add_argument("--epochs", type=int, default=100, help="Total training epochs")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--lambda_l1", type=float, default=100.0, help="L1 reconstruction loss weight")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    args = parser.parse_args()

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lambda_l1=args.lambda_l1,
        resume=args.resume
    )
