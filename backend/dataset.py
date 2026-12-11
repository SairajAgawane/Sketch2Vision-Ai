"""
Sketch2Vision AI - Dataset Management Pipeline
Handles loading, pairing, validation, resizing, normalization, data augmentation,
and train/validation splitting for facial sketch and photo datasets (such as CUFS).
"""
import os
import re
import glob
import random
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import tensorflow as tf

IMG_SIZE = 256

def extract_base_id(filename: str) -> str:
    """
    Extracts the normalized identity from either photo or sketch filename.
    Examples:
        'f-039-01.jpg' -> 'f-039-01'
        'f-039-01-sz1.jpg' -> 'f-039-01'
        'm-063-01-sz2.png' -> 'm-063-01'
    """
    stem = Path(filename).stem
    # Remove CUFS and dataset variant suffixes like '_sketch', '_photo', '-sz1', etc.
    stem_clean = re.sub(r"(_sketch|_photo|-sz\d+)$", "", stem, flags=re.IGNORECASE)
    return stem_clean.strip().lower()

def pair_sketches_and_photos(
    sketches_dir: str,
    photos_dir: str
) -> List[Tuple[str, str, str]]:
    """
    Scans sketches and photos directories and matches them strictly by identity.
    Returns: List of tuples (identity, sketch_path, photo_path)
    """
    s_dir = Path(sketches_dir)
    p_dir = Path(photos_dir)

    if not s_dir.exists() or not p_dir.exists():
        return []

    # Supported image extensions
    exts = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp")
    
    sketch_files = []
    photo_files = []
    for ext in exts:
        sketch_files.extend(s_dir.glob(ext))
        photo_files.extend(p_dir.glob(ext))

    # Map identity -> file path
    sketch_map: Dict[str, str] = {}
    for s in sketch_files:
        uid = extract_base_id(s.name)
        sketch_map[uid] = str(s)

    photo_map: Dict[str, str] = {}
    for p in photo_files:
        uid = extract_base_id(p.name)
        photo_map[uid] = str(p)

    # Intersect common identities
    common_ids = sorted(set(sketch_map.keys()) & set(photo_map.keys()))
    pairs = [(uid, sketch_map[uid], photo_map[uid]) for uid in common_ids]
    
    return pairs

def load_image_pair(
    sketch_path: tf.Tensor,
    photo_path: tf.Tensor,
    img_size: int = IMG_SIZE
) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Loads, decodes, resizes, and normalizes sketch and photo to [-1, 1].
    """
    # Sketch
    s_bytes = tf.io.read_file(sketch_path)
    sketch = tf.image.decode_image(s_bytes, channels=3, expand_animations=False)
    sketch = tf.image.resize(sketch, [img_size, img_size], method="lanczos3")
    sketch = (tf.cast(sketch, tf.float32) / 127.5) - 1.0

    # Photo
    p_bytes = tf.io.read_file(photo_path)
    photo = tf.image.decode_image(p_bytes, channels=3, expand_animations=False)
    photo = tf.image.resize(photo, [img_size, img_size], method="lanczos3")
    photo = (tf.cast(photo, tf.float32) / 127.5) - 1.0

    return sketch, photo

def augment_image_pair(
    sketch: tf.Tensor,
    photo: tf.Tensor,
    img_size: int = IMG_SIZE
) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Synchronized data augmentation for cGAN paired training:
    - Random scaling to 286x286 then random crop back to 256x256
    - Random horizontal flip applied identically to both sketch and photo
    """
    # Random jitter: resize up to 286x286
    jitter_size = int(img_size * 1.117)
    s_resized = tf.image.resize(sketch, [jitter_size, jitter_size], method="nearest")
    p_resized = tf.image.resize(photo, [jitter_size, jitter_size], method="nearest")

    # Stack both images to perform synchronized random crop
    stacked = tf.concat([s_resized, p_resized], axis=-1)
    cropped = tf.image.random_crop(stacked, size=[img_size, img_size, 6])
    
    s_cropped = cropped[:, :, :3]
    p_cropped = cropped[:, :, 3:]

    # Synchronized random horizontal flip
    if tf.random.uniform(()) > 0.5:
        s_cropped = tf.image.flip_left_right(s_cropped)
        p_cropped = tf.image.flip_left_right(p_cropped)

    # Sketch Domain Invariance Augmentations (Contrast jitter & pencil texture noise)
    if tf.random.uniform(()) > 0.4:
        # Scale to [0, 1] for contrast adjustment
        s_01 = (s_cropped + 1.0) / 2.0
        s_01 = tf.image.random_contrast(s_01, lower=0.8, upper=1.3)
        s_01 = tf.image.random_brightness(s_01, max_delta=0.1)
        s_cropped = (tf.clip_by_value(s_01, 0.0, 1.0) * 2.0) - 1.0

    if tf.random.uniform(()) > 0.5:
        # Add subtle graphite noise to sketch
        noise = tf.random.normal(tf.shape(s_cropped), mean=0.0, stddev=0.03)
        s_cropped = tf.clip_by_value(s_cropped + noise, -1.0, 1.0)

    return s_cropped, p_cropped

def create_dataset(
    pairs: List[Tuple[str, str, str]],
    batch_size: int = 1,
    is_training: bool = True,
    augment: bool = True,
    shuffle_buffer: int = 400
) -> tf.data.Dataset:
    """
    Constructs a tf.data.Dataset pipeline.
    """
    sketch_paths = [p[1] for p in pairs]
    photo_paths = [p[2] for p in pairs]

    ds = tf.data.Dataset.from_tensor_slices((sketch_paths, photo_paths))
    
    if is_training:
        ds = ds.shuffle(min(len(pairs), shuffle_buffer))

    ds = ds.map(load_image_pair, num_parallel_calls=tf.data.AUTOTUNE)

    if is_training and augment:
        ds = ds.map(augment_image_pair, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

def split_pairs(
    pairs: List[Tuple[str, str, str]],
    train_ratio: float = 0.8,
    seed: int = 42
) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str, str]]]:
    """Splits paired list into training and validation subsets."""
    random_inst = random.Random(seed)
    shuffled = list(pairs)
    random_inst.shuffle(shuffled)
    
    cutoff = int(len(shuffled) * train_ratio)
    train_pairs = shuffled[:cutoff]
    val_pairs = shuffled[cutoff:]
    return train_pairs, val_pairs

if __name__ == "__main__":
    test_sketches = "pix2pix-face-sketch-to-photo/sketches"
    test_photos = "pix2pix-face-sketch-to-photo/photos"
    pairs = pair_sketches_and_photos(test_sketches, test_photos)
    print(f"Discovered and paired {len(pairs)} items from CUFS dataset.")
    if pairs:
        print("First 3 matched pairs:")
        for uid, s, p in pairs[:3]:
            print(f"  ID: {uid} -> Sketch: {os.path.basename(s)}, Photo: {os.path.basename(p)}")
        train_p, val_p = split_pairs(pairs, 0.8)
        print(f"Split: {len(train_p)} training, {len(val_p)} validation.")
