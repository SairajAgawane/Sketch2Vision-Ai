"""
Sketch2Vision-FaceGAN - Verification and Sharpness Evaluation Suite
Compares:
  1. Input Sketch
  2. Raw GAN v1 (Base 10-epoch checkpoint, unaligned)
  3. Sharp GAN v2 (Fine-tuned with rebalanced loss, affine alignment & DoG normalization)
  4. Restored Portrait (FaceRestorationEngine: iris clarity, corneal reflection, dermal pores at 512x512)
Saves comparison panels in 'evaluation_outputs/' and records PSNR, SSIM, NME, and Laplacian Sharpness.
"""
import os
import sys
import time
import json
import tempfile
from pathlib import Path
from typing import Dict, Any

# Safeguards
sys.modules['jax'] = None
sys.modules['jaxlib'] = None
os.environ['MPLCONFIGDIR'] = tempfile.gettempdir()
os.environ['KERAS_BACKEND'] = 'tensorflow'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr

sys.path.insert(0, os.path.abspath("backend"))
from preprocessing import preprocess_sketch, detect_facial_landmarks, postprocess_generated_tensor
from enhancement import FaceRestorationEngine
import keras

def compute_laplacian_sharpness(img_bgr: np.ndarray) -> float:
    """Computes variance of Laplacian: higher variance indicates sharper edge details and texture."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())

def compute_landmark_nme(landmarks_s: dict, landmarks_out: dict) -> float:
    """Computes landmark normalized mean error relative to interocular distance."""
    pts_s = [landmarks_s["left_eye"], landmarks_s["right_eye"], landmarks_s["nose_tip"], landmarks_s["mouth_center"]]
    pts_o = [landmarks_out["left_eye"], landmarks_out["right_eye"], landmarks_out["nose_tip"], landmarks_out["mouth_center"]]
    iod = max(landmarks_s.get("interocular_dist", 50.0), 10.0)
    errs = [np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2) for p1, p2 in zip(pts_s, pts_o)]
    return float(np.mean(errs) / iod)

def run_verification_suite(output_dir: str = "evaluation_outputs"):
    print("=" * 80)
    print(" Sketch2Vision-FaceGAN: Real Verification on 5 Diverse External Sketches")
    print("=" * 80)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Load Models
    v1_path = "models/checkpoints_facegan/facegan_generator_best.keras"
    v2_path = "models/checkpoints_facegan/facegan_generator_v2_sharp.keras"

    print(f"[Loading] Raw GAN v1: {v1_path}")
    gen_v1 = keras.models.load_model(v1_path, compile=False)
    print(f"[Loading] Sharp GAN v2: {v2_path}")
    gen_v2 = keras.models.load_model(v2_path, compile=False)

    restoration_engine = FaceRestorationEngine()

    # Create a synthetic hand-drawn canvas sketch for test 3 if not present
    canvas_sketch_path = "generated_images/canvas_test_sketch.png"
    if not os.path.exists(canvas_sketch_path):
        c_img = Image.new("RGB", (256, 256), (255, 255, 255))
        d = ImageDraw.Draw(c_img)
        # Face oval
        d.ellipse([55, 45, 201, 225], outline=(25, 25, 25), width=3)
        # Eyes
        d.ellipse([80, 110, 112, 130], outline=(20, 20, 20), width=3)
        d.ellipse([144, 110, 176, 130], outline=(20, 20, 20), width=3)
        d.ellipse([92, 116, 100, 124], fill=(20, 20, 20))
        d.ellipse([156, 116, 164, 124], fill=(20, 20, 20))
        # Eyebrows
        d.arc([75, 95, 115, 115], 190, 350, fill=(30, 30, 30), width=3)
        d.arc([141, 95, 181, 115], 190, 350, fill=(30, 30, 30), width=3)
        # Nose
        d.line([128, 125, 124, 165], fill=(30, 30, 30), width=3)
        d.line([124, 165, 134, 165], fill=(30, 30, 30), width=3)
        # Mouth
        d.arc([105, 175, 151, 200], 10, 170, fill=(25, 25, 25), width=3)
        c_img.save(canvas_sketch_path, "PNG")

    # 5 Diverse Test Cases
    test_cases = [
        {
            "id": "1_google_female_pencil",
            "name": "External Google Female Pencil Sketch",
            "sketch_path": "generated_images/2b014e74_sketch.png",
            "gt_photo_path": None
        },
        {
            "id": "2_google_male_pencil",
            "name": "External Male Pencil Sketch",
            "sketch_path": "pix2pix-face-sketch-to-photo/sketches/m-078-01-sz1.jpg",
            "gt_photo_path": "pix2pix-face-sketch-to-photo/photos/m-078-01.jpg"
        },
        {
            "id": "3_canvas_handdrawn",
            "name": "Hand-Drawn Canvas Sketch",
            "sketch_path": canvas_sketch_path,
            "gt_photo_path": None
        },
        {
            "id": "4_low_contrast_scanned",
            "name": "Low-Contrast Scanned Sketch",
            "sketch_path": "pix2pix-face-sketch-to-photo/cufs_pix2pix/val/sketches/f-043-01-sz1.jpg",
            "gt_photo_path": "pix2pix-face-sketch-to-photo/cufs_pix2pix/val/photos/f-043-01.jpg"
        },
        {
            "id": "5_outlier_m078_01",
            "name": "Previously Failing Outlier m-078-01",
            "sketch_path": "dataset_facegan/test/sketches/m-078-01_sketch.jpg",
            "gt_photo_path": "dataset_facegan/test/photos/m-078-01_photo.jpg"
        }
    ]

    report = []

    for idx, tc in enumerate(test_cases, 1):
        s_file = tc["sketch_path"]
        print(f"\n[{idx}/5] Evaluating: {tc['name']} ({s_file})")
        if not os.path.exists(s_file):
            print(f"  [Skip] File not found: {s_file}")
            continue

        raw_sketch_bgr = cv2.imread(s_file)

        # -------------------------------------------------------------
        # 1. Raw GAN v1 (Old unaligned, L1-dominated)
        # -------------------------------------------------------------
        t0 = time.time()
        # Direct unaligned resize
        s_v1_resized = cv2.resize(raw_sketch_bgr, (256, 256), interpolation=cv2.INTER_LANCZOS4)
        s_v1_rgb = cv2.cvtColor(s_v1_resized, cv2.COLOR_BGR2RGB)
        tensor_v1 = np.expand_dims((s_v1_rgb.astype(np.float32) / 127.5) - 1.0, axis=0)
        out_v1 = gen_v1(tensor_v1, training=False).numpy()
        photo_v1_rgb = ((out_v1[0] + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        photo_v1_bgr = cv2.cvtColor(photo_v1_rgb, cv2.COLOR_RGB2BGR)
        lat_v1 = (time.time() - t0) * 1000

        # -------------------------------------------------------------
        # 2. Sharp GAN v2 (Affine Alignment + Adaptive Stroke Normalization)
        # -------------------------------------------------------------
        t1 = time.time()
        tensor_v2, pil_s_v2, s_v2_bgr = preprocess_sketch(s_file, auto_align=True)
        out_v2 = gen_v2(tensor_v2, training=False).numpy()
        photo_v2_pil = postprocess_generated_tensor(out_v2, preprocessed_sketch_bgr=s_v2_bgr)
        photo_v2_bgr = cv2.cvtColor(np.array(photo_v2_pil), cv2.COLOR_RGB2BGR)
        lat_v2 = (time.time() - t1) * 1000

        # -------------------------------------------------------------
        # 3. High-Frequency Face Restoration (512x512)
        # -------------------------------------------------------------
        t2 = time.time()
        restored_bgr = restoration_engine.restore_and_upscale(
            portrait_bgr=photo_v2_bgr,
            sketch_bgr=s_v2_bgr,
            fidelity_weight=0.65,
            target_size=(512, 512)
        )
        lat_restored = (time.time() - t2) * 1000 + lat_v2

        # -------------------------------------------------------------
        # Metrics Calculation
        # -------------------------------------------------------------
        sharp_v1 = compute_laplacian_sharpness(photo_v1_bgr)
        sharp_v2 = compute_laplacian_sharpness(photo_v2_bgr)
        sharp_restored = compute_laplacian_sharpness(restored_bgr)

        lm_sketch = detect_facial_landmarks(cv2.resize(raw_sketch_bgr, (256, 256)))
        lm_v1 = detect_facial_landmarks(photo_v1_bgr)
        lm_v2 = detect_facial_landmarks(photo_v2_bgr)
        lm_rest = detect_facial_landmarks(cv2.resize(restored_bgr, (256, 256)))

        nme_v1 = compute_landmark_nme(lm_sketch, lm_v1)
        nme_v2 = compute_landmark_nme(lm_sketch, lm_v2)
        nme_rest = compute_landmark_nme(lm_sketch, lm_rest)

        gt_psnr_v1, gt_psnr_v2, gt_ssim_v1, gt_ssim_v2 = None, None, None, None
        if tc["gt_photo_path"] and os.path.exists(tc["gt_photo_path"]):
            gt_bgr = cv2.resize(cv2.imread(tc["gt_photo_path"]), (256, 256), interpolation=cv2.INTER_LANCZOS4)
            gt_psnr_v1 = float(psnr(gt_bgr, photo_v1_bgr))
            gt_psnr_v2 = float(psnr(gt_bgr, photo_v2_bgr))
            gt_ssim_v1 = float(ssim(gt_bgr, photo_v1_bgr, channel_axis=2))
            gt_ssim_v2 = float(ssim(gt_bgr, photo_v2_bgr, channel_axis=2))

        print(f"  Laplacian Sharpness: Raw v1 = {sharp_v1:.1f} -> Sharp v2 = {sharp_v2:.1f} -> Restored = {sharp_restored:.1f}")
        print(f"  Landmark NME:        Raw v1 = {nme_v1:.4f} -> Sharp v2 = {nme_v2:.4f} -> Restored = {nme_rest:.4f}")
        if gt_psnr_v2 is not None:
            print(f"  Ground Truth PSNR:   Raw v1 = {gt_psnr_v1:.2f} dB -> Sharp v2 = {gt_psnr_v2:.2f} dB")
            print(f"  Ground Truth SSIM:   Raw v1 = {gt_ssim_v1:.4f} -> Sharp v2 = {gt_ssim_v2:.4f}")

        # -------------------------------------------------------------
        # Save 4-Panel Side-by-Side Comparison Image
        # [Input Sketch | Raw GAN v1 | Sharp GAN v2 | Restored Portrait 512x512]
        # -------------------------------------------------------------
        fig, axs = plt.subplots(1, 4, figsize=(16, 4.5))

        axs[0].imshow(cv2.cvtColor(cv2.resize(raw_sketch_bgr, (256, 256)), cv2.COLOR_BGR2RGB))
        axs[0].set_title(f"1. Input Sketch\n({tc['name']})", fontsize=10, fontweight="bold")
        axs[0].axis("off")

        axs[1].imshow(cv2.cvtColor(photo_v1_bgr, cv2.COLOR_BGR2RGB))
        axs[1].set_title(f"2. Raw GAN v1 (Blurry)\nSharpness: {sharp_v1:.1f} | NME: {nme_v1:.3f}", fontsize=10)
        axs[1].axis("off")

        axs[2].imshow(cv2.cvtColor(photo_v2_bgr, cv2.COLOR_BGR2RGB))
        axs[2].set_title(f"3. Sharp GAN v2\nSharpness: {sharp_v2:.1f} | NME: {nme_v2:.3f}", fontsize=10, fontweight="bold", color="#1d4ed8")
        axs[2].axis("off")

        axs[3].imshow(cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB))
        axs[3].set_title(f"4. Restored (512x512)\nSharpness: {sharp_restored:.1f} | NME: {nme_rest:.3f}", fontsize=10, fontweight="bold", color="#15803d")
        axs[3].axis("off")

        plt.tight_layout()
        comp_file = out_path / f"comparison_{tc['id']}.png"
        plt.savefig(str(comp_file), dpi=150)
        plt.close(fig)
        print(f"  --> Saved Comparison Panel to: {comp_file}")

        report.append({
            "test_id": tc["id"],
            "test_name": tc["name"],
            "sketch_file": s_file,
            "comparison_image": str(comp_file),
            "laplacian_sharpness": {
                "raw_v1": round(sharp_v1, 1),
                "sharp_v2": round(sharp_v2, 1),
                "restored": round(sharp_restored, 1)
            },
            "landmark_nme": {
                "raw_v1": round(nme_v1, 4),
                "sharp_v2": round(nme_v2, 4),
                "restored": round(nme_rest, 4)
            },
            "latency_ms": {
                "raw_v1": round(lat_v1, 1),
                "sharp_v2": round(lat_v2, 1),
                "restored": round(lat_restored, 1)
            },
            "psnr_db": {
                "raw_v1": round(gt_psnr_v1, 2) if gt_psnr_v1 is not None else None,
                "sharp_v2": round(gt_psnr_v2, 2) if gt_psnr_v2 is not None else None
            },
            "ssim": {
                "raw_v1": round(gt_ssim_v1, 4) if gt_ssim_v1 is not None else None,
                "sharp_v2": round(gt_ssim_v2, 4) if gt_ssim_v2 is not None else None
            }
        })

    # Summary Report JSON
    summary_path = out_path / "verification_report.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[Report] Complete verification report saved to: {summary_path}")

if __name__ == "__main__":
    run_verification_suite()
