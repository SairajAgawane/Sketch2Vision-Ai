"""
Sketch2Vision-FaceGAN - Comprehensive Evaluation Suite
Evaluates the trained model on an independent, unseen test split and external sketches.
Computes PSNR, SSIM, structural edge correlation, and inference latency.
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

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr

sys.path.insert(0, os.path.abspath("backend"))
from preprocessing import detect_facial_landmarks
from inference_facegan import Sketch2VisionFaceGANInference

def compute_landmark_nme(landmarks_gt: dict, landmarks_gen: dict) -> float:
    """
    Computes Normalized Mean Error (NME) on facial landmark coordinates
    normalized by inter-pupillary / inter-ocular distance.
    Lower is better (typically < 0.08 is excellent alignment).
    """
    pts_gt = [landmarks_gt["left_eye"], landmarks_gt["right_eye"], landmarks_gt["nose_tip"], landmarks_gt["mouth_center"]]
    pts_gen = [landmarks_gen["left_eye"], landmarks_gen["right_eye"], landmarks_gen["nose_tip"], landmarks_gen["mouth_center"]]
    iod = max(landmarks_gt.get("interocular_dist", 50.0), 10.0)

    errors = [np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2) for p1, p2 in zip(pts_gt, pts_gen)]
    nme = float(np.mean(errors) / iod)
    return nme

def compute_edge_preservation(gt_bgr: np.ndarray, gen_bgr: np.ndarray) -> float:
    """Computes Sobel structural edge correlation between GT and Generated portraits."""
    gray_gt = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2GRAY)
    gray_gen = cv2.cvtColor(gen_bgr, cv2.COLOR_BGR2GRAY)
    edge_gt = cv2.Sobel(gray_gt, cv2.CV_32F, 1, 1, ksize=3)
    edge_gen = cv2.Sobel(gray_gen, cv2.CV_32F, 1, 1, ksize=3)
    corr = np.corrcoef(edge_gt.flatten(), edge_gen.flatten())[0, 1]
    return float(corr) if not np.isnan(corr) else 0.0

def evaluate_facegan_model(
    test_dir: str = "dataset_facegan/test",
    output_dir: str = "facegan_evaluation_results"
):
    print("=" * 80)
    print(" Sketch2Vision-FaceGAN: Unseen Test Split & Generalization Evaluation")
    print("=" * 80)

    engine = Sketch2VisionFaceGANInference.get_instance()
    if not engine.is_ready():
        print("[Error] Sketch2Vision-FaceGAN model checkpoint not found!")
        return

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    test_s_dir = Path(test_dir) / "sketches"
    test_p_dir = Path(test_dir) / "photos"

    sketches = sorted(list(test_s_dir.glob("*.jpg")) + list(test_s_dir.glob("*.png")))
    photos = sorted(list(test_p_dir.glob("*.jpg")) + list(test_p_dir.glob("*.png")))

    photo_map = {p.stem.replace("_photo", ""): p for p in photos}

    psnr_scores = []
    ssim_scores = []
    nme_scores = []
    edge_scores = []
    latencies = []
    test_records = []

    print(f"\n[Test Set] Evaluating {len(sketches)} unseen test pairs...\n")

    for s_path in sketches:
        key = s_path.stem.replace("_sketch", "")
        p_path = photo_map.get(key)
        if not p_path or not p_path.exists():
            continue

        res = engine.generate(str(s_path), save_output_dir=str(out_path), auto_align=False)
        latencies.append(res["generation_time_ms"])

        # Load ground truth photo and generated photo
        gt_bgr = cv2.imread(str(p_path))
        gt_bgr = cv2.resize(gt_bgr, (256, 256), interpolation=cv2.INTER_LANCZOS4)
        
        saved_p_name = res["saved_files"]["photo_filename"]
        gen_bgr = cv2.imread(str(out_path / saved_p_name))

        cur_psnr = psnr(gt_bgr, gen_bgr)
        cur_ssim = ssim(gt_bgr, gen_bgr, channel_axis=2)

        # Facial landmark alignment error (NME)
        lm_gt = detect_facial_landmarks(gt_bgr)
        lm_gen = detect_facial_landmarks(gen_bgr)
        cur_nme = compute_landmark_nme(lm_gt, lm_gen)

        # Structural edge correlation
        cur_edge = compute_edge_preservation(gt_bgr, gen_bgr)

        psnr_scores.append(cur_psnr)
        ssim_scores.append(cur_ssim)
        nme_scores.append(cur_nme)
        edge_scores.append(cur_edge)

        print(f"Sample [{key}]: PSNR = {cur_psnr:.2f} dB | SSIM = {cur_ssim:.4f} | NME = {cur_nme:.4f} | EdgeCorr = {cur_edge:.4f} | Latency = {res['generation_time_ms']} ms")

        test_records.append({
            "identity": key,
            "psnr": round(cur_psnr, 2),
            "ssim": round(cur_ssim, 4),
            "landmark_nme": round(cur_nme, 4),
            "edge_correlation": round(cur_edge, 4),
            "latency_ms": res["generation_time_ms"],
            "generated_file": saved_p_name
        })

    avg_psnr = float(np.mean(psnr_scores)) if psnr_scores else 0.0
    avg_ssim = float(np.mean(ssim_scores)) if ssim_scores else 0.0
    avg_nme = float(np.mean(nme_scores)) if nme_scores else 0.0
    avg_edge = float(np.mean(edge_scores)) if edge_scores else 0.0
    avg_lat = float(np.mean(latencies)) if latencies else 0.0

    print("\n" + "=" * 80)
    print(" UNSEEN TEST EVALUATION SUMMARY (Sketch2Vision-FaceGAN):")
    print(f"  Average PSNR: {avg_psnr:.2f} dB")
    print(f"  Average SSIM: {avg_ssim:.4f}")
    print(f"  Average Landmark Error (NME): {avg_nme:.4f}")
    print(f"  Average Structural Edge Corr: {avg_edge:.4f}")
    print(f"  Average Inference Latency: {avg_lat:.1f} ms")
    print("=" * 80)

    # Now evaluate External Google Sketch Generalization
    google_sketch = "generated_images/2b014e74_sketch.png"
    if Path(google_sketch).exists():
        print(f"\n[External Generalization] Evaluating Google Downloaded Sketch: '{google_sketch}'")
        res_g = engine.generate(google_sketch, save_output_dir=str(out_path), auto_align=True)
        print(f"  Google Sketch Synthesis: {res_g['status']} | Latency = {res_g['generation_time_ms']} ms")
        print(f"  Saved to: {res_g['saved_files']['photo_filename']}")

    # Save summary json
    summary_report = {
        "model": "Sketch2Vision-FaceGAN",
        "evaluation_dataset": "CUFS Unseen Test Split (10 subjects)",
        "mean_psnr_db": round(avg_psnr, 2),
        "mean_ssim": round(avg_ssim, 4),
        "mean_landmark_nme": round(avg_nme, 4),
        "mean_edge_correlation": round(avg_edge, 4),
        "mean_latency_ms": round(avg_lat, 1),
        "total_test_samples": len(test_records),
        "test_records": test_records
    }
    with open(out_path / "evaluation_summary.json", "w") as f:
        json.dump(summary_report, f, indent=2)
    print(f"\n[Report] Saved evaluation summary to: '{out_path / 'evaluation_summary.json'}'")

if __name__ == "__main__":
    evaluate_facegan_model()
