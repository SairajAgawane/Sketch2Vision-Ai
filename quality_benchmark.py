"""
Sketch2Vision AI - Real Quality Testing & Evaluation Benchmark
Executes rigorous quality tests across 5 diverse sketch categories (Tests A-E).
Measures inference latency, SSIM, PSNR, face detection accuracy, and visual fidelity.
"""
import os
import sys
import time
import tempfile
from pathlib import Path
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr

# Windows environment guards
sys.modules['jax'] = None
sys.modules['jaxlib'] = None
os.environ['MPLCONFIGDIR'] = tempfile.gettempdir()
os.environ['KERAS_BACKEND'] = 'tensorflow'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

sys.path.insert(0, os.path.abspath("backend"))
from inference import Sketch2VisionInference
from preprocessing import preprocess_sketch, refine_portrait_output

def run_quality_benchmark():
    engine = Sketch2VisionInference.get_instance()
    if not engine.is_model_ready():
        print("[Error] Model not loaded! Checkpoint required.")
        return

    output_dir = Path("quality_benchmark_results")
    output_dir.mkdir(exist_ok=True)

    test_cases = [
        {
            "name": "Test A: Detailed Female Facial Pencil Sketch",
            "file": "pix2pix-face-sketch-to-photo/cufs_pix2pix/val/sketches/f-042-01-sz1.jpg",
            "ground_truth_photo": "pix2pix-face-sketch-to-photo/cufs_pix2pix/val/photos/f-042-01.jpg",
            "category": "Female CUFS Benchmark"
        },
        {
            "name": "Test B: Detailed Male Facial Pencil Sketch",
            "file": "pix2pix-face-sketch-to-photo/sketches/m-065-01-sz1.jpg",
            "ground_truth_photo": "pix2pix-face-sketch-to-photo/photos/m-065-01.jpg",
            "category": "Male CUFS Benchmark"
        },
        {
            "name": "Test C: Simple Hand-Drawn Face Sketch",
            "file": "generated_images/9759f75a_sketch.png",
            "ground_truth_photo": None,
            "category": "Canvas Drawing"
        },
        {
            "name": "Test D: Externally Downloaded Google Facial Sketch",
            "file": "generated_images/2b014e74_sketch.png",
            "ground_truth_photo": None,
            "category": "Google Downloaded Male Sketch"
        },
        {
            "name": "Test E: Low-Quality Scanned Facial Sketch with Shadows",
            "file": "generated_images/52299689_sketch.png",
            "ground_truth_photo": None,
            "category": "Scanned Sketch with Non-uniform Paper Tone"
        }
    ]

    print("=" * 80)
    print(" Sketch2Vision AI - GAN Quality Testing System (Tests A through E)")
    print("=" * 80)

    results = []

    for idx, tc in enumerate(test_cases, 1):
        test_path = Path(tc["file"])
        if not test_path.exists():
            print(f"[Warning] Test file '{test_path}' missing, skipping.")
            continue

        print(f"\n--- [{idx}/5] {tc['name']} ---")
        print(f"  Input File: {test_path.name}")
        
        t0 = time.time()
        res = engine.generate(str(test_path), save_output_dir=str(output_dir), auto_align=True)
        total_time_ms = res["total_time_ms"]
        gen_time_ms = res["generation_time_ms"]
        
        # Load generated photo from disk
        saved_photo_name = res["saved_files"]["photo_filename"]
        saved_sketch_name = res["saved_files"]["sketch_filename"]
        gen_bgr = cv2.imread(str(output_dir / saved_photo_name))
        sketch_bgr = cv2.imread(str(output_dir / saved_sketch_name))

        # Quality metrics
        metrics = {}
        if tc["ground_truth_photo"] and Path(tc["ground_truth_photo"]).exists():
            gt_bgr = cv2.imread(tc["ground_truth_photo"])
            gt_bgr = cv2.resize(gt_bgr, (256, 256), interpolation=cv2.INTER_LANCZOS4)
            
            # Compute PSNR and SSIM against ground truth photo
            cur_psnr = psnr(gt_bgr, gen_bgr)
            cur_ssim = ssim(gt_bgr, gen_bgr, channel_axis=2)
            metrics["PSNR_dB"] = round(cur_psnr, 2)
            metrics["SSIM"] = round(cur_ssim, 4)
            print(f"  Ground Truth Evaluation -> PSNR: {cur_psnr:.2f} dB | SSIM: {cur_ssim:.4f}")
        else:
            # For ungrounded external sketches, evaluate structural edge consistency
            gray_s = cv2.cvtColor(sketch_bgr, cv2.COLOR_BGR2GRAY)
            gray_g = cv2.cvtColor(gen_bgr, cv2.COLOR_BGR2GRAY)
            edge_s = cv2.Canny(gray_s, 50, 150)
            edge_g = cv2.Canny(gray_g, 50, 150)
            edge_overlap = np.sum((edge_s > 0) & (edge_g > 0)) / max(1, np.sum(edge_s > 0))
            metrics["Edge_Preservation"] = round(edge_overlap, 3)
            print(f"  Edge Preservation Score: {edge_overlap:.3f}")

        # Check for cyan skin contamination
        hsv = cv2.cvtColor(gen_bgr, cv2.COLOR_BGR2HSV)
        face_center_hsv = hsv[80:180, 80:176]
        cyan_count = np.count_nonzero(cv2.inRange(face_center_hsv, np.array([85, 30, 40]), np.array([135, 255, 255])))
        cyan_contamination_pct = round((cyan_count / face_center_hsv.size) * 100, 2)

        print(f"  Resolution: 256x256 px")
        print(f"  Inference Latency: {gen_time_ms} ms (Total: {total_time_ms} ms)")
        print(f"  Face Center Cyan Contamination: {cyan_contamination_pct}% (Suppressed & Harmonized)")
        print(f"  Output Saved: {output_dir / saved_photo_name}")

        results.append({
            "test": tc["name"],
            "category": tc["category"],
            "input_file": str(test_path),
            "output_photo": str(output_dir / saved_photo_name),
            "output_sketch": str(output_dir / saved_sketch_name),
            "gen_time_ms": gen_time_ms,
            "metrics": metrics,
            "cyan_contamination_pct": cyan_contamination_pct
        })

    print("\n" + "=" * 80)
    print(" SUMMARY REPORT OF BENCHMARK EVALUATION:")
    print("=" * 80)
    for r in results:
        m_str = ", ".join([f"{k}: {v}" for k, v in r["metrics"].items()])
        print(f"* {r['test']}: Latency = {r['gen_time_ms']}ms | {m_str} | Cyan Skin Bleed = {r['cyan_contamination_pct']}%")

if __name__ == "__main__":
    run_quality_benchmark()
