"""
Sketch2Vision AI - Comprehensive Verification Test Suite
Validates imports, models, dataset loader, preprocessing, inference, and Flask endpoints.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image
import numpy as np
import cv2

# Windows environment guards
sys.modules['jax'] = None
sys.modules['jaxlib'] = None
os.environ['MPLCONFIGDIR'] = tempfile.gettempdir()
os.environ['KERAS_BACKEND'] = 'tensorflow'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Add backend to path
sys.path.insert(0, os.path.abspath("backend"))

from generator import build_generator
from discriminator import build_discriminator
from preprocessing import (
    validate_image_file,
    preprocess_sketch,
    postprocess_generated_tensor,
    pil_to_base64
)
from dataset import (
    pair_sketches_and_photos,
    split_pairs,
    create_dataset
)
from inference import Sketch2VisionInference
import tensorflow as tf

class TestSketch2VisionAI(unittest.TestCase):

    def test_01_generator_architecture(self):
        """Verifies U-Net Generator builds with correct input/output tensor shapes."""
        g = build_generator(img_size=256)
        self.assertEqual(g.input_shape, (None, 256, 256, 3))
        self.assertEqual(g.output_shape, (None, 256, 256, 3))
        dummy = tf.zeros([1, 256, 256, 3])
        out = g(dummy, training=False)
        self.assertEqual(out.shape, (1, 256, 256, 3))
        print("[Pass] Test 1: Generator architecture validated.")

    def test_02_discriminator_architecture(self):
        """Verifies PatchGAN Discriminator builds with paired inputs and patch outputs."""
        d = build_discriminator(img_size=256)
        self.assertEqual(len(d.inputs), 2)
        dummy_s = tf.zeros([1, 256, 256, 3])
        dummy_p = tf.zeros([1, 256, 256, 3])
        out = d([dummy_s, dummy_p], training=False)
        self.assertEqual(out.shape, (1, 30, 30, 1))
        print("[Pass] Test 2: Discriminator architecture validated.")

    def test_03_preprocessing_pipeline(self):
        """Verifies sketch loading, alpha handling, resizing, and normalization to [-1, 1]."""
        self.assertTrue(validate_image_file("sketch.png"))
        self.assertTrue(validate_image_file("face.jpg"))
        self.assertFalse(validate_image_file("model.keras"))

        # Create dummy RGBA image (simulating canvas drawing)
        img = Image.new("RGBA", (300, 400), (255, 255, 255, 0))
        tensor, pil_out, bgr_out = preprocess_sketch(img)
        self.assertEqual(tensor.shape, (1, 256, 256, 3))
        self.assertEqual(pil_out.size, (256, 256))
        self.assertEqual(bgr_out.shape, (256, 256, 3))
        self.assertTrue(np.all(tensor >= -1.0) and np.all(tensor <= 1.0))
        print("[Pass] Test 3: Preprocessing pipeline validated.")

    def test_04_postprocessing_pipeline(self):
        """Verifies output tensor denormalization from [-1, 1] to uint8 [0, 255]."""
        dummy_out = np.random.uniform(-1.0, 1.0, (1, 256, 256, 3)).astype(np.float32)
        pil_res = postprocess_generated_tensor(dummy_out)
        self.assertEqual(pil_res.size, (256, 256))
        self.assertEqual(pil_res.mode, "RGB")
        b64 = pil_to_base64(pil_res)
        self.assertTrue(b64.startswith("data:image/png;base64,"))
        print("[Pass] Test 4: Postprocessing and PNG base64 pipeline validated.")

    def test_05_dataset_pairing(self):
        """Verifies CUFS sketch and photo pairing logic."""
        s_dir = "pix2pix-face-sketch-to-photo/sketches"
        p_dir = "pix2pix-face-sketch-to-photo/photos"
        pairs = pair_sketches_and_photos(s_dir, p_dir)
        self.assertGreater(len(pairs), 0, "CUFS dataset pairs should be found.")
        train_p, val_p = split_pairs(pairs, 0.8)
        self.assertGreater(len(train_p), 0)
        self.assertGreater(len(val_p), 0)
        print(f"[Pass] Test 5: Dataset loader paired {len(pairs)} items successfully.")

    def test_06_model_checkpoint_loading(self):
        """Verifies loading the pretrained pix2pix_generator_best.keras."""
        engine = Sketch2VisionInference.get_instance()
        self.assertTrue(engine.is_model_ready(), "Model checkpoint must be loaded successfully.")
        info = engine.get_model_info()
        self.assertTrue(info["loaded"])
        print(f"[Pass] Test 6: Pretrained model loaded from: {info['model_path']}")

    def test_07_end_to_end_inference(self):
        """Verifies end-to-end generation from an actual facial sketch."""
        engine = Sketch2VisionInference.get_instance()
        test_sketch = "pix2pix-face-sketch-to-photo/cufs_pix2pix/val/sketches/f-042-01-sz1.jpg"
        self.assertTrue(os.path.exists(test_sketch), "Test sketch image should exist.")
        res = engine.generate(test_sketch, save_output_dir="generated_images")
        self.assertEqual(res["status"], "success")
        self.assertIn("sketch_preview_base64", res)
        self.assertIn("photo_result_base64", res)
        self.assertGreater(res["generation_time_ms"], 0)
        print(f"[Pass] Test 7: GAN inference succeeded in {res['generation_time_ms']}ms.")

    def test_08_flask_api_endpoints(self):
        """Verifies Flask server routes (/api/health, /api/samples, /api/generate)."""
        from app import app
        client = app.test_client()

        # 1. Health check
        res = client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "online")
        self.assertEqual(data["model_status"], "ready")

        # 2. Samples
        res_samples = client.get("/api/samples")
        self.assertEqual(res_samples.status_code, 200)
        data_s = res_samples.get_json()
        self.assertGreater(data_s["count"], 0)

        # 3. Generate via sample_id
        sample_id = data_s["samples"][0]["id"]
        res_gen = client.post("/api/generate", json={"sample_id": sample_id})
        self.assertEqual(res_gen.status_code, 200)
        data_gen = res_gen.get_json()
        self.assertEqual(data_gen["status"], "success")
        self.assertIn("photo_preview", data_gen)
        img_id = data_gen["image_id"]

        # 4. Download endpoint (lossless PNG)
        res_dl = client.get(f"/api/download/{img_id}")
        self.assertEqual(res_dl.status_code, 200)
        self.assertEqual(res_dl.mimetype, "image/png")

        # 5. History endpoint
        res_hist = client.get("/api/history")
        self.assertEqual(res_hist.status_code, 200)
        hist = res_hist.get_json()
        self.assertGreater(len(hist), 0)

        # 6. PDF Report generation endpoint
        res_pdf = client.get(f"/api/report/{img_id}")
        self.assertEqual(res_pdf.status_code, 200)
        self.assertEqual(res_pdf.mimetype, "application/pdf")
        self.assertTrue(res_pdf.data.startswith(b"%PDF"))

        # 7. Invalid upload rejection
        import io
        res_bad = client.post(
            "/api/generate",
            data={"sketch_file": (io.BytesIO(b"not an image"), "bad.txt")},
            content_type="multipart/form-data"
        )
        self.assertEqual(res_bad.status_code, 400)

        print("[Pass] Test 8: All Flask API endpoints (PNG download, PDF report, validation) passed successfully.")

    def test_09_facegan_checkpoint_and_inference(self):
        """Verifies Sketch2Vision-FaceGAN model checkpoint, is_model_ready(), and inference."""
        sys.path.insert(0, os.path.abspath("."))
        from inference_facegan import Sketch2VisionFaceGANInference
        facegan = Sketch2VisionFaceGANInference.get_instance()
        self.assertTrue(facegan.ensure_loaded(), "FaceGAN ensure_loaded() must return True.")
        self.assertTrue(facegan.is_ready(), "Sketch2Vision-FaceGAN is_ready() must be True.")
        self.assertTrue(facegan.is_model_ready(), "Sketch2Vision-FaceGAN is_model_ready() must be True.")
        
        test_sketch = "pix2pix-face-sketch-to-photo/cufs_pix2pix/val/sketches/f-042-01-sz1.jpg"
        res = facegan.generate(
            test_sketch,
            save_output_dir="generated_images",
            style_mode="enhanced_hd",
            skin_smoothing=0.6,
            landmark_clarity=0.8
        )
        self.assertEqual(res["status"], "success")
        self.assertIn("photo_result_base64", res)
        self.assertIn("quality_analysis", res)
        self.assertIn("sharpness_laplacian", res["quality_analysis"]["generated_portrait"])
        print(f"[Pass] Test 9: FaceGAN is_model_ready() + inference succeeded in {res['generation_time_ms']}ms.")

    def test_10_training_and_evaluation_endpoints(self):
        """Verifies /api/training/history, /api/training/previews, and /api/evaluation."""
        from app import app
        client = app.test_client()

        # 1. Training history
        res_h = client.get("/api/training/history")
        self.assertEqual(res_h.status_code, 200)
        h_data = res_h.get_json()
        self.assertEqual(h_data["status"], "success")
        self.assertEqual(h_data["total_epochs"], 10)

        # 2. Training previews
        res_p = client.get("/api/training/previews")
        self.assertEqual(res_p.status_code, 200)
        p_data = res_p.get_json()
        self.assertGreaterEqual(p_data["count"], 10)

        # 3. Evaluation summary
        res_e = client.get("/api/evaluation")
        self.assertEqual(res_e.status_code, 200)
        e_data = res_e.get_json()
        self.assertEqual(e_data["status"], "success")
        self.assertIn("mean_landmark_nme", e_data["evaluation"])
        print("[Pass] Test 10: Training history, previews, and evaluation endpoints passed.")

    def test_11_facial_landmarks_detection(self):
        """Verifies facial landmark detection and anthropometric measurements."""
        from preprocessing import detect_facial_landmarks
        img = np.full((256, 256, 3), 200, dtype=np.uint8)
        # Draw eyes and mouth
        cv2_dummy = img.copy()
        cv2.circle(cv2_dummy, (80, 90), 8, (20, 20, 20), -1)
        cv2.circle(cv2_dummy, (176, 90), 8, (20, 20, 20), -1)
        cv2.line(cv2_dummy, (100, 180), (156, 180), (30, 30, 30), 4)

        lm = detect_facial_landmarks(cv2_dummy)
        self.assertIn("left_eye", lm)
        self.assertIn("right_eye", lm)
        self.assertIn("nose_tip", lm)
        self.assertIn("mouth_center", lm)
        self.assertGreater(lm["interocular_dist"], 0)
        print(f"[Pass] Test 11: Facial landmark detection validated (IOD = {lm['interocular_dist']:.1f}px).")

    def test_12_facegan_api_history_crud_and_dataset_explorer(self):
        """Verifies FaceGAN API routing, quality stats, history search/regen/delete, and dataset explorer."""
        from app import app
        client = app.test_client()

        # 1. /api/models readiness contract
        res_m = client.get("/api/models")
        self.assertEqual(res_m.status_code, 200)
        models_list = res_m.get_json().get("models", [])
        self.assertEqual(len(models_list), 2)

        # 2. Sample list + FaceGAN POST /api/generate (verifies is_model_ready fix)
        res_s = client.get("/api/samples")
        sample_id = res_s.get_json()["samples"][0]["id"]
        res_fg = client.post("/api/generate", json={"sample_id": sample_id, "model": "facegan"})
        self.assertEqual(res_fg.status_code, 200)
        fg_data = res_fg.get_json()
        self.assertEqual(fg_data["status"], "success")
        self.assertEqual(fg_data["model_id"], "facegan")
        self.assertIn("quality_analysis", fg_data)
        self.assertIn("input_sketch", fg_data["quality_analysis"])
        self.assertIn("generated_portrait", fg_data["quality_analysis"])
        fg_id = fg_data["image_id"]

        # 3. History search, date filter, and technical_observations
        today_prefix = fg_data["timestamp"][:10]
        res_hf = client.get(f"/api/history?q={fg_id}&date={today_prefix}")
        self.assertEqual(res_hf.status_code, 200)
        filtered = res_hf.get_json()
        self.assertTrue(any(r["id"] == fg_id and "technical_observations" in r for r in filtered))

        # 4. Regenerate from saved sketch
        res_reg = client.post(f"/api/regenerate/{fg_id}", json={"model": "pix2pix"})
        self.assertEqual(res_reg.status_code, 200)
        reg_data = res_reg.get_json()
        reg_id = reg_data["image_id"]

        # 5. Delete temporary test records cleanly
        for tid in (fg_id, reg_id):
            res_del = client.delete(f"/api/history/{tid}")
            self.assertEqual(res_del.status_code, 200)

        # 6. CUFS Dataset Explorer APIs + real dimensions + Studio sample search
        res_ds = client.get("/api/dataset/samples?split=raw_cufs")
        self.assertEqual(res_ds.status_code, 200)
        ds_data = res_ds.get_json()
        self.assertGreater(ds_data["total_matched"], 0)
        first_sample = ds_data["samples"][0]
        self.assertIn("sketch_dimensions", first_sample)
        res_img = client.get(first_sample["sketch_url"])
        self.assertEqual(res_img.status_code, 200)

        res_sq = client.get(f"/api/samples?q={sample_id[:5]}")
        self.assertEqual(res_sq.status_code, 200)
        self.assertGreater(res_sq.get_json()["count"], 0)

        # 7. Real Analytics endpoint
        res_an = client.get("/api/analytics")
        self.assertEqual(res_an.status_code, 200)
        an = res_an.get_json()
        self.assertIn("totals", an)
        self.assertIn("latency_series", an)
        self.assertIn("quality_series", an)

        print("[Pass] Test 12: FaceGAN API, quality stats, history CRUD/regen, dataset dims, and analytics passed.")

if __name__ == "__main__":
    unittest.main()
