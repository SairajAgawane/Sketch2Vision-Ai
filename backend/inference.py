"""
Sketch2Vision AI - Pix2Pix Model Inference Engine
Loads trained Pix2Pix U-Net generator cleanly (supports lazy loading & genuine status reporting)
and executes training-matched facial sketch-to-portrait synthesis saved in lossless PNG format.
"""
import os
import sys
import time
import tempfile
from pathlib import Path
from typing import Dict, Any, Optional

# Safeguards for Windows environment
sys.modules['jax'] = None
sys.modules['jaxlib'] = None
os.environ['MPLCONFIGDIR'] = tempfile.gettempdir()
os.environ['KERAS_BACKEND'] = 'tensorflow'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
import keras
import numpy as np

from preprocessing import (
    preprocess_sketch,
    postprocess_generated_tensor,
    pil_to_base64,
    analyze_image_quality,
    load_keras_model_compat
)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_SEARCH_PATHS = [
    _PROJECT_ROOT / "pix2pix-face-sketch-to-photo/models/pix2pix_generator_cufs.keras",
    _PROJECT_ROOT / "models/checkpoints/pix2pix_generator_best.keras",
    _PROJECT_ROOT / "pix2pix-face-sketch-to-photo/models/pix2pix_generator_best.keras",
    _PROJECT_ROOT / "models/pix2pix_generator_best.keras",
    _PROJECT_ROOT / "models/checkpoints/pix2pix_generator_cufs.keras"
]


class Sketch2VisionInference:
    _instance = None
    _model = None
    _model_path = None
    _param_count = None
    _last_error = None
    _load_time_sec = None

    def __init__(self, model_path: Optional[str] = None, lazy: bool = False):
        if not lazy:
            self.load_model(model_path)

    @classmethod
    def get_instance(cls, model_path: Optional[str] = None, lazy: bool = False):
        if cls._instance is None:
            cls._instance = cls(model_path, lazy=lazy)
        return cls._instance

    def find_model_path(self, explicit_path: Optional[str] = None) -> Optional[Path]:
        if explicit_path and Path(explicit_path).exists():
            return Path(explicit_path)

        for path in MODEL_SEARCH_PATHS:
            if path.exists():
                return path
            parent_path = Path("..") / path
            if parent_path.exists():
                return parent_path
        return None

    def load_model(self, model_path: Optional[str] = None) -> bool:
        resolved_path = self.find_model_path(model_path)
        if resolved_path is None:
            self._last_error = f"No Pix2Pix checkpoint found in {[str(p) for p in MODEL_SEARCH_PATHS]}"
            print(f"[Inference] Warning: {self._last_error}")
            self._model = None
            self._model_path = None
            self._param_count = None
            return False

        print(f"[Inference] Loading generator model from: {resolved_path}")
        start_t = time.time()
        try:
            self._model = load_keras_model_compat(str(resolved_path))
            self._model_path = str(resolved_path)
            self._param_count = int(self._model.count_params())
            self._load_time_sec = round(time.time() - start_t, 2)
            self._last_error = None
            print(f"[Inference] Model loaded successfully in {self._load_time_sec}s! Params: {self._param_count:,}")
            return True
        except Exception as e:
            self._last_error = f"Failed to load Pix2Pix checkpoint '{resolved_path}': {e}"
            print(f"[Inference] Error: {self._last_error}")
            self._model = None
            self._model_path = None
            self._param_count = None
            return False

    def is_model_ready(self) -> bool:
        return self._model is not None

    def is_ready(self) -> bool:
        return self.is_model_ready()

    def ensure_loaded(self, model_path: Optional[str] = None) -> bool:
        if self.is_model_ready():
            return True
        return self.load_model(model_path)

    def get_last_error(self) -> Optional[str]:
        return self._last_error

    def get_model_info(self) -> Dict[str, Any]:
        resolved_candidate = self.find_model_path()
        return {
            "id": "pix2pix",
            "loaded": self.is_model_ready(),
            "checkpoint_exists": resolved_candidate is not None,
            "model_path": self._model_path or (str(resolved_candidate) if resolved_candidate else None),
            "checkpoint_name": Path(self._model_path).name if self._model_path else (resolved_candidate.name if resolved_candidate else None),
            "parameters": self._param_count,
            "load_time_sec": self._load_time_sec,
            "last_error": self._last_error,
            "architecture": "Pix2Pix 4-Level U-Net Generator (Encoder-Decoder + Skip Connections)",
            "discriminator_architecture": "70x70 PatchGAN Discriminator (paired training)",
            "input_resolution": "256x256x3",
            "output_resolution": "256x256x3",
            "normalization_range": "[-1.0, 1.0]",
            "output_format": "PNG (Lossless)",
            "pipeline": "EXIF Fix + Alpha White Composite + Aspect-Preserving Lanczos 256x256 + [-1,1] Norm"
        }

    def generate(
        self,
        sketch_input: Any,
        save_output_dir: Optional[str] = None,
        auto_align: bool = False,
        style_mode: str = "classic_id",
        skin_smoothing: float = 0.0,
        landmark_clarity: float = 0.0
    ) -> Dict[str, Any]:
        """
        Executes training-matched facial sketch-to-portrait synthesis and saves lossless PNGs.
        """
        if not self.ensure_loaded():
            raise RuntimeError(self._last_error or "Pix2Pix Generator checkpoint is not loaded.")

        start_time = time.time()

        # Step 1: Training-matched preprocessing
        input_tensor, pil_sketch, sketch_bgr, prep_meta = preprocess_sketch(
            sketch_input, auto_align=auto_align, return_metadata=True
        )

        # Step 2: Forward pass in evaluation mode (training=False)
        gen_start = time.time()
        pred_tensor = self._model(input_tensor, training=False).numpy()
        gen_ms = (time.time() - gen_start) * 1000.0

        # Step 3: Clean [-1, 1] -> [0, 255] RGB conversion
        pil_photo = postprocess_generated_tensor(
            pred_tensor,
            preprocessed_sketch_bgr=sketch_bgr,
            style_mode=style_mode,
            skin_smoothing=skin_smoothing,
            landmark_clarity=landmark_clarity
        )
        total_ms = (time.time() - start_time) * 1000.0

        # Step 4: Persist lossless PNG files if output directory is provided
        saved_paths = {}
        s_path = None
        p_path = None
        if save_output_dir:
            os.makedirs(save_output_dir, exist_ok=True)
            timestamp = int(time.time() * 1000)
            sketch_filename = f"sketch_{timestamp}.png"
            photo_filename = f"photo_{timestamp}.png"

            s_path = os.path.join(save_output_dir, sketch_filename)
            p_path = os.path.join(save_output_dir, photo_filename)

            pil_sketch.save(s_path, "PNG")
            pil_photo.save(p_path, "PNG")

            saved_paths = {
                "sketch_path": s_path,
                "photo_path": p_path,
                "sketch_filename": sketch_filename,
                "photo_filename": photo_filename
            }

        # Step 5: Objective Image Quality Analysis (pixel statistics, not AI accuracy)
        quality_analysis = {
            "input_sketch": analyze_image_quality(pil_sketch, s_path, "PNG"),
            "generated_portrait": analyze_image_quality(pil_photo, p_path, "PNG"),
            "disclaimer": "Sharpness, blur status, brightness, and contrast are objective pixel-level statistics, not AI identity accuracy."
        }

        ckpt_name = Path(self._model_path).name if self._model_path else "pix2pix_generator"
        return {
            "status": "success",
            "model_id": "pix2pix",
            "model_name": f"Pix2Pix U-Net ({ckpt_name})",
            "architecture": "Pix2Pix cGAN (4-Level U-Net Generator + 70x70 PatchGAN)",
            "checkpoint": self._model_path,
            "resolution": f"{pil_photo.width}x{pil_photo.height}",
            "output_format": "PNG",
            "generation_time_ms": round(gen_ms, 1),
            "total_time_ms": round(total_ms, 1),
            "preprocessing_details": prep_meta,
            "postprocessing_details": {
                "denormalization": "([-1.0, 1.0] + 1.0) * 127.5 -> uint8 RGB",
                "style_mode": style_mode,
                "skin_smoothing": round(float(skin_smoothing), 2),
                "output_format": "Lossless PNG (256x256x3)"
            },
            "quality_analysis": quality_analysis,
            "limitations": (
                "Trained at 256x256 resolution on the CUFS studio dataset (188 frontal pairs). "
                "Out-of-distribution Google sketches, non-frontal poses, or sparse line drawings may "
                "exhibit studio blue-background bias, blur, or color bleed."
            ),
            "sketch_preview_base64": pil_to_base64(pil_sketch, format="PNG"),
            "photo_result_base64": pil_to_base64(pil_photo, format="PNG"),
            "saved_files": saved_paths
        }


if __name__ == "__main__":
    engine = Sketch2VisionInference.get_instance()
    print("Model info:", engine.get_model_info())
    if engine.is_model_ready():
        test_sketch = "pix2pix-face-sketch-to-photo/cufs_pix2pix/val/sketches/f-042-01-sz1.jpg"
        if Path(test_sketch).exists():
            res = engine.generate(test_sketch, save_output_dir="generated_images")
            print("Test synthesis:", res["status"], res["resolution"], res["generation_time_ms"], "ms")
