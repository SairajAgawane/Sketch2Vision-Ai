"""
Sketch2Vision-FaceGAN - Dedicated Model Inference Engine
Loads the trained 6-level Res-UNet generator cleanly (with genuine readiness checks,
lazy loading support, error tracking, and objective image quality analysis).
"""
import os
import sys
import time
import tempfile
from pathlib import Path
from typing import Dict, Any, Optional

# Safeguards
sys.modules['jax'] = None
sys.modules['jaxlib'] = None
os.environ['MPLCONFIGDIR'] = tempfile.gettempdir()
os.environ['KERAS_BACKEND'] = 'tensorflow'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
import keras
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "backend"))
from preprocessing import (
    preprocess_sketch,
    postprocess_generated_tensor,
    pil_to_base64,
    analyze_image_quality,
    load_keras_model_compat
)

FACEGAN_SEARCH_PATHS = [
    _PROJECT_ROOT / "models/checkpoints_facegan/facegan_generator_v2_sharp.keras",
    _PROJECT_ROOT / "models/checkpoints_facegan/facegan_generator_best.keras",
    _PROJECT_ROOT / "models/checkpoints_facegan/facegan_generator_latest.keras"
]


class Sketch2VisionFaceGANInference:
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
        for p in FACEGAN_SEARCH_PATHS:
            if p.exists():
                return p
        return None

    def load_model(self, model_path: Optional[str] = None) -> bool:
        resolved = self.find_model_path(model_path)
        if resolved is None:
            self._last_error = f"FaceGAN checkpoint not found in {[str(p) for p in FACEGAN_SEARCH_PATHS]}"
            print(f"[FaceGAN] {self._last_error}")
            self._model = None
            self._model_path = None
            self._param_count = None
            return False

        print(f"[FaceGAN] Loading Sketch2Vision-FaceGAN generator from: {resolved}")
        t0 = time.time()
        try:
            self._model = load_keras_model_compat(str(resolved))
            self._model_path = str(resolved)
            self._param_count = int(self._model.count_params())
            self._load_time_sec = round(time.time() - t0, 2)
            self._last_error = None
            print(f"[FaceGAN] Model loaded successfully in {self._load_time_sec}s! Params: {self._param_count:,}")
            return True
        except Exception as e:
            self._last_error = f"Failed to load FaceGAN checkpoint '{resolved}': {e}"
            print(f"[FaceGAN] {self._last_error}")
            self._model = None
            self._model_path = None
            self._param_count = None
            return False

    def is_model_ready(self) -> bool:
        """Standardized readiness check matching Sketch2VisionInference."""
        return self._model is not None

    def is_ready(self) -> bool:
        """Backwards-compatible alias for is_model_ready()."""
        return self.is_model_ready()

    def ensure_loaded(self, model_path: Optional[str] = None) -> bool:
        """Performs real lazy loading if model weights are not yet loaded."""
        if self.is_model_ready():
            return True
        return self.load_model(model_path)

    def get_last_error(self) -> Optional[str]:
        return self._last_error

    def get_model_info(self) -> Dict[str, Any]:
        resolved_candidate = self.find_model_path()
        return {
            "id": "facegan",
            "loaded": self.is_model_ready(),
            "checkpoint_exists": resolved_candidate is not None,
            "model_path": self._model_path or (str(resolved_candidate) if resolved_candidate else None),
            "checkpoint_name": Path(self._model_path).name if self._model_path else (resolved_candidate.name if resolved_candidate else None),
            "parameters": self._param_count,
            "load_time_sec": self._load_time_sec,
            "last_error": self._last_error,
            "architecture": "Sketch2Vision-FaceGAN (6-Level Res-UNet + Residual Bottleneck)",
            "discriminator_architecture": "70x70 PatchGAN Discriminator (paired training)",
            "input_resolution": "256x256x3",
            "output_resolution": "256x256x3",
            "normalization_range": "[-1.0, 1.0]",
            "output_format": "PNG (Lossless)"
        }

    def generate(
        self,
        sketch_input: Any,
        save_output_dir: Optional[str] = None,
        auto_align: bool = False,
        style_mode: str = "classic_id",
        skin_smoothing: float = 0.0,
        landmark_clarity: float = 0.0,
        **kwargs
    ) -> Dict[str, Any]:
        if not self.ensure_loaded():
            raise RuntimeError(self._last_error or "Sketch2Vision-FaceGAN model weights failed to load.")

        t0 = time.time()
        tensor, pil_sketch, sketch_bgr, prep_meta = preprocess_sketch(
            sketch_input, auto_align=auto_align, return_metadata=True
        )

        t_gen = time.time()
        pred = self._model(tensor, training=False).numpy()
        gen_ms = (time.time() - t_gen) * 1000.0

        pil_photo = postprocess_generated_tensor(
            pred,
            preprocessed_sketch_bgr=sketch_bgr,
            style_mode=style_mode,
            skin_smoothing=skin_smoothing,
            landmark_clarity=landmark_clarity
        )
        total_ms = (time.time() - t0) * 1000.0

        ckpt_name = Path(self._model_path).name if self._model_path else "facegan_generator.keras"
        model_version = "Sketch2Vision-FaceGAN v2" if "v2_sharp" in str(self._model_path) else "Sketch2Vision-FaceGAN"

        saved = {}
        s_path = None
        p_path = None
        if save_output_dir:
            os.makedirs(save_output_dir, exist_ok=True)
            ts = int(time.time() * 1000)
            s_name = f"facegan_sketch_{ts}.png"
            p_name = f"facegan_photo_{ts}.png"
            s_path = os.path.join(save_output_dir, s_name)
            p_path = os.path.join(save_output_dir, p_name)
            pil_sketch.save(s_path, "PNG")
            pil_photo.save(p_path, "PNG")
            saved = {
                "sketch_path": s_path,
                "photo_path": p_path,
                "sketch_filename": s_name,
                "photo_filename": p_name
            }

        quality_analysis = {
            "input_sketch": analyze_image_quality(pil_sketch, s_path, "PNG"),
            "generated_portrait": analyze_image_quality(pil_photo, p_path, "PNG"),
            "disclaimer": "Sharpness, blur status, brightness, and contrast are objective pixel-level statistics, not AI identity accuracy."
        }

        return {
            "status": "success",
            "model_id": "facegan",
            "model_name": f"{model_version} ({ckpt_name})",
            "architecture": "6-Level Res-UNet Generator + 70x70 PatchGAN (Residual Bottleneck)",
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
                "Trained for 10 base epochs + 6 CPU fine-tuning epochs on 80 CUFS training pairs "
                "(256x256). Limited training duration yields softer facial textures compared "
                "to the 100-epoch Pix2Pix CUFS checkpoint; requires additional epochs on GPU for sharper details."
            ),
            "sketch_preview_base64": pil_to_base64(pil_sketch, format="PNG"),
            "photo_result_base64": pil_to_base64(pil_photo, format="PNG"),
            "saved_files": saved
        }
