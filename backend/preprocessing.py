"""
Sketch2Vision AI - Training-Matched Sketch Preprocessing & Honest Output Processing
Ensures inference preprocessing closely matches the Pix2Pix/CUFS training pipeline:
- Strict file & image payload validation
- EXIF orientation fix & RGBA alpha compositing onto pure white (255, 255, 255)
- Aspect-ratio-preserving padding + antialiased Lanczos resizing to 256x256 RGB
- Gentle illumination flattening ONLY for dark/uneven scanned paper (preserves CUFS & canvas shading)
- Exact [-1.0, 1.0] normalization and clean [0, 255] uint8 RGB denormalization
- Zero fake pore noise injection or artificial eye-darkening
"""
import io
import base64
from typing import Tuple, Union, Optional, Dict, Any
import numpy as np
import cv2
from PIL import Image, ImageOps, UnidentifiedImageError

TARGET_SIZE = (256, 256)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def validate_image_file(filename: str) -> bool:
    """Checks if the uploaded file has an allowed image extension."""
    if not filename or "." not in filename:
        return False
    ext = "." + filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def parse_base64_image(data_uri: str) -> Image.Image:
    """Decodes a base64 Data URI into a PIL Image, raising ValueError on malformed input."""
    if not data_uri or not isinstance(data_uri, str):
        raise ValueError("Empty or invalid image data URI.")
    if "," in data_uri:
        _, encoded = data_uri.split(",", 1)
    else:
        encoded = data_uri
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except Exception:
        image_bytes = base64.b64decode(encoded)
    if not image_bytes:
        raise ValueError("Decoded image payload is empty.")
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
        return img
    except (UnidentifiedImageError, Exception) as exc:
        raise ValueError(f"Invalid or corrupted image payload: {exc}")


def _load_pil_image(image_input: Union[str, bytes, bytearray, io.BytesIO, Image.Image]) -> Image.Image:
    """Loads and verifies an image from path, bytes, BytesIO, base64, or PIL.Image."""
    try:
        if isinstance(image_input, Image.Image):
            pil_img = image_input.copy()
        elif isinstance(image_input, (bytes, bytearray)):
            if len(image_input) == 0:
                raise ValueError("Uploaded file is empty.")
            pil_img = Image.open(io.BytesIO(image_input))
            pil_img.load()
        elif isinstance(image_input, io.BytesIO):
            pil_img = Image.open(image_input)
            pil_img.load()
        elif isinstance(image_input, str):
            if image_input.startswith("data:image"):
                pil_img = parse_base64_image(image_input)
            else:
                pil_img = Image.open(image_input)
                pil_img.load()
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")
    except ValueError:
        raise
    except (UnidentifiedImageError, Exception) as exc:
        raise ValueError(f"Could not decode image file: {exc}")

    if pil_img.width < 16 or pil_img.height < 16:
        raise ValueError(f"Image dimensions too small ({pil_img.width}x{pil_img.height}). Minimum 16x16 required.")

    return pil_img


def _gentle_paper_normalize(pil_rgb: Image.Image) -> Tuple[Image.Image, bool]:
    """
    Flattens gray or uneven scanned paper backgrounds toward clean white (255)
    WITHOUT harsh DoG thresholding so delicate pencil shading stays intact.
    Leaves clean white CUFS sketches and digital canvas drawings untouched.
    """
    arr = np.array(pil_rgb, dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    perim = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_p75 = float(np.percentile(perim, 75))

    if bg_p75 >= 242.0:
        return pil_rgb, False

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    bg_est = cv2.morphologyEx(gray, cv2.MORPH_DILATE, kernel)
    bg_est = cv2.GaussianBlur(bg_est, (31, 31), 0)

    norm = (gray.astype(np.float32) / np.maximum(bg_est.astype(np.float32), 1.0)) * 255.0
    norm = np.clip((norm - 10.0) / 230.0 * 255.0, 0.0, 255.0).astype(np.uint8)
    rgb = cv2.cvtColor(norm, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(rgb, mode="RGB"), True


def detect_facial_landmarks(img_bgr: np.ndarray) -> dict:
    """
    Detects approximate facial landmark coordinates (Left Eye, Right Eye, Nose Tip, Mouth, Chin)
    using OpenCV Haar cascades with strict anthropometric bounds. Kept for evaluation scripts.
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=4,
        minSize=(int(w * 0.15), int(h * 0.15))
    )

    if len(faces) > 0:
        fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        detected = True
    else:
        fw, fh = int(w * 0.58), int(h * 0.65)
        fx, fy = (w - fw) // 2, int(h * 0.18)
        detected = False

    eye_roi_y1 = fy + int(fh * 0.28)
    eye_roi_y2 = fy + int(fh * 0.50)
    left_x1, left_x2 = fx + int(fw * 0.12), fx + int(fw * 0.46)
    right_x1, right_x2 = fx + int(fw * 0.54), fx + int(fw * 0.88)

    left_eye_roi = gray[eye_roi_y1:eye_roi_y2, left_x1:left_x2]
    eyes_left = eye_cascade.detectMultiScale(left_eye_roi, 1.08, 4) if left_eye_roi.size > 0 else ()
    if len(eyes_left) > 0:
        ex, ey, ew, eh = max(eyes_left, key=lambda e: e[2] * e[3])
        lx, ly = left_x1 + ex + ew // 2, eye_roi_y1 + ey + eh // 2
    elif left_eye_roi.size > 0:
        blurred_roi = cv2.GaussianBlur(left_eye_roi, (5, 5), 0)
        _, _, min_loc, _ = cv2.minMaxLoc(blurred_roi)
        lx, ly = left_x1 + min_loc[0], eye_roi_y1 + min_loc[1]
    else:
        lx, ly = fx + int(fw * 0.32), fy + int(fh * 0.39)

    right_eye_roi = gray[eye_roi_y1:eye_roi_y2, right_x1:right_x2]
    eyes_right = eye_cascade.detectMultiScale(right_eye_roi, 1.08, 4) if right_eye_roi.size > 0 else ()
    if len(eyes_right) > 0:
        ex, ey, ew, eh = max(eyes_right, key=lambda e: e[2] * e[3])
        rx, ry = right_x1 + ex + ew // 2, eye_roi_y1 + ey + eh // 2
    elif right_eye_roi.size > 0:
        blurred_roi = cv2.GaussianBlur(right_eye_roi, (5, 5), 0)
        _, _, min_loc, _ = cv2.minMaxLoc(blurred_roi)
        rx, ry = right_x1 + min_loc[0], eye_roi_y1 + min_loc[1]
    else:
        rx, ry = fx + int(fw * 0.68), fy + int(fh * 0.39)

    if abs(ly - ry) > int(fh * 0.12):
        mean_y = (ly + ry) // 2
        ly, ry = mean_y, mean_y

    nx = int((lx + rx) / 2)
    ny = fy + int(fh * 0.62)
    mx = nx
    my = fy + int(fh * 0.78)
    cx = nx
    cy = fy + fh

    iod = float(np.sqrt((rx - lx) ** 2 + (ry - ly) ** 2))
    if iod < 10.0:
        iod = float(fw * 0.38)

    return {
        "detected": detected,
        "face_box": (int(fx), int(fy), int(fw), int(fh)),
        "left_eye": (int(lx), int(ly)),
        "right_eye": (int(rx), int(ry)),
        "nose_tip": (int(nx), int(ny)),
        "mouth_center": (int(mx), int(my)),
        "chin": (int(cx), int(cy)),
        "interocular_dist": iod
    }


def preprocess_sketch(
    image_input: Union[str, bytes, bytearray, io.BytesIO, Image.Image],
    target_size: Tuple[int, int] = TARGET_SIZE,
    auto_align: bool = False,
    return_metadata: bool = False
):
    """
    Training-matched preprocessing pipeline for facial sketches:
    1. Decodes & verifies image format/integrity.
    2. Applies EXIF orientation correction.
    3. Composites alpha transparency onto pure white (255, 255, 255).
    4. Preserves aspect ratio via white padding if aspect ratio > 1.35.
    5. Resizes cleanly with LANCZOS to 256x256 RGB.
    6. Gently normalizes uneven scanned paper backgrounds ONLY when needed (preserves pencil shading).
    7. Scales RGB tensor to [-1.0, 1.0] matching training distribution.
    """
    pil_img = _load_pil_image(image_input)
    orig_size = (pil_img.width, pil_img.height)
    orig_mode = pil_img.mode

    # 1. EXIF Orientation
    try:
        pil_img = ImageOps.exif_transpose(pil_img)
    except Exception:
        pass

    # 2. Alpha compositing onto white background
    alpha_composited = False
    if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
        pil_img = pil_img.convert("RGBA")
        background = Image.new("RGBA", pil_img.size, (255, 255, 255, 255))
        pil_img = Image.alpha_composite(background, pil_img).convert("RGB")
        alpha_composited = True
    else:
        pil_img = pil_img.convert("RGB")

    # 3. Aspect-ratio preserving square padding for non-CUFS wide/tall images
    w, h = pil_img.size
    ratio = max(w, h) / max(1, min(w, h))
    padded_to_square = False
    if ratio > 1.35:
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), (255, 255, 255))
        canvas.paste(pil_img, ((side - w) // 2, (side - h) // 2))
        pil_img = canvas
        padded_to_square = True

    # 4. High-quality Lanczos resize to 256x256
    if pil_img.size != target_size:
        pil_resized = pil_img.resize(target_size, Image.Resampling.LANCZOS)
    else:
        pil_resized = pil_img

    # 5. Gentle background illumination normalization only for gray/scanned backgrounds
    pil_ready, paper_flattened = _gentle_paper_normalize(pil_resized)

    # 6. Exact [-1.0, 1.0] RGB tensor normalization
    rgb_arr = np.array(pil_ready, dtype=np.float32)
    normalized = (rgb_arr / 127.5) - 1.0
    input_tensor = np.expand_dims(normalized, axis=0)

    bgr_processed = cv2.cvtColor(np.array(pil_ready, dtype=np.uint8), cv2.COLOR_RGB2BGR)

    if return_metadata:
        meta: Dict[str, Any] = {
            "original_dimensions": f"{orig_size[0]}x{orig_size[1]}",
            "original_mode": orig_mode,
            "model_input_dimensions": f"{target_size[0]}x{target_size[1]}x3",
            "alpha_composited": alpha_composited,
            "aspect_padded": padded_to_square,
            "paper_background_normalized": paper_flattened,
            "color_space": "RGB",
            "normalization_range": "[-1.0, 1.0]"
        }
        return input_tensor, pil_ready, bgr_processed, meta

    return input_tensor, pil_ready, bgr_processed


def postprocess_generated_tensor(
    output_tensor: np.ndarray,
    preprocessed_sketch_bgr: Optional[np.ndarray] = None,
    style_mode: str = "classic_id",
    skin_smoothing: float = 0.0,
    landmark_clarity: float = 0.0
) -> Image.Image:
    """
    Converts generator output tensor [-1.0, 1.0] cleanly into an authentic RGB PIL Image [0, 255].
    Avoids artificial pore noise, fake eye-socket darkening, or destructive sharpening.
    """
    img_arr = output_tensor[0] if output_tensor.ndim == 4 else output_tensor
    img_rgb = ((img_arr + 1.0) * 127.5).clip(0.0, 255.0).astype(np.uint8)

    # Optional mild bilateral tone polish ONLY when requested explicitly via style/sliders
    if skin_smoothing > 0.05 or style_mode == "enhanced_hd":
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        if skin_smoothing > 0.05:
            sigma = int(8 + min(skin_smoothing, 1.0) * 16)
            smoothed = cv2.bilateralFilter(img_bgr, d=5, sigmaColor=sigma, sigmaSpace=sigma)
            alpha = min(float(skin_smoothing) * 0.45, 0.45)
            img_bgr = cv2.addWeighted(smoothed, alpha, img_bgr, 1.0 - alpha, 0)
        if style_mode == "enhanced_hd":
            lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8, 8))
            l_eq = clahe.apply(l)
            balanced = cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)
            img_bgr = cv2.addWeighted(img_bgr, 0.65, balanced, 0.35, 0)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    return Image.fromarray(img_rgb, mode="RGB")


def pil_to_base64(pil_img: Image.Image, format: str = "PNG") -> str:
    """Encodes a PIL Image into a base64 Data URI (defaults to lossless PNG)."""
    buffered = io.BytesIO()
    fmt = format.upper()
    if fmt == "JPEG":
        pil_img.save(buffered, format="JPEG", quality=95)
        mime = "jpeg"
    else:
        pil_img.save(buffered, format="PNG")
        mime = "png"
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/{mime};base64,{img_str}"


def analyze_image_quality(
    pil_img: Image.Image,
    file_path: Optional[str] = None,
    format_label: str = "PNG"
) -> Dict[str, Any]:
    """
    Computes objective pixel-level image statistics using OpenCV and Pillow:
    - Sharpness (variance of 2D Laplacian operator)
    - Blur classification (Sharp / Moderate / Soft-Blurry based on Laplacian variance)
    - Brightness (mean grayscale luminance [0..255] & %)
    - Contrast (RMS grayscale standard deviation [0..128])
    - Image dimensions, saved file size (bytes/KB), and format.
    Note: These are pixel-level statistics, NOT AI facial identity accuracy metrics.
    """
    rgb_arr = np.array(pil_img.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    if lap_var >= 140.0:
        blur_status = "Sharp"
    elif lap_var >= 55.0:
        blur_status = "Moderate"
    else:
        blur_status = "Soft / Blurry"

    file_size_bytes = None
    if file_path:
        import os
        if os.path.exists(file_path):
            file_size_bytes = os.path.getsize(file_path)

    if file_size_bytes is None:
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG" if format_label.upper() == "PNG" else "JPEG")
        file_size_bytes = len(buf.getvalue())

    return {
        "sharpness_laplacian": round(lap_var, 2),
        "blur_status": blur_status,
        "brightness_mean": round(brightness, 1),
        "brightness_pct": round((brightness / 255.0) * 100.0, 1),
        "contrast_std": round(contrast, 2),
        "dimensions": f"{pil_img.width} x {pil_img.height} px",
        "width": pil_img.width,
        "height": pil_img.height,
        "file_size_bytes": int(file_size_bytes),
        "file_size_kb": round(file_size_bytes / 1024.0, 2),
        "format": format_label.upper()
    }



def load_keras_model_compat(model_path: str):
    """
    Loads a .keras checkpoint across Keras 3.x / TF 2.x environments cleanly,
    patching legacy `tensorflow.python.ops.init_ops_v2` RandomNormal references
    to `keras.initializers` in a temp archive if blocked by strict deserialization.
    """
    import keras
    import tempfile
    import zipfile
    from pathlib import Path

    custom_objs = {"RandomNormal": keras.initializers.RandomNormal}
    try:
        return keras.models.load_model(
            str(model_path),
            compile=False,
            custom_objects=custom_objs,
            safe_mode=False
        )
    except Exception:
        src = Path(model_path)
        patched_zip = Path(tempfile.gettempdir()) / f"compat_{src.name}"
        with zipfile.ZipFile(str(src), "r") as zin, zipfile.ZipFile(str(patched_zip), "w") as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "config.json":
                    txt = data.decode("utf-8").replace(
                        "tensorflow.python.ops.init_ops_v2",
                        "keras.initializers"
                    )
                    data = txt.encode("utf-8")
                zout.writestr(item, data)
        return keras.models.load_model(
            str(patched_zip),
            compile=False,
            custom_objects=custom_objs,
            safe_mode=False
        )
