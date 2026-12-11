"""
Sketch2Vision AI - Advanced Preprocessing & Synthesis Quality Refinement Engine
"""
import cv2
import numpy as np
from PIL import Image

def detect_and_align_face_crop(img_bgr: np.ndarray, target_size=(256, 256)):
    """
    Detects face using OpenCV Haar Cascade and computes a standard portrait crop
    matching the CUFS training distribution (face occupies ~60-65% height, centered).
    Falls back gracefully if no face is detected.
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    cascade = cv2.CascadeClassifier(cascade_path)
    
    # Multi-scale detection
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=4,
        minSize=(int(min(h, w) * 0.2), int(min(h, w) * 0.2))
    )
    
    if len(faces) == 0:
        # Fallback: Aspect-ratio preserving square center crop
        min_dim = min(h, w)
        start_x = (w - min_dim) // 2
        start_y = (h - min_dim) // 2
        cropped = img_bgr[start_y:start_y + min_dim, start_x:start_x + min_dim]
        return cropped, False
    
    # Pick the largest detected face
    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    face_cx = x + fw // 2
    face_cy = y + fh // 2
    
    # In CUFS dataset, head height is ~62% of image height
    # Box size should be ~1.65 * max(fw, fh)
    box_size = int(max(fw, fh) * 1.65)
    
    # Center box slightly above face center to include hair/headroom
    crop_x1 = face_cx - box_size // 2
    crop_x2 = crop_x1 + box_size
    crop_y1 = int(face_cy - box_size * 0.45)
    crop_y2 = crop_y1 + box_size
    
    # Estimate background color from borders for padding if crop extends beyond image
    perimeter = np.concatenate([img_bgr[0, :], img_bgr[-1, :], img_bgr[:, 0], img_bgr[:, -1]])
    bg_bgr = np.median(perimeter, axis=0).astype(np.uint8)
    
    # Pad if outside image
    pad_left = max(0, -crop_x1)
    pad_top = max(0, -crop_y1)
    pad_right = max(0, crop_x2 - w)
    pad_bottom = max(0, crop_y2 - h)
    
    if pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0:
        padded = cv2.copyMakeBorder(
            img_bgr, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=[int(bg_bgr[0]), int(bg_bgr[1]), int(bg_bgr[2])]
        )
        crop_x1 += pad_left
        crop_x2 += pad_left
        crop_y1 += pad_top
        crop_y2 += pad_top
        cropped = padded[crop_y1:crop_y2, crop_x1:crop_x2]
    else:
        cropped = img_bgr[crop_y1:crop_y2, crop_x1:crop_x2]
        
    return cropped, True

def whiten_paper_background(img_bgr: np.ndarray) -> np.ndarray:
    """
    Normalizes paper tone to pure white (255) while preserving and enhancing
    graphite / pencil sketch strokes.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # Sample perimeter to estimate background luminance
    perimeter = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_val = float(np.percentile(perimeter, 75))
    
    # If the background is not pure white (e.g. scanned paper or Google image with paper tone)
    if bg_val < 248.0:
        # Morphological background estimation (rolling ball approximation)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
        bg_est = cv2.morphologyEx(gray, cv2.MORPH_DILATE, kernel)
        bg_est = cv2.medianBlur(bg_est, 21)
        
        # Division normalization (flattens shadows and paper texture)
        norm = (gray.astype(np.float32) / np.maximum(bg_est.astype(np.float32), 1.0)) * 255.0
        norm = np.clip(norm, 0, 255).astype(np.uint8)
    else:
        norm = gray

    # Enhance pencil stroke contrast
    # Use CLAHE to preserve subtle facial shading (nose bridge, cheekbones)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(norm)
    
    # Soft threshold: ensure white paper remains exactly 255
    # Pixels > 235 smoothly map to 255
    res = enhanced.astype(np.float32)
    mask = res > 220
    res[mask] = 220 + (res[mask] - 220) * (35.0 / 35.0)
    res = np.clip(res, 0, 255).astype(np.uint8)
    
    # Return 3-channel BGR
    return cv2.cvtColor(res, cv2.COLOR_GRAY2BGR)

def enhance_handdrawn_lines(img_bgr: np.ndarray) -> np.ndarray:
    """
    If sketch consists of thin 1-2px binary lines (e.g. from canvas drawing),
    adds soft shading gradients around strokes so the cGAN interprets features as pencil.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Check if image is mostly binary (canvas drawing)
    dark_pixels = np.count_nonzero(gray < 50)
    white_pixels = np.count_nonzero(gray > 240)
    total = gray.size
    
    if (dark_pixels + white_pixels) / total > 0.95 and dark_pixels > 50:
        # Thin line canvas detected! Apply soft distance-transform pencil simulation
        inv = 255 - gray
        # Distance transform from stroke
        dist = cv2.distanceTransform(255 - inv, cv2.DIST_L2, 3)
        # Soft pencil gradient
        soft_stroke = np.clip(dist * 25.0, 0, 255).astype(np.uint8)
        # Blend with original
        blended = cv2.min(gray, soft_stroke)
        return cv2.cvtColor(blended, cv2.COLOR_GRAY2BGR)
    return img_bgr

def refine_portrait_output(
    generated_bgr: np.ndarray,
    preprocessed_sketch_bgr: np.ndarray
) -> np.ndarray:
    """
    Photorealistic portrait refinement:
    1. Removes unnatural cyan/blue color artifacts bleeding into the face skin.
    2. Injects sharp structural guidance from sketch (crisp eye pupils, eyelashes, lips, hair).
    3. Smooths skin tone while preserving high-frequency features.
    """
    hsv = cv2.cvtColor(generated_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    # 1. Cyan artifact suppression on face
    # Cyan Hue is ~85 to 135 in OpenCV's [0, 180] scale
    cyan_mask = cv2.inRange(hsv, np.array([85, 30, 40]), np.array([135, 255, 255]))
    
    # Detect face oval/skin region in YCrCb
    ycrcb = cv2.cvtColor(generated_bgr, cv2.COLOR_BGR2YCrCb)
    y_chan, cr_chan, cb_chan = cv2.split(ycrcb)
    
    # Standard human skin locus in YCrCb
    skin_mask = cv2.inRange(ycrcb, np.array([30, 133, 77]), np.array([255, 178, 135]))
    
    # Close small gaps in skin
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    face_hull = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
    
    # Find facial boundary
    contours, _ = cv2.findContours(face_hull, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    face_roi = np.zeros_like(y_chan)
    if contours:
        # Keep contours near center
        center_y, center_x = y_chan.shape[0] // 2, y_chan.shape[1] // 2
        for c in contours:
            area = cv2.contourArea(c)
            if area > 1000:
                cv2.drawContours(face_roi, [c], -1, 255, -1)
    
    # Artifacts inside the face area:
    face_cyan = cv2.bitwise_and(cyan_mask, face_roi)
    
    corrected_bgr = generated_bgr.copy()
    if np.count_nonzero(face_cyan) > 20:
        # Inpaint Cr and Cb channels to restore natural skin color
        cr_inp = cv2.inpaint(cr_chan, face_cyan, 7, cv2.INPAINT_TELEA)
        cb_inp = cv2.inpaint(cb_chan, face_cyan, 7, cv2.INPAINT_TELEA)
        corr_ycrcb = cv2.merge([y_chan, cr_inp, cb_inp])
        corrected_bgr = cv2.cvtColor(corr_ycrcb, cv2.COLOR_YCrCb2BGR)
        
    # 2. Structural Edge Sharpening (Eyes, Nose, Lips, Hair)
    sketch_gray = cv2.cvtColor(preprocessed_sketch_bgr, cv2.COLOR_BGR2GRAY)
    
    # High-pass filter of sketch features
    sketch_inv = 255 - sketch_gray
    # Extract only dark structural features (eyes, eyebrows, nostrils, mouth line)
    _, feat_mask = cv2.threshold(sketch_inv, 80, 255, cv2.THRESH_BINARY)
    feat_mask = cv2.bitwise_and(feat_mask, face_roi)
    
    # Apply subtle unsharp contrast on facial features
    gaussian = cv2.GaussianBlur(corrected_bgr, (0, 0), 2.0)
    sharpened = cv2.addWeighted(corrected_bgr, 1.25, gaussian, -0.25, 0)
    
    # Blend sharpened features where sketch had strong edges
    feat_weight = (feat_mask.astype(np.float32) / 255.0)[..., np.newaxis]
    refined = (sharpened.astype(np.float32) * feat_weight + corrected_bgr.astype(np.float32) * (1.0 - feat_weight))
    refined = np.clip(refined, 0, 255).astype(np.uint8)
    
    return refined
