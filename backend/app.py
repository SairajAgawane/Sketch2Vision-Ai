"""
Sketch2Vision AI - Flask Backend Server
Provides RESTful APIs for:
- Real model readiness & lazy loading (Pix2Pix + Sketch2Vision-FaceGAN)
- Sketch synthesis (Draw / Upload / CUFS Sample) + Objective Image Quality Analysis
- History management (Search, View, Delete, Regenerate, Lossless PNG Download, PDF Report)
- Live Model Monitoring & Training/Evaluation Telemetry
- CUFS Dataset Explorer (Gallery, Search, Paired Reference Images, Dataset Statistics)
"""
import os
import sys
import re
import uuid
import json
import time
import tempfile
from pathlib import Path
from typing import Optional
from flask import Flask, request, jsonify, send_file, send_from_directory, Response
from flask_cors import CORS

# Windows environment guards
sys.modules['jax'] = None
sys.modules['jaxlib'] = None
os.environ['MPLCONFIGDIR'] = tempfile.gettempdir()
os.environ['KERAS_BACKEND'] = 'tensorflow'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
from inference import Sketch2VisionInference
from preprocessing import validate_image_file, pil_to_base64, analyze_image_quality
from report_generator import generate_generation_report_pdf, compute_image_observations
from dataset import extract_base_id, pair_sketches_and_photos
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIR),
    static_url_path="/"
)
CORS(app)

# Directories (supports read-only serverless/container roots like Vercel by falling back to /tmp)
BUNDLED_GENERATED_DIR = BASE_DIR / "generated_images"
if os.environ.get("VERCEL") or (BUNDLED_GENERATED_DIR.exists() and not os.access(str(BUNDLED_GENERATED_DIR), os.W_OK)):
    GENERATED_DIR = Path(tempfile.gettempdir()) / "sketch2vision_generated"
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    _seed_hist = BUNDLED_GENERATED_DIR / "history.json"
    if _seed_hist.exists() and not (GENERATED_DIR / "history.json").exists():
        try:
            (GENERATED_DIR / "history.json").write_text(_seed_hist.read_text(encoding="utf-8"), encoding="utf-8")
        except Exception:
            pass
else:
    GENERATED_DIR = BUNDLED_GENERATED_DIR
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_FILE = GENERATED_DIR / "history.json"
TELEMETRY_FILE = GENERATED_DIR / "telemetry.json"
SAMPLES_DIR = BASE_DIR / "pix2pix-face-sketch-to-photo" / "cufs_pix2pix" / "val" / "sketches"


def _resolve_generated_file(fname: Optional[str]) -> Optional[Path]:
    """Resolves a saved PNG/JPG path from writable GENERATED_DIR or bundled read-only seed folder."""
    if not fname:
        return None
    safe_name = Path(fname).name
    for folder in (GENERATED_DIR, BUNDLED_GENERATED_DIR):
        base = folder.resolve()
        candidate = (base / safe_name).resolve()
        if str(candidate).startswith(str(base)) and candidate.exists() and candidate.is_file():
            return candidate
    return None

# Primary inference engine (loaded on startup) + lazy FaceGAN accessor
inference_engine = Sketch2VisionInference.get_instance()


def _get_facegan_engine(lazy: bool = True):
    """Returns Sketch2VisionFaceGANInference singleton with safe lazy loading support."""
    sys.path.insert(0, str(BASE_DIR))
    from inference_facegan import Sketch2VisionFaceGANInference
    return Sketch2VisionFaceGANInference.get_instance(lazy=lazy)


def load_history():
    if HISTORY_FILE.exists():
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except Exception:
            return []
    return []


def write_history(history_list):
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history_list, f, indent=2)
    except Exception as e:
        print(f"[Warning] Failed to persist history: {e}")


def save_history_entry(entry):
    history = load_history()
    history.insert(0, entry)
    history = history[:50]
    write_history(history)


def _enrich_history_item(item: dict) -> dict:
    """Adds verified image file URLs, dimensions/size stats, and action links."""
    enriched = dict(item)
    s_file = enriched.get("sketch_file")
    p_file = enriched.get("photo_file")

    s_path = _resolve_generated_file(s_file)
    p_path = _resolve_generated_file(p_file)

    s_exists = bool(s_path and s_path.exists())
    p_exists = bool(p_path and p_path.exists())

    if s_exists:
        enriched["sketch_url"] = f"/api/images/{s_file}"
    elif enriched.get("sketch_preview"):
        enriched["sketch_url"] = enriched["sketch_preview"]

    if p_exists:
        enriched["photo_url"] = f"/api/images/{p_file}"
    elif enriched.get("photo_preview"):
        enriched["photo_url"] = enriched["photo_preview"]

    # Backfill objective quality analysis cleanly from saved files if absent on legacy items
    qa = enriched.get("quality_analysis") or {}
    if not qa.get("generated_portrait") and p_exists:
        try:
            with Image.open(p_path) as pim:
                qa["generated_portrait"] = analyze_image_quality(
                    pim, str(p_path), p_path.suffix.lstrip(".").upper() or "PNG"
                )
        except Exception:
            pass
    if not qa.get("input_sketch") and s_exists:
        try:
            with Image.open(s_path) as sim:
                qa["input_sketch"] = analyze_image_quality(
                    sim, str(s_path), s_path.suffix.lstrip(".").upper() or "PNG"
                )
        except Exception:
            pass
    if qa:
        qa.setdefault("disclaimer", "Sharpness, blur status, brightness, and contrast are objective pixel-level statistics, not AI identity accuracy.")
        enriched["quality_analysis"] = qa

    enriched["status"] = enriched.get("status") or ("Success" if p_exists or enriched.get("photo_preview") else "Missing File")
    enriched["resolution"] = enriched.get("resolution") or "256x256"
    enriched["output_format"] = "PNG" if (p_file and str(p_file).lower().endswith(".png")) else "JPEG"
    enriched["can_regenerate"] = s_exists
    enriched["technical_observations"] = compute_image_observations(enriched, qa)
    enriched["download_url"] = f"/api/download/{enriched.get('id')}"
    enriched["sketch_download_url"] = f"/api/download/{enriched.get('id')}?type=sketch"
    enriched["report_url"] = f"/api/report/{enriched.get('id')}"
    return enriched


def _load_telemetry() -> dict:
    if TELEMETRY_FILE.exists():
        try:
            with open(TELEMETRY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
    return {"failed_generations": 0, "failure_events": []}


def _record_failed_generation(reason: str):
    data = _load_telemetry()
    data["failed_generations"] = int(data.get("failed_generations", 0)) + 1
    events = data.get("failure_events", [])
    if not isinstance(events, list):
        events = []
    events.insert(0, {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "reason": str(reason)[:240]})
    data["failure_events"] = events[:30]
    try:
        with open(TELEMETRY_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass


def _get_checkpoint_inventory() -> list:
    """Inspects actual .keras model checkpoints present on disk."""
    candidates = [
        ("Pix2Pix CUFS Generator (100 Epochs)", BASE_DIR / "pix2pix-face-sketch-to-photo" / "models" / "pix2pix_generator_cufs.keras", "4-Level U-Net"),
        ("Pix2Pix Best Checkpoint (Epoch 69)", BASE_DIR / "models" / "checkpoints" / "pix2pix_generator_best.keras", "4-Level U-Net"),
        ("Sketch2Vision-FaceGAN v2 Sharp (10+6 Epochs)", BASE_DIR / "models" / "checkpoints_facegan" / "facegan_generator_v2_sharp.keras", "6-Level Res-UNet"),
        ("Sketch2Vision-FaceGAN Best (10 Epochs)", BASE_DIR / "models" / "checkpoints_facegan" / "facegan_generator_best.keras", "6-Level Res-UNet")
    ]
    inv = []
    for label, p, arch in candidates:
        exists = p.exists()
        inv.append({
            "name": label,
            "filename": p.name,
            "path": str(p.relative_to(BASE_DIR)).replace("\\", "/"),
            "architecture": arch,
            "available": exists,
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2) if exists else 0.0
        })
    return inv


def _compute_runtime_latency_stats() -> dict:
    """Computes genuine latency telemetry from logged generations in history.json."""
    hist = load_history()
    latencies = [float(item["generation_time_ms"]) for item in hist if isinstance(item.get("generation_time_ms"), (int, float))]
    if not latencies:
        return {"total_generations": len(hist), "avg_latency_ms": None, "last_latency_ms": None}
    return {
        "total_generations": len(hist),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1),
        "last_latency_ms": round(latencies[0], 1)
    }


def _execute_generation(image_input, source_type: str, chosen_model: str, style_mode: str, skin_smoothing: float, landmark_clarity: float):
    """Shared generation helper used by /api/generate and /api/regenerate/<id>."""
    if chosen_model == "facegan":
        active_engine = _get_facegan_engine(lazy=True)
        if not active_engine.ensure_loaded():
            err = active_engine.get_last_error() or "Sketch2Vision-FaceGAN model weights failed to load."
            return None, (jsonify({"error": err, "model_id": "facegan"}), 503)
    else:
        active_engine = inference_engine
        if not active_engine.ensure_loaded():
            err = active_engine.get_last_error() or "Pix2Pix Generator weights failed to load."
            return None, (jsonify({"error": err, "model_id": "pix2pix"}), 503)

    res = active_engine.generate(
        image_input,
        save_output_dir=str(GENERATED_DIR),
        auto_align=False,
        style_mode=style_mode,
        skin_smoothing=skin_smoothing,
        landmark_clarity=landmark_clarity
    )

    image_id = str(uuid.uuid4())[:8]
    sketch_saved = res["saved_files"].get("sketch_filename")
    photo_saved = res["saved_files"].get("photo_filename")

    final_sketch_name = f"{image_id}_sketch.png"
    final_photo_name = f"{image_id}_generated.png"

    if sketch_saved and (GENERATED_DIR / sketch_saved).exists():
        os.replace(GENERATED_DIR / sketch_saved, GENERATED_DIR / final_sketch_name)
    if photo_saved and (GENERATED_DIR / photo_saved).exists():
        os.replace(GENERATED_DIR / photo_saved, GENERATED_DIR / final_photo_name)

    # Refresh exact byte sizes after rename
    s_path_final = GENERATED_DIR / final_sketch_name
    p_path_final = GENERATED_DIR / final_photo_name
    qa = res.get("quality_analysis") or {}
    if s_path_final.exists() and qa.get("input_sketch"):
        sz = os.path.getsize(s_path_final)
        qa["input_sketch"]["file_size_bytes"] = sz
        qa["input_sketch"]["file_size_kb"] = round(sz / 1024.0, 2)
    if p_path_final.exists() and qa.get("generated_portrait"):
        sz = os.path.getsize(p_path_final)
        qa["generated_portrait"]["file_size_bytes"] = sz
        qa["generated_portrait"]["file_size_kb"] = round(sz / 1024.0, 2)

    history_entry = {
        "id": image_id,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "Success",
        "source_type": source_type,
        "model_id": res.get("model_id", chosen_model),
        "model_used": res.get("model_name"),
        "architecture": res.get("architecture"),
        "checkpoint": res.get("checkpoint"),
        "resolution": res.get("resolution", "256x256"),
        "output_format": "PNG",
        "style_mode": style_mode,
        "generation_time_ms": res["generation_time_ms"],
        "total_time_ms": res["total_time_ms"],
        "preprocessing_details": res.get("preprocessing_details"),
        "postprocessing_details": res.get("postprocessing_details"),
        "quality_analysis": qa,
        "limitations": res.get("limitations"),
        "sketch_file": final_sketch_name,
        "photo_file": final_photo_name,
        "sketch_preview": res["sketch_preview_base64"],
        "photo_preview": res["photo_result_base64"]
    }
    save_history_entry(history_entry)

    payload = {
        "status": "success",
        "image_id": image_id,
        "timestamp": history_entry["timestamp"],
        "source_type": source_type,
        "model_id": history_entry["model_id"],
        "model_used": res.get("model_name"),
        "architecture": res.get("architecture"),
        "resolution": res.get("resolution", "256x256"),
        "output_format": "PNG",
        "generation_time_ms": res["generation_time_ms"],
        "total_time_ms": res["total_time_ms"],
        "preprocessing_details": res.get("preprocessing_details"),
        "postprocessing_details": res.get("postprocessing_details"),
        "quality_analysis": qa,
        "limitations": res.get("limitations"),
        "sketch_preview": res["sketch_preview_base64"],
        "photo_preview": res["photo_result_base64"],
        "sketch_url": f"/api/images/{final_sketch_name}",
        "photo_url": f"/api/images/{final_photo_name}",
        "download_url": f"/api/download/{image_id}",
        "sketch_download_url": f"/api/download/{image_id}?type=sketch",
        "report_url": f"/api/report/{image_id}"
    }
    return payload, None


# -------------------------------------------------------------
# Frontend Routes
# -------------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/<path:path>")
def static_proxy(path):
    if (FRONTEND_DIR / path).exists() and (FRONTEND_DIR / path).is_file():
        return send_from_directory(app.static_folder, path)
    return send_from_directory(app.static_folder, "index.html")


# -------------------------------------------------------------
# API Endpoints
# -------------------------------------------------------------
@app.route("/api/health", methods=["GET"])
def health_check():
    """Health and genuine model readiness endpoint (does not fabricate state)."""
    p2p_info = inference_engine.get_model_info()
    try:
        fg_engine = _get_facegan_engine(lazy=True)
        fg_info = fg_engine.get_model_info()
    except Exception as e:
        fg_info = {"id": "facegan", "loaded": False, "checkpoint_exists": False, "last_error": str(e)}

    any_available = p2p_info["loaded"] or fg_info.get("checkpoint_exists", False)
    return jsonify({
        "status": "online",
        "app_name": "Sketch2Vision AI",
        "version": "2.2.0",
        "model_status": "ready" if p2p_info["loaded"] else ("standby" if any_available else "missing_weights"),
        "active_ai_model": f"Pix2Pix U-Net ({p2p_info.get('checkpoint_name')})" if p2p_info["loaded"] else "Unavailable",
        "default_model_id": "pix2pix" if p2p_info["loaded"] else None,
        "facegan_available": fg_info.get("checkpoint_exists", False),
        "facegan_loaded": fg_info.get("loaded", False),
        "model_info": p2p_info,
        "facegan_info": fg_info,
        "runtime_stats": _compute_runtime_latency_stats()
    })


@app.route("/api/models", methods=["GET"])
def get_available_models():
    """Lists genuinely available trained model architectures and current load state."""
    p2p_info = inference_engine.get_model_info()
    try:
        fg_info = _get_facegan_engine(lazy=True).get_model_info()
    except Exception as e:
        fg_info = {"loaded": False, "checkpoint_exists": False, "last_error": str(e)}

    fg_status = "ready" if fg_info.get("loaded") else ("available_lazy" if fg_info.get("checkpoint_exists") else "missing_weights")

    return jsonify({
        "models": [
            {
                "id": "pix2pix",
                "name": "Pix2Pix cGAN (4-Level U-Net • CUFS 100 Epochs)",
                "architecture": p2p_info.get("architecture"),
                "checkpoint": p2p_info.get("checkpoint_name"),
                "checkpoint_path": p2p_info.get("model_path"),
                "input_dimensions": p2p_info.get("input_resolution"),
                "parameters": p2p_info.get("parameters"),
                "loaded": p2p_info.get("loaded"),
                "status": "ready" if p2p_info["loaded"] else "missing_weights",
                "is_default": True
            },
            {
                "id": "facegan",
                "name": "Sketch2Vision-FaceGAN (6-Level Res-UNet • 10+6 Epochs)",
                "architecture": fg_info.get("architecture"),
                "checkpoint": fg_info.get("checkpoint_name"),
                "checkpoint_path": fg_info.get("model_path"),
                "input_dimensions": fg_info.get("input_resolution", "256x256x3"),
                "parameters": fg_info.get("parameters"),
                "loaded": fg_info.get("loaded", False),
                "status": fg_status,
                "is_default": False
            }
        ],
        "active_model": "pix2pix" if p2p_info["loaded"] else None
    })


@app.route("/api/samples", methods=["GET"])
def get_sample_sketches():
    """Returns CUFS validation sample sketches with optional ?q= identity filter."""
    q = (request.args.get("q") or "").strip().lower()
    samples = []
    candidate_dirs = [
        SAMPLES_DIR,
        BASE_DIR / "dataset" / "sketches",
        BASE_DIR / "pix2pix-face-sketch-to-photo" / "sketches"
    ]
    found_dir = None
    for d in candidate_dirs:
        if d.exists() and len(list(d.glob("*.jpg"))) > 0:
            found_dir = d
            break

    if found_dir:
        files = sorted(list(found_dir.glob("*.jpg")) + list(found_dir.glob("*.png")))
        for f in files:
            if q and q not in f.stem.lower() and q not in f.name.lower():
                continue
            try:
                with Image.open(f) as raw_img:
                    w, h = raw_img.size
                    img = raw_img.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS)
                b64 = pil_to_base64(img, format="PNG")
                samples.append({
                    "id": f.stem,
                    "identity": extract_base_id(f.name),
                    "filename": f.name,
                    "dimensions": f"{w}x{h}",
                    "preview": b64
                })
            except Exception:
                continue
            if len(samples) >= 36:
                break

    return jsonify({"count": len(samples), "samples": samples})


@app.route("/api/images/<path:filename>", methods=["GET"])
def serve_generated_image(filename):
    """Serves actual saved sketch or generated portrait directly from generated_images/."""
    target = _resolve_generated_file(filename)
    if not target:
        return jsonify({"error": "Image file not found."}), 404
    mime = "image/png" if target.suffix.lower() == ".png" else "image/jpeg"
    return send_file(str(target), mimetype=mime)


@app.route("/api/generate", methods=["POST"])
def generate_photo():
    """Main GAN synthesis endpoint supporting upload, canvas Data URI, and CUFS sample ID."""
    try:
        image_input = None
        source_type = "upload"

        if request.content_type and "multipart/form-data" in request.content_type:
            if "sketch_file" in request.files:
                file = request.files["sketch_file"]
                if file and file.filename != "":
                    if not validate_image_file(file.filename):
                        _record_failed_generation(f"Unsupported upload format: {file.filename}")
                        return jsonify({"error": "Unsupported file format. Please upload PNG, JPG, JPEG, or WEBP."}), 400
                    image_input = file.read()
                    source_type = "file_upload"

        if image_input is None and request.is_json:
            data = request.get_json(silent=True) or {}
            if "image" in data and data["image"]:
                image_input = data["image"]
                source_type = "canvas_draw"
            elif "sample_id" in data and data["sample_id"]:
                sample_id = data["sample_id"]
                found_path = _resolve_sample_path(sample_id)
                if found_path:
                    image_input = str(found_path)
                    source_type = "sample_dataset"
                else:
                    _record_failed_generation(f"Sample sketch not found: {sample_id}")
                    return jsonify({"error": f"Sample sketch '{sample_id}' not found."}), 404

        if image_input is None:
            _record_failed_generation("No valid sketch input provided")
            return jsonify({"error": "No valid sketch provided. Draw a sketch, upload PNG/JPG, or choose a CUFS sample."}), 400

        style_mode = "classic_id"
        skin_smoothing = 0.0
        landmark_clarity = 0.0
        chosen_model = "pix2pix"

        if request.is_json:
            j = request.get_json(silent=True) or {}
            chosen_model = j.get("model", chosen_model)
            style_mode = j.get("style_mode", style_mode)
            try:
                skin_smoothing = float(j.get("skin_smoothing", skin_smoothing))
                landmark_clarity = float(j.get("landmark_clarity", landmark_clarity))
            except (ValueError, TypeError):
                pass
        elif request.content_type and "multipart/form-data" in request.content_type:
            chosen_model = request.form.get("model", chosen_model)
            style_mode = request.form.get("style_mode", style_mode)
            try:
                skin_smoothing = float(request.form.get("skin_smoothing", skin_smoothing))
                landmark_clarity = float(request.form.get("landmark_clarity", landmark_clarity))
            except (ValueError, TypeError):
                pass

        payload, err_resp = _execute_generation(
            image_input, source_type, chosen_model, style_mode, skin_smoothing, landmark_clarity
        )
        if err_resp is not None:
            _record_failed_generation("Model weights unavailable or failed to load")
            return err_resp
        return jsonify(payload)

    except ValueError as ve:
        _record_failed_generation(str(ve))
        return jsonify({"error": str(ve)}), 400
    except Exception as e:
        import traceback
        traceback.print_exc()
        _record_failed_generation(str(e))
        return jsonify({"error": f"Generation failed: {str(e)}"}), 500


@app.route("/api/history", methods=["GET"])
def get_history():
    """Returns enriched generation history with optional ?q=search and ?date=YYYY-MM-DD filters."""
    history = load_history()
    q = (request.args.get("q") or "").strip().lower()
    date_filter = (request.args.get("date") or "").strip()

    filtered = []
    for item in history:
        if date_filter and not str(item.get("timestamp", "")).startswith(date_filter):
            continue
        if q:
            haystack = " ".join([
                str(item.get("id", "")),
                str(item.get("model_used", "")),
                str(item.get("source_type", "")),
                str(item.get("timestamp", "")),
                str(item.get("style_mode", ""))
            ]).lower()
            if q not in haystack:
                continue
        filtered.append(_enrich_history_item(item))

    if request.args.get("summary") == "true":
        return jsonify([{k: v for k, v in x.items() if not k.endswith("_preview")} for x in filtered])
    return jsonify(filtered)


@app.route("/api/history/<image_id>", methods=["DELETE"])
def delete_history_entry(image_id):
    """Deletes a specific generation record and its saved files from disk."""
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", image_id)
    history = load_history()
    target = next((item for item in history if item.get("id") == safe_id), None)
    if target is None:
        return jsonify({"error": f"Generation record '{safe_id}' not found."}), 404

    for key in ("sketch_file", "photo_file"):
        fname = target.get(key)
        if fname:
            fpath = (GENERATED_DIR / Path(fname).name).resolve()
            if str(fpath).startswith(str(GENERATED_DIR.resolve())) and fpath.exists():
                try:
                    os.remove(fpath)
                except Exception as exc:
                    print(f"[History Delete] Could not remove {fpath}: {exc}")

    remaining = [item for item in history if item.get("id") != safe_id]
    write_history(remaining)
    return jsonify({"status": "deleted", "id": safe_id, "remaining_count": len(remaining)})


@app.route("/api/regenerate/<image_id>", methods=["POST"])
def regenerate_from_history(image_id):
    """Regenerates a portrait from the exact saved input sketch of an existing history record."""
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", image_id)
    history = load_history()
    record = next((item for item in history if item.get("id") == safe_id), None)
    if record is None:
        return jsonify({"error": f"History record '{safe_id}' not found."}), 404

    sketch_file = record.get("sketch_file")
    sketch_path = _resolve_generated_file(sketch_file)
    if not sketch_path:
        return jsonify({"error": f"Original input sketch file for '{safe_id}' is missing on disk."}), 404

    data = request.get_json(silent=True) or {}
    chosen_model = data.get("model") or record.get("model_id") or ("facegan" if "FaceGAN" in str(record.get("model_used")) else "pix2pix")
    style_mode = data.get("style_mode") or record.get("style_mode") or "classic_id"
    try:
        skin_smoothing = float(data.get("skin_smoothing", 0.0))
    except (ValueError, TypeError):
        skin_smoothing = 0.0

    try:
        payload, err_resp = _execute_generation(
            str(sketch_path), f"regenerate:{safe_id}", chosen_model, style_mode, skin_smoothing, 0.0
        )
        if err_resp is not None:
            return err_resp
        return jsonify(payload)
    except Exception as e:
        return jsonify({"error": f"Regeneration failed: {str(e)}"}), 500


@app.route("/api/download/<image_id>", methods=["GET"])
def download_image(image_id):
    """Downloads the generated realistic portrait (PNG) or input sketch (PNG)."""
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", image_id)
    img_type = request.args.get("type", "generated").lower()

    if img_type == "sketch":
        candidates = [
            (f"{safe_id}_sketch.png", "image/png", f"sketch2vision_{safe_id}_sketch.png"),
            (f"{safe_id}_sketch.jpg", "image/jpeg", f"sketch2vision_{safe_id}_sketch.jpg")
        ]
    else:
        candidates = [
            (f"{safe_id}_generated.png", "image/png", f"sketch2vision_{safe_id}_portrait.png"),
            (f"{safe_id}_generated.jpg", "image/jpeg", f"sketch2vision_{safe_id}_portrait.jpg")
        ]

    for fname, mime, out_name in candidates:
        file_path = _resolve_generated_file(fname)
        if file_path:
            return send_file(str(file_path), mimetype=mime, as_attachment=True, download_name=out_name)

    return jsonify({"error": f"Image for ID '{safe_id}' not found."}), 404


@app.route("/api/report/<image_id>", methods=["GET"])
def download_generation_report(image_id):
    """Generates and downloads an academic PDF report for a specific generation record."""
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", image_id)
    history = load_history()
    record = next((item for item in history if item.get("id") == safe_id), None)
    if record is None:
        return jsonify({"error": f"Generation record '{safe_id}' not found in history."}), 404

    try:
        pdf_bytes = generate_generation_report_pdf(record, GENERATED_DIR)
        return Response(
            pdf_bytes,
            mimetype="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="sketch2vision_report_{safe_id}.pdf"'
            }
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Failed to generate PDF report: {str(e)}"}), 500


# -------------------------------------------------------------
# CUFS Dataset Explorer Endpoints (Real Disk Files Only)
# -------------------------------------------------------------
DATASET_SPLITS = {
    "raw_cufs": (
        BASE_DIR / "pix2pix-face-sketch-to-photo" / "sketches",
        BASE_DIR / "pix2pix-face-sketch-to-photo" / "photos",
        "CUFS Raw Paired Dataset"
    ),
    "cufs_train": (
        BASE_DIR / "pix2pix-face-sketch-to-photo" / "cufs_pix2pix" / "train" / "sketches",
        BASE_DIR / "pix2pix-face-sketch-to-photo" / "cufs_pix2pix" / "train" / "photos",
        "Pix2Pix Training Split"
    ),
    "cufs_val": (
        BASE_DIR / "pix2pix-face-sketch-to-photo" / "cufs_pix2pix" / "val" / "sketches",
        BASE_DIR / "pix2pix-face-sketch-to-photo" / "cufs_pix2pix" / "val" / "photos",
        "Pix2Pix Validation Split"
    ),
    "facegan_train": (
        BASE_DIR / "dataset_facegan" / "train" / "sketches",
        BASE_DIR / "dataset_facegan" / "train" / "photos",
        "FaceGAN Training Split"
    ),
    "facegan_val": (
        BASE_DIR / "dataset_facegan" / "val" / "sketches",
        BASE_DIR / "dataset_facegan" / "val" / "photos",
        "FaceGAN Validation Split"
    ),
    "facegan_test": (
        BASE_DIR / "dataset_facegan" / "test" / "sketches",
        BASE_DIR / "dataset_facegan" / "test" / "photos",
        "FaceGAN Unseen Test Split"
    )
}


def _resolve_sample_path(sample_id: str) -> Path:
    """Finds a CUFS sketch file across known dataset folders safely."""
    safe_stem = Path(sample_id).name
    for split_key in ("cufs_val", "raw_cufs", "facegan_test", "facegan_val", "cufs_train"):
        s_dir, _, _ = DATASET_SPLITS[split_key]
        if not s_dir.exists():
            continue
        for ext in ["", ".jpg", "-sz1.jpg", "_sketch.jpg", ".png"]:
            candidate = s_dir / f"{safe_stem}{ext}"
            if candidate.exists() and candidate.is_file():
                return candidate
    return None


@app.route("/api/dataset/samples", methods=["GET"])
def explore_dataset_samples():
    """Lists real dataset statistics, paired sketches, and matched reference photos."""
    split = (request.args.get("split") or "raw_cufs").strip()
    if split not in DATASET_SPLITS:
        split = "raw_cufs"
    q = (request.args.get("q") or "").strip().lower()

    # Exact counts across all splits on disk
    stats = {}
    for k, (sd, pd, label) in DATASET_SPLITS.items():
        s_count = len(list(sd.glob("*.jpg")) + list(sd.glob("*.png"))) if sd.exists() else 0
        p_count = len(list(pd.glob("*.jpg")) + list(pd.glob("*.png"))) if pd.exists() else 0
        pairs = pair_sketches_and_photos(str(sd), str(pd)) if sd.exists() and pd.exists() else []
        stats[k] = {
            "label": label,
            "sketches": s_count,
            "photos": p_count,
            "paired": len(pairs)
        }

    s_dir, p_dir, split_label = DATASET_SPLITS[split]
    items = []
    if s_dir.exists():
        # Map photos cleanly by identity base ID
        photo_map = {}
        if p_dir.exists():
            for pf in list(p_dir.glob("*.jpg")) + list(p_dir.glob("*.png")):
                photo_map[extract_base_id(pf.name)] = pf

        sketch_files = sorted(list(s_dir.glob("*.jpg")) + list(s_dir.glob("*.png")))
        for sf in sketch_files:
            uid = extract_base_id(sf.name)
            if q and (q not in uid and q not in sf.name.lower()):
                continue
            matched_photo = photo_map.get(uid)
            s_dims = "--"
            p_dims = None
            try:
                with Image.open(sf) as im:
                    s_dims = f"{im.width}x{im.height}"
            except Exception:
                pass
            if matched_photo:
                try:
                    with Image.open(matched_photo) as pim:
                        p_dims = f"{pim.width}x{pim.height}"
                except Exception:
                    pass
            items.append({
                "id": sf.stem,
                "identity": uid,
                "split": split,
                "split_label": split_label,
                "sketch_filename": sf.name,
                "photo_filename": matched_photo.name if matched_photo else None,
                "sketch_dimensions": s_dims,
                "photo_dimensions": p_dims,
                "has_paired_photo": matched_photo is not None,
                "sketch_url": f"/api/dataset/image/{split}/sketch/{sf.name}",
                "photo_url": f"/api/dataset/image/{split}/photo/{matched_photo.name}" if matched_photo else None
            })

    return jsonify({
        "split": split,
        "split_label": split_label,
        "total_matched": len(items),
        "stats": stats,
        "samples": items
    })


@app.route("/api/dataset/image/<split>/<kind>/<filename>", methods=["GET"])
def serve_dataset_image(split, kind, filename):
    """Serves an actual dataset sketch or paired photo from disk."""
    if split not in DATASET_SPLITS or kind not in ("sketch", "photo"):
        return jsonify({"error": "Invalid dataset split or image type."}), 400
    s_dir, p_dir, _ = DATASET_SPLITS[split]
    base_folder = (s_dir if kind == "sketch" else p_dir).resolve()
    target = (base_folder / Path(filename).name).resolve()
    if not str(target).startswith(str(base_folder)) or not target.exists():
        return jsonify({"error": "Dataset image not found."}), 404
    mime = "image/png" if target.suffix.lower() == ".png" else "image/jpeg"
    return send_file(str(target), mimetype=mime)


# -------------------------------------------------------------
# Training & Evaluation Dashboard Endpoints (Authentic Data Only)
# -------------------------------------------------------------
@app.route("/api/training/history", methods=["GET"])
def get_training_history():
    """Returns genuine training history, live model status, checkpoint inventory, and real inference latency."""
    p2p_info = inference_engine.get_model_info()
    try:
        fg_info = _get_facegan_engine(lazy=True).get_model_info()
    except Exception as e:
        fg_info = {"id": "facegan", "loaded": False, "checkpoint_exists": False, "last_error": str(e)}

    facegan_hist_file = BASE_DIR / "models" / "checkpoints_facegan" / "training_history.json"
    facegan_v2_hist_file = BASE_DIR / "models" / "checkpoints_facegan" / "training_history_v2.json"

    history_data = []
    if facegan_hist_file.exists():
        try:
            with open(facegan_hist_file, "r", encoding="utf-8") as f:
                history_data = json.load(f)
        except Exception:
            history_data = []

    v2_history_data = []
    if facegan_v2_hist_file.exists():
        try:
            with open(facegan_v2_hist_file, "r", encoding="utf-8") as f:
                v2_history_data = json.load(f)
        except Exception:
            v2_history_data = []

    return jsonify({
        "status": "success" if history_data else "no_history",
        "active_default_model": p2p_info.get("checkpoint_name"),
        "monitoring": {
            "pix2pix": p2p_info,
            "facegan": fg_info,
            "runtime_latency": _compute_runtime_latency_stats()
        },
        "pix2pix_config": {
            "generator": "4-Level U-Net (64->128->256->512, Skip Connections, Tanh)",
            "discriminator": "70x70 PatchGAN ([256,256,6] -> [30,30,1])",
            "optimizer": "Adam (lr=0.0002, beta_1=0.5)",
            "losses": "Adversarial BCE + 100 * L1 MAE",
            "training_epochs": "100 epochs in CUFS_Pix2Pix.ipynb (best saved at Epoch 69; per-epoch JSON not exported)",
            "parameters": p2p_info.get("parameters")
        },
        "facegan_config": {
            "generator": "6-Level U-Net + 4x4 Residual Bottleneck (33.97M params)",
            "discriminator": "70x70 PatchGAN (2.77M params)",
            "optimizer": "Adam (lr=0.0002 Stage 1 / 0.0001 Stage 2, beta_1=0.5)",
            "losses": "Adversarial BCE + L1 + Sobel Edge (+ Laplacian in v2)",
            "training_status": f"{len(history_data)} Base Epochs + {len(v2_history_data)} v2 Fine-Tune Epochs logged"
        },
        "checkpoints": _get_checkpoint_inventory(),
        "total_epochs": len(history_data),
        "history": history_data,
        "v2_history": v2_history_data
    })


@app.route("/api/training/previews", methods=["GET"])
def get_training_previews():
    """Returns genuine epoch validation triplets from facegan_training_outputs/ or outputs_pix2pix/."""
    previews_dir = BASE_DIR / "facegan_training_outputs"
    pix_dir = BASE_DIR / "pix2pix-face-sketch-to-photo" / "outputs_pix2pix"

    previews = []
    if previews_dir.exists():
        for f in sorted(list(previews_dir.glob("epoch_*.png"))):
            match = re.search(r"epoch_(\d+)", f.name)
            epoch_num = int(match.group(1)) if match else 0
            previews.append({
                "source": "facegan",
                "epoch": epoch_num,
                "filename": f.name,
                "url": f"/api/training/preview/{f.name}"
            })
    elif pix_dir.exists():
        for f in sorted(list(pix_dir.glob("epoch_*.png"))):
            match = re.search(r"epoch_(\d+)", f.name)
            epoch_num = int(match.group(1)) if match else 0
            previews.append({
                "source": "pix2pix",
                "epoch": epoch_num,
                "filename": f.name,
                "url": f"/api/training/preview/{f.name}"
            })

    return jsonify({"count": len(previews), "previews": previews})


@app.route("/api/training/preview/<filename>", methods=["GET"])
def serve_training_preview(filename):
    """Serves validation triplet image file safely."""
    safe_name = Path(filename).name
    for candidate_dir in [BASE_DIR / "facegan_training_outputs", BASE_DIR / "pix2pix-face-sketch-to-photo" / "outputs_pix2pix"]:
        file_path = candidate_dir / safe_name
        if file_path.exists() and file_path.is_file():
            return send_file(str(file_path), mimetype="image/png")
    return jsonify({"error": "Preview image not found"}), 404


@app.route("/api/evaluation", methods=["GET"])
def get_evaluation_metrics():
    """Returns real evaluation metrics only if calculated on disk; never fabricates FID or missing scores."""
    eval_file = BASE_DIR / "facegan_evaluation_results" / "evaluation_summary.json"
    if eval_file.exists():
        try:
            with open(eval_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            return jsonify({
                "status": "success",
                "fid_implemented": False,
                "fid_note": "FID is not implemented in evaluate_facegan.py; run clean-fid or InceptionV3 feature evaluation on paired test split if needed.",
                "evaluation": data
            })
        except Exception as e:
            return jsonify({"error": f"Failed to read evaluation metrics: {e}"}), 500
    return jsonify({
        "status": "unavailable",
        "message": "Evaluation metrics have not been calculated yet. Run 'python evaluate_facegan.py' against dataset_facegan/test to compute real PSNR, SSIM, Landmark NME, and Edge Correlation.",
        "fid_implemented": False
    })


@app.route("/api/analytics", methods=["GET"])
def get_analytics_summary():
    """Returns real platform analytics strictly computed from disk history, telemetry, datasets, and loaded models."""
    raw_history = load_history()
    telemetry = _load_telemetry()
    enriched = [_enrich_history_item(item) for item in raw_history]

    successful = [x for x in enriched if x.get("status") == "Success"]
    missing_or_err = [x for x in enriched if x.get("status") != "Success"]
    recorded_failures = int(telemetry.get("failed_generations", 0))
    total_failed = recorded_failures + len(missing_or_err)
    total_attempts = len(successful) + total_failed

    latencies = [float(x["generation_time_ms"]) for x in successful if isinstance(x.get("generation_time_ms"), (int, float))]
    avg_ms = round(sum(latencies) / len(latencies), 1) if latencies else None
    min_ms = round(min(latencies), 1) if latencies else None
    max_ms = round(max(latencies), 1) if latencies else None

    by_model = {}
    by_source = {}
    for x in successful:
        mk = x.get("model_id") or ("facegan" if "FaceGAN" in str(x.get("model_used")) else "pix2pix")
        by_model[mk] = by_model.get(mk, 0) + 1
        src = str(x.get("source_type") or "upload").split(":")[0]
        by_source[src] = by_source.get(src, 0) + 1

    # Oldest -> newest series (up to 30 recent runs) for real charts
    chronological = list(reversed(successful[:30]))
    latency_series = [
        {
            "id": x.get("id"),
            "timestamp": x.get("timestamp"),
            "generation_time_ms": float(x.get("generation_time_ms", 0)),
            "model_id": x.get("model_id") or ("facegan" if "FaceGAN" in str(x.get("model_used")) else "pix2pix"),
            "source_type": x.get("source_type") or "upload"
        }
        for x in chronological
        if isinstance(x.get("generation_time_ms"), (int, float))
    ]

    quality_series = []
    for x in chronological:
        qa = x.get("quality_analysis") or {}
        sk_q = qa.get("input_sketch") or {}
        ph_q = qa.get("generated_portrait") or {}
        if ph_q:
            quality_series.append({
                "id": x.get("id"),
                "timestamp": x.get("timestamp"),
                "input_sharpness": float(sk_q.get("sharpness_laplacian", 0)) if sk_q else 0.0,
                "output_sharpness": float(ph_q.get("sharpness_laplacian", 0)),
                "output_brightness_pct": float(ph_q.get("brightness_pct", 0)),
                "output_contrast": float(ph_q.get("contrast_std", 0))
            })

    # Real disk dataset summary across splits
    dataset_splits = {}
    total_raw_sketches = 0
    total_paired_cufs = 0
    for k, (sd, pd, label) in DATASET_SPLITS.items():
        sc = len(list(sd.glob("*.jpg")) + list(sd.glob("*.png"))) if sd.exists() else 0
        pc = len(list(pd.glob("*.jpg")) + list(pd.glob("*.png"))) if pd.exists() else 0
        pairs = pair_sketches_and_photos(str(sd), str(pd)) if sd.exists() and pd.exists() else []
        dataset_splits[k] = {"label": label, "sketches": sc, "photos": pc, "paired": len(pairs)}
        if k == "raw_cufs":
            total_raw_sketches = sc
            total_paired_cufs = len(pairs)

    p2p_info = inference_engine.get_model_info()
    try:
        fg_info = _get_facegan_engine(lazy=True).get_model_info()
    except Exception as e:
        fg_info = {"loaded": False, "checkpoint_exists": False, "last_error": str(e)}

    return jsonify({
        "status": "success",
        "totals": {
            "total_generations": len(enriched),
            "total_attempts": total_attempts,
            "successful_generations": len(successful),
            "failed_generations": total_failed,
            "success_rate_pct": round((len(successful) / total_attempts) * 100.0, 1) if total_attempts > 0 else None,
            "avg_processing_ms": avg_ms,
            "min_processing_ms": min_ms,
            "max_processing_ms": max_ms,
            "raw_cufs_sketches": total_raw_sketches,
            "raw_cufs_paired": total_paired_cufs
        },
        "by_model": by_model,
        "by_source": by_source,
        "latency_series": latency_series,
        "quality_series": quality_series,
        "failure_events": telemetry.get("failure_events", [])[:10],
        "dataset_splits": dataset_splits,
        "models": {
            "pix2pix": p2p_info,
            "facegan": fg_info
        }
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"[Sketch2Vision AI] Starting Flask server on http://0.0.0.0:{port} ...")
    app.run(host="0.0.0.0", port=port, debug=False)
