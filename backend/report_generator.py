"""
Sketch2Vision AI - Academic Per-Generation PDF Report Generator
Generates clean, white-background academic PDF reports with purple and blue accents,
embedding the actual input sketch, generated portrait, and real image quality statistics.
"""
import io
import time
from pathlib import Path
from typing import Dict, Any, Optional
from PIL import Image

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
)

from preprocessing import analyze_image_quality

C_BLUE_DARK = colors.HexColor("#1E3A8A")
C_BLUE      = colors.HexColor("#2563EB")
C_PURPLE    = colors.HexColor("#7C3AED")
C_PURP_SOFT = colors.HexColor("#F5F3FF")
C_TEXT      = colors.HexColor("#0F172A")
C_MUTED     = colors.HexColor("#475569")
C_BORDER    = colors.HexColor("#CBD5E1")
C_ROW_ALT   = colors.HexColor("#F8FAFC")
C_WARN_BG   = colors.HexColor("#FFFBEB")
C_WARN_BDR  = colors.HexColor("#D97706")


def _build_styles():
    ss = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle", parent=ss["Title"],
            fontName="Helvetica-Bold", fontSize=18, leading=21,
            textColor=C_BLUE_DARK, alignment=TA_LEFT, spaceAfter=1
        ),
        "subtitle": ParagraphStyle(
            "ReportSub", parent=ss["Normal"],
            fontName="Helvetica-Bold", fontSize=10.0, leading=13,
            textColor=C_PURPLE, alignment=TA_LEFT, spaceAfter=5
        ),
        "h2": ParagraphStyle(
            "ReportH2", parent=ss["Heading2"],
            fontName="Helvetica-Bold", fontSize=10.8, leading=14,
            textColor=C_BLUE_DARK, spaceBefore=6, spaceAfter=3
        ),
        "body": ParagraphStyle(
            "ReportBody", parent=ss["Normal"],
            fontName="Helvetica", fontSize=8.7, leading=12.0,
            textColor=C_TEXT, alignment=TA_JUSTIFY, spaceAfter=3
        ),
        "callout": ParagraphStyle(
            "ReportCallout", parent=ss["Normal"],
            fontName="Helvetica", fontSize=8.5, leading=11.8,
            textColor=C_TEXT, backColor=C_WARN_BG,
            borderColor=C_WARN_BDR, borderWidth=0.7, borderPadding=5,
            spaceBefore=3, spaceAfter=4
        ),
        "tbl_hdr": ParagraphStyle(
            "TblHdr", parent=ss["Normal"],
            fontName="Helvetica-Bold", fontSize=8.2, leading=10.5,
            textColor=colors.white
        ),
        "tbl_key": ParagraphStyle(
            "TblKey", parent=ss["Normal"],
            fontName="Helvetica-Bold", fontSize=8.2, leading=10.8,
            textColor=C_BLUE_DARK
        ),
        "tbl_val": ParagraphStyle(
            "TblVal", parent=ss["Normal"],
            fontName="Helvetica", fontSize=8.2, leading=10.8,
            textColor=C_TEXT
        ),
        "img_lbl": ParagraphStyle(
            "ImgLbl", parent=ss["Normal"],
            fontName="Helvetica-Bold", fontSize=8.8, leading=11,
            textColor=C_PURPLE, alignment=TA_CENTER
        )
    }


def _resolve_image_for_pdf(file_path: Optional[Path], base64_uri: Optional[str]) -> Optional[RLImage]:
    """Loads an image cleanly from disk (preferring PNG) or falls back to base64 bytes."""
    img_source = None
    if file_path and file_path.exists():
        img_source = str(file_path)
    elif base64_uri and "," in base64_uri:
        import base64
        raw = base64.b64decode(base64_uri.split(",", 1)[1])
        img_source = io.BytesIO(raw)

    if img_source is None:
        return None

    return RLImage(img_source, width=136, height=136)


def compute_image_observations(record: Dict[str, Any], qa: Dict[str, Any]) -> str:
    """Computes genuine observations from real computed image statistics and runtime telemetry."""
    sk_q = qa.get("input_sketch") or {}
    ph_q = qa.get("generated_portrait") or {}

    parts = []
    if sk_q:
        parts.append(
            f"Input sketch ({sk_q.get('dimensions', '256x256')}, {sk_q.get('file_size_kb', '--')} KB {sk_q.get('format', 'PNG')}) "
            f"has brightness {sk_q.get('brightness_mean', '--')}/255 ({sk_q.get('brightness_pct', '--')}%), "
            f"contrast std {sk_q.get('contrast_std', '--')}, and Laplacian variance {sk_q.get('sharpness_laplacian', '--')} ({sk_q.get('blur_status', '--')})."
        )
    if ph_q:
        parts.append(
            f"Generated portrait ({ph_q.get('dimensions', '256x256')}, {ph_q.get('file_size_kb', '--')} KB {ph_q.get('format', 'PNG')}) "
            f"achieved brightness {ph_q.get('brightness_mean', '--')}/255, contrast std {ph_q.get('contrast_std', '--')}, "
            f"and Laplacian variance {ph_q.get('sharpness_laplacian', '--')} ({ph_q.get('blur_status', '--')}) in {record.get('generation_time_ms', '--')} ms."
        )
    src = record.get("source_type", "upload")
    if src == "canvas_draw":
        parts.append("Canvas strokes are sparse monochrome lines rather than shaded pencil gradients, reducing alignment with shaded CUFS sketches.")
    elif src == "file_upload":
        parts.append("Uploaded image passed format verification and training-matched padding/resizing prior to inference.")
    else:
        parts.append("CUFS sample matches the frontal studio distribution used during training.")
    return " ".join(parts)


_compute_image_observations = compute_image_observations


def generate_generation_report_pdf(
    record: Dict[str, Any],
    generated_dir: Path,
    report_date_str: Optional[str] = None
) -> bytes:
    """
    Generates an academic white-background PDF report for a single generation record
    and returns PDF bytes.
    """
    if report_date_str is None:
        report_date_str = time.strftime("%Y-%m-%d %H:%M:%S")

    styles = _build_styles()
    buf = io.BytesIO()
    gen_id = record.get("id", "unknown")

    def draw_chrome(canvas, doc):
        w, h = A4
        canvas.saveState()
        canvas.setFillColor(C_BLUE)
        canvas.rect(0, h - 5, w * 0.60, 5, stroke=0, fill=1)
        canvas.setFillColor(C_PURPLE)
        canvas.rect(w * 0.60, h - 5, w * 0.40, 5, stroke=0, fill=1)

        canvas.setFont("Helvetica-Bold", 8.0)
        canvas.setFillColor(C_BLUE_DARK)
        canvas.drawString(40, h - 20, f"Sketch2Vision AI  |  Synthesis Report (ID: {gen_id})")
        canvas.setFont("Helvetica", 7.8)
        canvas.setFillColor(C_MUTED)
        canvas.drawRightString(w - 40, h - 20, f"Report Date: {report_date_str}")
        canvas.setStrokeColor(C_BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(40, h - 24, w - 40, h - 24)

        canvas.line(40, 28, w - 40, 28)
        canvas.setFont("Helvetica", 7.8)
        canvas.setFillColor(C_MUTED)
        canvas.drawString(40, 17, "Sketch2Vision AI — Facial Sketch to Portrait Synthesis using Conditional GAN")
        canvas.setFont("Helvetica-Bold", 8.2)
        canvas.setFillColor(C_PURPLE)
        canvas.drawRightString(w - 40, 17, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=40,
        rightMargin=40,
        topMargin=32,
        bottomMargin=34,
        title=f"Sketch2Vision AI Report - {gen_id}",
        author="Sketch2Vision AI"
    )

    usable_w = A4[0] - 80
    story = []

    # 1. Title & Description
    story.append(Paragraph("Sketch2Vision AI", styles["title"]))
    story.append(Paragraph("AI-Based Facial Sketch to Portrait Generation — Technical Synthesis Report", styles["subtitle"]))
    story.append(Paragraph(
        "Sketch2Vision AI translates facial sketches into RGB portrait images using a trained Conditional "
        "Generative Adversarial Network (Pix2Pix U-Net / FaceGAN Res-UNet + 70x70 PatchGAN) served through Python Flask.",
        styles["body"]
    ))

    # Resolve real files & compute quality analysis if missing
    s_file = generated_dir / record.get("sketch_file", "") if record.get("sketch_file") else None
    p_file = generated_dir / record.get("photo_file", "") if record.get("photo_file") else None

    qa = record.get("quality_analysis") or {}
    if not qa.get("input_sketch") and s_file and s_file.exists():
        with Image.open(s_file) as im_s:
            qa["input_sketch"] = analyze_image_quality(im_s, str(s_file), s_file.suffix.lstrip(".").upper() or "PNG")
    if not qa.get("generated_portrait") and p_file and p_file.exists():
        with Image.open(p_file) as im_p:
            qa["generated_portrait"] = analyze_image_quality(im_p, str(p_file), p_file.suffix.lstrip(".").upper() or "PNG")

    dimensions = record.get("resolution", "256x256")
    if p_file and p_file.exists():
        with Image.open(p_file) as im_p:
            dimensions = f"{im_p.width} x {im_p.height} px ({im_p.mode})"

    # 2. Metadata Summary
    story.append(Paragraph("1. Generation Metadata & Model Architecture", styles["h2"]))
    meta_rows = [
        [Paragraph("Parameter", styles["tbl_hdr"]), Paragraph("Recorded Value", styles["tbl_hdr"])],
        [Paragraph("Generation ID & Timestamp", styles["tbl_key"]), Paragraph(f"{gen_id}  |  {record.get('timestamp', 'N/A')}  |  Status: {record.get('status', 'Success')}", styles["tbl_val"])],
        [Paragraph("Model Name & Source", styles["tbl_key"]), Paragraph(f"{record.get('model_used', 'Pix2Pix U-Net')}  |  Input Source: {record.get('source_type', 'upload')}", styles["tbl_val"])],
        [Paragraph("Model Architecture", styles["tbl_key"]), Paragraph(str(record.get("architecture", "Pix2Pix cGAN (4-Level U-Net + 70x70 PatchGAN)")), styles["tbl_val"])],
        [Paragraph("Image Dimensions & Latency", styles["tbl_key"]), Paragraph(
            f"{dimensions}  |  Generator: {record.get('generation_time_ms', '--')} ms  |  Total: {record.get('total_time_ms', record.get('generation_time_ms', '--'))} ms",
            styles["tbl_val"]
        )]
    ]
    meta_tbl = Table(meta_rows, colWidths=[142, usable_w - 142])
    meta_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_BLUE_DARK),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_ROW_ALT]),
        ("GRID", (0, 0), (-1, -1), 0.5, C_BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(meta_tbl)

    # 3. Actual Input Sketch & Generated Portrait
    story.append(Paragraph("2. Visual Comparison (Actual Saved Input Sketch & Generated Portrait)", styles["h2"]))
    rl_sketch = _resolve_image_for_pdf(s_file, record.get("sketch_preview"))
    rl_photo = _resolve_image_for_pdf(p_file, record.get("photo_preview"))

    img_tbl = Table([
        [Paragraph("Original / Preprocessed Input Sketch", styles["img_lbl"]), Paragraph("Generated Facial Portrait", styles["img_lbl"])],
        [rl_sketch or Paragraph("Unavailable", styles["body"]), rl_photo or Paragraph("Unavailable", styles["body"])]
    ], colWidths=[usable_w / 2.0, usable_w / 2.0])
    img_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_PURP_SOFT),
        ("BACKGROUND", (0, 1), (-1, 1), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.6, C_BORDER),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(img_tbl)

    # 4. Image Quality Analysis Table
    story.append(Paragraph("3. Objective Image Quality Analysis (Pixel Statistics — Not AI Accuracy)", styles["h2"]))
    sk_q = qa.get("input_sketch") or {}
    ph_q = qa.get("generated_portrait") or {}
    qa_rows = [
        [Paragraph("Metric", styles["tbl_hdr"]), Paragraph("Input Sketch", styles["tbl_hdr"]), Paragraph("Generated Portrait", styles["tbl_hdr"])],
        [Paragraph("Laplacian Sharpness & Blur", styles["tbl_key"]),
         Paragraph(f"{sk_q.get('sharpness_laplacian', '--')} ({sk_q.get('blur_status', '--')})", styles["tbl_val"]),
         Paragraph(f"{ph_q.get('sharpness_laplacian', '--')} ({ph_q.get('blur_status', '--')})", styles["tbl_val"])],
        [Paragraph("Brightness (Mean Luminance)", styles["tbl_key"]),
         Paragraph(f"{sk_q.get('brightness_mean', '--')} / 255 ({sk_q.get('brightness_pct', '--')}%)", styles["tbl_val"]),
         Paragraph(f"{ph_q.get('brightness_mean', '--')} / 255 ({ph_q.get('brightness_pct', '--')}%)", styles["tbl_val"])],
        [Paragraph("Contrast (RMS Std Dev)", styles["tbl_key"]),
         Paragraph(str(sk_q.get("contrast_std", "--")), styles["tbl_val"]),
         Paragraph(str(ph_q.get("contrast_std", "--")), styles["tbl_val"])],
        [Paragraph("Dimensions, Size & Format", styles["tbl_key"]),
         Paragraph(f"{sk_q.get('dimensions', '--')} | {sk_q.get('file_size_kb', '--')} KB ({sk_q.get('format', '--')})", styles["tbl_val"]),
         Paragraph(f"{ph_q.get('dimensions', '--')} | {ph_q.get('file_size_kb', '--')} KB ({ph_q.get('format', '--')})", styles["tbl_val"])]
    ]
    qa_tbl = Table(qa_rows, colWidths=[145, (usable_w - 145) / 2.0, (usable_w - 145) / 2.0])
    qa_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_PURPLE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_ROW_ALT]),
        ("GRID", (0, 0), (-1, -1), 0.5, C_BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(qa_tbl)

    # 5. Preprocessing & Technical Observations
    story.append(Paragraph("4. Preprocessing Info & Technical Observations", styles["h2"]))
    prep_info = record.get("preprocessing_details") or {}
    story.append(Paragraph(
        f"<b>Preprocessing:</b> Original={prep_info.get('original_dimensions', 'N/A')}, "
        f"model input={prep_info.get('model_input_dimensions', '256x256x3')} RGB {prep_info.get('normalization_range', '[-1.0, 1.0]')}, "
        f"aspect white-padding={'Yes' if prep_info.get('aspect_padded') else 'No'}, "
        f"paper illumination norm={'Applied' if prep_info.get('paper_background_normalized') else 'Not needed'}. "
        f"<b>Observations:</b> {_compute_image_observations(record, qa)}",
        styles["body"]
    ))

    # 6. Model Limitations
    story.append(Paragraph("5. Model Limitations", styles["h2"]))
    lim_text = record.get("limitations") or (
        "Trained at 256x256 resolution on the CUFS studio dataset (188 frontal pairs). "
        "Out-of-distribution Google sketches, non-frontal poses, or sparse line drawings may exhibit studio "
        "blue-background bias, blur, or color bleed; pixel quality metrics do not indicate biometric identity accuracy."
    )
    story.append(Paragraph(f"<b>Scope & Limitations:</b> {lim_text}", styles["callout"]))

    doc.build(story, onFirstPage=draw_chrome, onLaterPages=draw_chrome)
    return buf.getvalue()
