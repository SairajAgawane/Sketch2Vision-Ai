# Sketch2Vision AI — From Sketch to Vision (National Competition Edition)

**Sketch2Vision AI** is a full-stack Conditional GAN web platform that translates facial sketches (hand-drawn on an HTML5 canvas, uploaded PNG/JPG/WEBP images, or CUFS benchmark samples) into `256 × 256` RGB portrait images using trained **Pix2Pix U-Net** and **Sketch2Vision-FaceGAN** architectures powered by Python Flask, TensorFlow/Keras, OpenCV, Pillow, and ReportLab.

---

## Platform Modules (8 Pages)

1. **Overview Dashboard**: Live model readiness badges, real generation KPIs, CUFS dataset counts, workflow strip, and recent synthesis gallery.
2. **Synthesis Studio**:
   - **Input Studio**: Draw Sketch canvas (Brush, Eraser, Size `1–20px`, **Undo**, **Redo**, Clear, Reset), Drag-and-Drop / Browse Image Upload (`PNG/JPG/JPEG/WEBP` up to `10 MB`), searchable CUFS Samples with preview, selectable Pix2Pix vs FaceGAN checkpoints.
   - **Synthesis Output**: Waiting/Loading/Error/Success states, Side-by-Side view, Interactive Comparison Slider, Zoom (`50%–250%`), accessible `<dialog>` Full-Screen Preview, lossless PNG downloads, Objective Image Quality Analysis (`sharpness_laplacian`, `blur_status`, `brightness_mean`, `contrast_std`, dimensions, file size — pixel statistics only), and one-click Academic PDF export.
3. **Generation History**: Searchable, date-filtered gallery with input/output thumbnails, details modal, PNG/sketch download, **Regenerate Portrait**, PDF export, and confirmed record deletion (`DELETE /api/history/<id>`).
4. **Analytics & Monitoring**: Real SVG charts for processing latency trends, image quality trajectories, outcome/model/source breakdowns, FaceGAN training loss curves (`L_G`, `L_D`, `L1`), live checkpoint monitoring, validation epoch triplets, and computed test metrics (`evaluation_summary.json`).
5. **CUFS Dataset Explorer**: Browse real files across all 6 disk splits (`raw_cufs`, `cufs_train`, `cufs_val`, `facegan_train`, `facegan_val`, `facegan_test`), inspect exact dimensions (`sketch_dimensions`, `photo_dimensions`), view paired reference photos, and load any sample into Studio.
6. **Model Architecture**: Interactive 5-stage pipeline inspector detailing exact tensor dimensions (`[1, 256, 256, 3]` in `[-1.0, 1.0]`), U-Net generators, 70×70 PatchGAN discriminator, and actual software dependencies.
7. **Academic Report Center**: Inline academic report preview synchronized with downloaded A4 ReportLab PDFs (`/api/report/<id>`).
8. **Competition Demo Mode**: Interactive 10-slide presentation mode with keyboard (`←` / `→`) navigation, live CUFS/upload selection (Slide 5), real `/api/generate` synthesis (Slide 6), interactive Before/After slider (Slide 7), live dataset stats (Slide 8), and real evaluation benchmarks (Slide 9).

---

## Key Backend REST Endpoints

- `GET /api/health` — Model readiness & runtime telemetry
- `GET /api/models` — Pix2Pix & FaceGAN checkpoint inventory and load state
- `GET /api/samples?q=<filter>` — CUFS benchmark sample previews and dimensions
- `POST /api/generate` — Conditional GAN portrait synthesis (`pix2pix` or `facegan`)
- `GET /api/history?q=&date=` — Search & filter synthesis history
- `DELETE /api/history/<id>` — Remove record and saved PNG files
- `POST /api/regenerate/<id>` — Re-run inference on saved input sketch
- `GET /api/download/<id>?type=sketch|generated` — Download lossless PNG
- `GET /api/report/<id>` — Generate white-theme academic A4 PDF report
- `GET /api/analytics` — Real latency/quality time series, counts, and dataset totals
- `GET /api/dataset/samples?split=<split>&q=<query>` — Real paired CUFS gallery & dimensions
- `GET /api/training/history`, `/api/training/previews`, `/api/evaluation` — Authentic training logs & test metrics

---

## Windows Setup & Execution Instructions

### 1. Prerequisites
- Windows 10 / 11 with **Python 3.11**

### 2. Install Dependencies
From `c:\Users\saira\OneDrive\Desktop\Sketch2Vision AI`:
```powershell
C:\Users\saira\AppData\Local\Programs\Python\Python311\python.exe -m pip install -r backend/requirements.txt
```

### 3. Run the Web Application
Option A — Double-click [`run_app.bat`](run_app.bat).  
Option B — Run directly via Python 3.11:
```powershell
C:\Users\saira\AppData\Local\Programs\Python\Python311\python.exe backend/app.py
```
Open your browser at:
```
http://localhost:5000
```

### 4. Run Automated Tests
```powershell
C:\Users\saira\AppData\Local\Programs\Python\Python311\python.exe test_sketch2vision.py
```

---

## Known Model Limitations
1. **Native Resolution (`256 × 256`):** Generators synthesize native `256 × 256` RGB PNG images.
2. **CUFS Studio Domain Bias:** Checkpoints were trained on 188 frontal CUFS studio pairs; external Google sketches or binary line drawings may exhibit softer facial details or mild backdrop color tint.
3. **FaceGAN CPU Training Scope:** `facegan_generator_v2_sharp.keras` was trained for 10 base + 6 CPU fine-tuning epochs on 80 CUFS training pairs, making raw outputs softer than the 100-epoch Pix2Pix checkpoint (`pix2pix_generator_cufs.keras`).
4. **Evaluation Transparency:** PSNR, SSIM, Landmark NME, and Edge Correlation are computed on `dataset_facegan/test`; FID is explicitly marked unimplemented.
