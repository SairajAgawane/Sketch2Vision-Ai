/**
 * Sketch2Vision AI — National Competition Edition Frontend Controller
 * Modular SaaS UI with native <dialog> modals, Undo/Redo canvas, Comparison Slider,
 * Analytics SVG charts, CUFS Dataset Explorer, Academic Report Center, and 10-Slide Demo Mode.
 */

const state = {
  activePage: 'overview',
  currentMode: 'draw',
  selectedModel: 'pix2pix',
  styleMode: 'classic_id',
  skinSmoothing: 0,
  activeTool: 'pen',
  brushSize: 3,
  isDrawing: false,
  undoStack: [],
  redoStack: [],
  uploadedFile: null,
  uploadedBase64: null,
  selectedSampleId: null,
  lastGeneration: null,
  activeView: 'sideBySide',
  zoomLevel: 1.0,
  fsZoomLevel: 1.0,
  historyCache: [],
  datasetCache: [],
  selectedDatasetSample: null,
  selectedReportRecord: null,
  demoSlideIndex: 0,
  demoSketchInput: null, // { type: 'sample'|'upload', sampleId?, file?, previewUrl, label }
  demoLastResult: null
};

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024; // 10 MB

const els = {
  sidebar: document.getElementById('appSidebar'),
  sidebarScrim: document.getElementById('sidebarScrim'),
  mobileMenuBtn: document.getElementById('mobileMenuBtn'),
  navItems: document.querySelectorAll('.nav-item[data-page]'),
  pageViews: document.querySelectorAll('.page-view'),
  themeToggle: document.getElementById('themeToggle'),
  modelStatusPill: document.getElementById('modelStatusPill'),
  footerActiveModel: document.getElementById('footerActiveModel'),
  quickLaunchDemoBtn: document.getElementById('quickLaunchDemoBtn'),
  toastRegion: document.getElementById('toastRegion'),

  // Studio
  studioStatusBanner: document.getElementById('studioStatusBanner'),
  studioStatusMsg: document.getElementById('studioStatusMsg'),
  closeStatusBannerBtn: document.getElementById('closeStatusBannerBtn'),
  studioHealthCheckBtn: document.getElementById('studioHealthCheckBtn'),
  modeDrawBtn: document.getElementById('modeDrawBtn'),
  modeUploadBtn: document.getElementById('modeUploadBtn'),
  modeSamplesBtn: document.getElementById('modeSamplesBtn'),
  subviewDraw: document.getElementById('subviewDraw'),
  subviewUpload: document.getElementById('subviewUpload'),
  subviewSamples: document.getElementById('subviewSamples'),
  sketchCanvas: document.getElementById('sketchCanvas'),
  toolPen: document.getElementById('toolPen'),
  toolEraser: document.getElementById('toolEraser'),
  brushSize: document.getElementById('brushSize'),
  brushSizeVal: document.getElementById('brushSizeVal'),
  undoCanvasBtn: document.getElementById('undoCanvasBtn'),
  redoCanvasBtn: document.getElementById('redoCanvasBtn'),
  clearCanvasBtn: document.getElementById('clearCanvasBtn'),
  resetCanvasBtn: document.getElementById('resetCanvasBtn'),
  dropzone: document.getElementById('dropzone'),
  fileInput: document.getElementById('fileInput'),
  browseFileBtn: document.getElementById('browseFileBtn'),
  uploadPreviewWrapper: document.getElementById('uploadPreviewWrapper'),
  uploadPreviewImg: document.getElementById('uploadPreviewImg'),
  uploadFileMeta: document.getElementById('uploadFileMeta'),
  removeUploadBtn: document.getElementById('removeUploadBtn'),
  studioSampleSearch: document.getElementById('studioSampleSearch'),
  studioSampleCount: document.getElementById('studioSampleCount'),
  studioSamplePreviewBox: document.getElementById('studioSamplePreviewBox'),
  studioSamplePreviewImg: document.getElementById('studioSamplePreviewImg'),
  studioSamplePreviewTitle: document.getElementById('studioSamplePreviewTitle'),
  studioSamplePreviewMeta: document.getElementById('studioSamplePreviewMeta'),
  samplesContainer: document.getElementById('samplesContainer'),
  optionsAccordion: document.getElementById('optionsAccordion'),
  optionsToggleBtn: document.getElementById('optionsToggleBtn'),
  stylePills: document.querySelectorAll('.style-pill'),
  skinSmoothingSlider: document.getElementById('skinSmoothingSlider'),
  skinSmoothingVal: document.getElementById('skinSmoothingVal'),
  generateBtn: document.getElementById('generateBtn'),
  resetBtn: document.getElementById('resetBtn'),
  emptyState: document.getElementById('emptyState'),
  loadingState: document.getElementById('loadingState'),
  loadingStepTitle: document.getElementById('loadingStepTitle'),
  loadingStepDesc: document.getElementById('loadingStepDesc'),
  outputErrorState: document.getElementById('outputErrorState'),
  outputErrorTitle: document.getElementById('outputErrorTitle'),
  outputErrorDesc: document.getElementById('outputErrorDesc'),
  retryBackendBtn: document.getElementById('retryBackendBtn'),
  resultsContainer: document.getElementById('resultsContainer'),
  viewToggleButtons: document.getElementById('viewToggleButtons'),
  viewSideBySideBtn: document.getElementById('viewSideBySideBtn'),
  viewSliderBtn: document.getElementById('viewSliderBtn'),
  zoomOutBtn: document.getElementById('zoomOutBtn'),
  zoomInBtn: document.getElementById('zoomInBtn'),
  zoomResetBtn: document.getElementById('zoomResetBtn'),
  zoomLevelLabel: document.getElementById('zoomLevelLabel'),
  fullscreenPreviewBtn: document.getElementById('fullscreenPreviewBtn'),
  sideBySideView: document.getElementById('sideBySideView'),
  sliderCompareView: document.getElementById('sliderCompareView'),
  resultSketchImg: document.getElementById('resultSketchImg'),
  resultPhotoImg: document.getElementById('resultPhotoImg'),
  downloadPhotoBtn: document.getElementById('downloadPhotoBtn'),
  downloadSketchBtn: document.getElementById('downloadSketchBtn'),
  generateReportBtn: document.getElementById('generateReportBtn'),
  sliderWrapper: document.getElementById('sliderWrapper'),
  sliderBgPhoto: document.getElementById('sliderBgPhoto'),
  sliderFgSketch: document.getElementById('sliderFgSketch'),
  sliderFgImg: document.getElementById('sliderFgImg'),
  sliderHandle: document.getElementById('sliderHandle'),
  metaLatency: document.getElementById('metaLatency'),
  metaResolution: document.getElementById('metaResolution'),
  metaInputDims: document.getElementById('metaInputDims'),
  metaModel: document.getElementById('metaModel'),
  metaLimitations: document.getElementById('metaLimitations'),
  qualityAnalysisPanel: document.getElementById('qualityAnalysisPanel'),
  qaComparisonGrid: document.getElementById('qaComparisonGrid'),
  qaDisclaimer: document.getElementById('qaDisclaimer'),

  // Dialogs
  historyDetailsDialog: document.getElementById('historyDetailsDialog'),
  modalGenId: document.getElementById('modalGenId'),
  modalSketchImg: document.getElementById('modalSketchImg'),
  modalPhotoImg: document.getElementById('modalPhotoImg'),
  modalMetaGrid: document.getElementById('modalMetaGrid'),
  modalQualityPanel: document.getElementById('modalQualityPanel'),
  modalQaGrid: document.getElementById('modalQaGrid'),
  modalLimitations: document.getElementById('modalLimitations'),
  modalRegenerateBtn: document.getElementById('modalRegenerateBtn'),
  modalDownloadPhotoBtn: document.getElementById('modalDownloadPhotoBtn'),
  modalDownloadSketchBtn: document.getElementById('modalDownloadSketchBtn'),
  modalDownloadReportBtn: document.getElementById('modalDownloadReportBtn'),
  fullscreenPreviewDialog: document.getElementById('fullscreenPreviewDialog'),
  fullscreenModalSub: document.getElementById('fullscreenModalSub'),
  fsSketchImg: document.getElementById('fsSketchImg'),
  fsPhotoImg: document.getElementById('fsPhotoImg'),
  fsZoomOutBtn: document.getElementById('fsZoomOutBtn'),
  fsZoomInBtn: document.getElementById('fsZoomInBtn'),
  fsZoomResetBtn: document.getElementById('fsZoomResetBtn'),
  fsZoomLabel: document.getElementById('fsZoomLabel'),
  confirmDeleteDialog: document.getElementById('confirmDeleteDialog'),
  confirmDeleteMessage: document.getElementById('confirmDeleteMessage'),

  // History
  historySearchInput: document.getElementById('historySearchInput'),
  historyDateFilter: document.getElementById('historyDateFilter'),
  clearHistoryFiltersBtn: document.getElementById('clearHistoryFiltersBtn'),
  refreshHistoryBtn: document.getElementById('refreshHistoryBtn'),
  historyContainer: document.getElementById('historyContainer'),

  // Analytics
  refreshAnalyticsBtn: document.getElementById('refreshAnalyticsBtn'),

  // Dataset
  refreshDatasetBtn: document.getElementById('refreshDatasetBtn'),
  datasetStatsGrid: document.getElementById('datasetStatsGrid'),
  datasetSplitSelect: document.getElementById('datasetSplitSelect'),
  datasetSearchInput: document.getElementById('datasetSearchInput'),
  datasetCountBadge: document.getElementById('datasetCountBadge'),
  datasetActiveSplitLabel: document.getElementById('datasetActiveSplitLabel'),
  datasetGalleryGrid: document.getElementById('datasetGalleryGrid'),
  datasetInspectorBody: document.getElementById('datasetInspectorBody'),

  // Reports
  refreshReportsBtn: document.getElementById('refreshReportsBtn'),
  reportSearchInput: document.getElementById('reportSearchInput'),
  reportsCountBadge: document.getElementById('reportsCountBadge'),
  reportsList: document.getElementById('reportsList'),
  reportPreviewContainer: document.getElementById('reportPreviewContainer'),
  reportCenterDownloadBtn: document.getElementById('reportCenterDownloadBtn'),

  // Demo Mode
  demoStageShell: document.getElementById('demoStageShell'),
  demoSlideNum: document.getElementById('demoSlideNum'),
  demoSlideTotal: document.getElementById('demoSlideTotal'),
  demoProgressFill: document.getElementById('demoProgressFill'),
  demoSlideViewport: document.getElementById('demoSlideViewport'),
  demoStepDots: document.getElementById('demoStepDots'),
  demoPrevBtn: document.getElementById('demoPrevBtn'),
  demoNextBtn: document.getElementById('demoNextBtn'),
  demoFullscreenToggleBtn: document.getElementById('demoFullscreenToggleBtn')
};

const ctx = els.sketchCanvas.getContext('2d');

/* ==========================================================================
   INITIALIZATION & FALLBACKS
   ========================================================================== */
document.addEventListener('DOMContentLoaded', () => {
  initTheme();
  initDialogLightDismissFallback();
  initNavigation();
  initCanvas();
  initUpload();
  initStudioControls();
  initResultsViewer();
  initHistoryControls();
  initDatasetControls();
  initReportCenter();
  initDemoMode();

  checkModelHealth();
  loadStudioSamples();
  loadOverviewPage();
});

function initTheme() {
  const saved = localStorage.getItem('s2v_theme') || 'dark';
  document.documentElement.setAttribute('data-theme', saved);
  els.themeToggle.addEventListener('click', () => {
    const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    localStorage.setItem('s2v_theme', next);
  });
}

function initDialogLightDismissFallback() {
  if (!('closedBy' in HTMLDialogElement.prototype)) {
    const outside = (e, dialog) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    for (const dialog of document.querySelectorAll('dialog[closedby="any"]')) {
      let pressedOutside = false;
      dialog.addEventListener('pointerdown', (e) => { pressedOutside = outside(e, dialog); });
      dialog.addEventListener('pointerup', (e) => { if (pressedOutside && outside(e, dialog)) dialog.close(); });
    }
  }
}

function showToast(message, type = 'info') {
  if (!els.toastRegion) return;
  const el = document.createElement('div');
  el.className = `toast-item ${type}`;
  el.textContent = message;
  els.toastRegion.appendChild(el);
  setTimeout(() => el.remove(), 3800);
}

function showStatusBanner(message, type = 'error') {
  if (!els.studioStatusBanner || !els.studioStatusMsg) return;
  els.studioStatusBanner.className = `studio-status-banner ${type}`;
  els.studioStatusMsg.textContent = message;
  els.studioStatusBanner.style.display = 'flex';
}

function hideStatusBanner() {
  if (els.studioStatusBanner) els.studioStatusBanner.style.display = 'none';
}

/* ==========================================================================
   NAVIGATION & RESPONSIVE DRAWER
   ========================================================================== */
function initNavigation() {
  const closeDrawer = () => {
    if (els.sidebar) els.sidebar.classList.remove('open');
    if (els.sidebarScrim) els.sidebarScrim.hidden = true;
    if (els.mobileMenuBtn) els.mobileMenuBtn.setAttribute('aria-expanded', 'false');
  };

  if (els.mobileMenuBtn) {
    els.mobileMenuBtn.addEventListener('click', () => {
      const open = els.sidebar.classList.toggle('open');
      els.sidebarScrim.hidden = !open;
      els.mobileMenuBtn.setAttribute('aria-expanded', String(open));
    });
  }

  if (els.sidebarScrim) {
    els.sidebarScrim.addEventListener('click', closeDrawer);
  }

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && els.sidebar.classList.contains('open')) closeDrawer();
  });

  els.navItems.forEach(btn => {
    btn.addEventListener('click', () => {
      setActivePage(btn.getAttribute('data-page'));
      closeDrawer();
    });
  });

  document.querySelectorAll('[data-goto]').forEach(btn => {
    btn.addEventListener('click', () => {
      setActivePage(btn.getAttribute('data-goto'));
      closeDrawer();
    });
  });

  document.querySelectorAll('[data-page-link]').forEach(link => {
    link.addEventListener('click', (e) => {
      e.preventDefault();
      setActivePage(link.getAttribute('data-page-link'));
      closeDrawer();
    });
  });

  if (els.quickLaunchDemoBtn) {
    els.quickLaunchDemoBtn.addEventListener('click', () => {
      setActivePage('demo');
      closeDrawer();
    });
  }
}

function setActivePage(pageName) {
  state.activePage = pageName;
  els.navItems.forEach(item => {
    const match = item.getAttribute('data-page') === pageName;
    item.classList.toggle('active', match);
    if (match) item.setAttribute('aria-current', 'page');
    else item.removeAttribute('aria-current');
  });

  els.pageViews.forEach(view => {
    view.classList.toggle('active', view.id === `page-${pageName}`);
  });

  if (pageName === 'overview') loadOverviewPage();
  else if (pageName === 'history') loadHistory();
  else if (pageName === 'analytics') loadAnalyticsDashboard();
  else if (pageName === 'dataset') loadDatasetExplorer();
  else if (pageName === 'reports') loadReportCenter();
  else if (pageName === 'demo') renderDemoSlide();
}

/* ==========================================================================
   HEALTH & OVERVIEW DASHBOARD
   ========================================================================== */
async function checkModelHealth() {
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    const ready = data.model_status === 'ready';

    els.modelStatusPill.className = `model-status-pill ${ready ? 'ready' : 'error'}`;
    els.modelStatusPill.querySelector('.status-label').textContent = ready
      ? 'Systems Ready'
      : 'Checkpoints Missing';

    const label = data.active_ai_model || 'Unavailable';
    if (els.footerActiveModel) els.footerActiveModel.textContent = ready ? 'Pix2Pix + FaceGAN Ready' : 'Checkpoints Missing';
    return data;
  } catch (e) {
    els.modelStatusPill.className = 'model-status-pill error';
    els.modelStatusPill.querySelector('.status-label').textContent = 'Backend Offline';
    if (els.footerActiveModel) els.footerActiveModel.textContent = 'Backend Offline';
    return null;
  }
}

async function loadOverviewPage() {
  try {
    const [healthRes, analyticsRes, histRes] = await Promise.all([
      fetch('/api/health'),
      fetch('/api/analytics'),
      fetch('/api/history?summary=true')
    ]);
    const health = await healthRes.json();
    const analytics = await analyticsRes.json();
    const history = await histRes.json();

    const totals = analytics.totals || {};
    const p2pReady = health.model_info && health.model_info.loaded;
    const fgReady = health.facegan_info && (health.facegan_info.loaded || health.facegan_info.checkpoint_exists);

    const ovP2p = document.getElementById('ovPix2PixBadge');
    const ovFg = document.getElementById('ovFaceganBadge');
    if (ovP2p) {
      ovP2p.textContent = p2pReady ? 'Loaded & Ready' : 'Missing';
      ovP2p.className = `status-badge ${p2pReady ? '' : 'err'}`;
    }
    if (ovFg) {
      ovFg.textContent = health.facegan_loaded ? 'Loaded' : (fgReady ? 'Ready (Lazy Load)' : 'Missing');
      ovFg.className = `status-badge ${fgReady ? '' : 'warn'}`;
    }

    const latStr = totals.avg_processing_ms != null ? `${totals.avg_processing_ms} ms` : 'No runs yet';
    document.getElementById('ovAvgLatency').textContent = latStr;
    document.getElementById('ovDatasetCount').textContent = `${totals.raw_cufs_paired ?? '--'} pairs`;

    document.getElementById('ovTotalGen').textContent = totals.total_generations ?? 0;
    document.getElementById('ovSuccessRate').textContent = totals.success_rate_pct != null ? `${totals.success_rate_pct}%` : 'No runs';
    document.getElementById('ovSuccessSub').textContent = `${totals.successful_generations || 0} succeeded / ${totals.failed_generations || 0} failed`;
    document.getElementById('ovLatencyStat').textContent = latStr;
    document.getElementById('ovMinMaxLatency').textContent = totals.min_processing_ms != null
      ? `Range: ${totals.min_processing_ms}–${totals.max_processing_ms} ms`
      : 'Generate a portrait to benchmark';
    document.getElementById('ovDatasetStat').textContent = totals.raw_cufs_paired ?? '--';

    // Splits & checkpoints summary
    const summaryBox = document.getElementById('overviewModelDatasetSummary');
    if (summaryBox && analytics.dataset_splits) {
      const rows = Object.values(analytics.dataset_splits).map(sp => `
        <div class="monitoring-kv"><span>${sp.label}</span><strong>${sp.sketches} sketches &bull; ${sp.paired} paired</strong></div>
      `).join('');
      summaryBox.innerHTML = `<div class="monitoring-card" style="background:var(--bg-secondary);">${rows}</div>`;
    }

    // Recent generations
    const recentGrid = document.getElementById('overviewRecentGrid');
    if (recentGrid) {
      const list = Array.isArray(history) ? history.slice(0, 4) : [];
      if (list.length === 0) {
        recentGrid.innerHTML = '<div class="empty-state" style="grid-column:1/-1;"><p>No generations yet. Launch Studio to create your first synthesis.</p></div>';
      } else {
        recentGrid.innerHTML = '';
        list.forEach(item => {
          const card = document.createElement('div');
          card.className = 'recent-mini-card';
          card.innerHTML = `
            <div class="recent-pair-imgs">
              <img src="${item.sketch_url}" alt="Sketch ${item.id}" loading="lazy">
              <img src="${item.photo_url}" alt="Portrait ${item.id}" loading="lazy">
            </div>
            <div class="history-meta-row"><span>ID: ${item.id}</span><span>${item.generation_time_ms} ms</span></div>
            <span class="muted-note" style="font-size:0.74rem;">${item.model_used || 'Pix2Pix'} &bull; ${item.timestamp}</span>
          `;
          recentGrid.appendChild(card);
        });
      }
    }
  } catch (err) {
    // Non-fatal overview fetch error
  }
}

/* ==========================================================================
   STUDIO: DRAWING CANVAS (BRUSH, ERASER, UNDO, REDO, CLEAR, RESET)
   ========================================================================== */
function initCanvas() {
  resetCanvasSurface(true);

  els.brushSize.addEventListener('input', (e) => {
    state.brushSize = parseInt(e.target.value, 10);
    els.brushSizeVal.textContent = `${state.brushSize}px`;
  });

  els.toolPen.addEventListener('click', () => {
    state.activeTool = 'pen';
    els.toolPen.classList.add('active');
    els.toolEraser.classList.remove('active');
  });

  els.toolEraser.addEventListener('click', () => {
    state.activeTool = 'eraser';
    els.toolEraser.classList.add('active');
    els.toolPen.classList.remove('active');
  });

  els.undoCanvasBtn.addEventListener('click', undoCanvasStroke);
  els.redoCanvasBtn.addEventListener('click', redoCanvasStroke);
  els.clearCanvasBtn.addEventListener('click', () => {
    pushUndoSnapshot();
    resetCanvasSurface(false);
    hideStatusBanner();
  });
  els.resetCanvasBtn.addEventListener('click', () => {
    resetCanvasSurface(true);
    hideStatusBanner();
  });

  els.sketchCanvas.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    startDrawing(e);
  });
  window.addEventListener('pointermove', draw);
  window.addEventListener('pointerup', stopDrawing);
}

function resetCanvasSurface(clearHistory = false) {
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, els.sketchCanvas.width, els.sketchCanvas.height);
  if (clearHistory) {
    state.undoStack = [];
    state.redoStack = [];
  }
  syncUndoRedoButtons();
}

function pushUndoSnapshot() {
  state.undoStack.push(els.sketchCanvas.toDataURL('image/png'));
  if (state.undoStack.length > 30) state.undoStack.shift();
  state.redoStack = [];
  syncUndoRedoButtons();
}

function undoCanvasStroke() {
  if (state.undoStack.length === 0) return;
  state.redoStack.push(els.sketchCanvas.toDataURL('image/png'));
  restoreCanvasFromDataUrl(state.undoStack.pop());
  syncUndoRedoButtons();
}

function redoCanvasStroke() {
  if (state.redoStack.length === 0) return;
  state.undoStack.push(els.sketchCanvas.toDataURL('image/png'));
  restoreCanvasFromDataUrl(state.redoStack.pop());
  syncUndoRedoButtons();
}

function restoreCanvasFromDataUrl(url) {
  const img = new Image();
  img.onload = () => {
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, els.sketchCanvas.width, els.sketchCanvas.height);
    ctx.drawImage(img, 0, 0);
  };
  img.src = url;
}

function syncUndoRedoButtons() {
  if (els.undoCanvasBtn) els.undoCanvasBtn.disabled = state.undoStack.length === 0;
  if (els.redoCanvasBtn) els.redoCanvasBtn.disabled = state.redoStack.length === 0;
}

function getCanvasCoords(e) {
  const rect = els.sketchCanvas.getBoundingClientRect();
  const scaleX = els.sketchCanvas.width / rect.width;
  const scaleY = els.sketchCanvas.height / rect.height;
  return { x: (e.clientX - rect.left) * scaleX, y: (e.clientY - rect.top) * scaleY };
}

function startDrawing(e) {
  pushUndoSnapshot();
  state.isDrawing = true;
  const pt = getCanvasCoords(e);
  ctx.beginPath();
  ctx.moveTo(pt.x, pt.y);
  draw(e);
}

function draw(e) {
  if (!state.isDrawing) return;
  const pt = getCanvasCoords(e);
  ctx.lineWidth = state.brushSize;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.strokeStyle = state.activeTool === 'pen' ? '#000000' : '#ffffff';
  ctx.lineTo(pt.x, pt.y);
  ctx.stroke();
}

function stopDrawing() {
  if (state.isDrawing) {
    state.isDrawing = false;
    ctx.closePath();
  }
}

/* ==========================================================================
   STUDIO: UPLOAD, CUFS SAMPLES, OPTIONS & GENERATION STATES
   ========================================================================== */
function initUpload() {
  els.browseFileBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    els.fileInput.click();
  });
  els.dropzone.addEventListener('click', () => els.fileInput.click());
  els.dropzone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      els.fileInput.click();
    }
  });
  els.dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    els.dropzone.classList.add('drag-over');
  });
  els.dropzone.addEventListener('dragleave', () => els.dropzone.classList.remove('drag-over'));
  els.dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    els.dropzone.classList.remove('drag-over');
    if (e.dataTransfer.files && e.dataTransfer.files[0]) handleUploadedFile(e.dataTransfer.files[0]);
  });
  els.fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) handleUploadedFile(e.target.files[0]);
  });
  els.removeUploadBtn.addEventListener('click', () => {
    state.uploadedFile = null;
    state.uploadedBase64 = null;
    els.fileInput.value = '';
    els.uploadPreviewWrapper.style.display = 'none';
    els.dropzone.style.display = 'block';
    hideStatusBanner();
  });
}

function handleUploadedFile(file) {
  const allowedExt = /\.(png|jpe?g|webp)$/i;
  if (!file || (!file.type.startsWith('image/') && !allowedExt.test(file.name))) {
    showStatusBanner('Invalid upload format. Use PNG, JPG, JPEG, or WEBP images only.', 'error');
    return;
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    showStatusBanner(`File exceeds 10 MB limit (${(file.size / (1024 * 1024)).toFixed(2)} MB).`, 'error');
    return;
  }

  hideStatusBanner();
  state.uploadedFile = file;
  const reader = new FileReader();
  reader.onload = (ev) => {
    state.uploadedBase64 = ev.target.result;
    els.uploadPreviewImg.src = ev.target.result;
    els.uploadFileMeta.textContent = `${file.name} (${Math.max(1, Math.round(file.size / 1024))} KB)`;
    els.dropzone.style.display = 'none';
    els.uploadPreviewWrapper.style.display = 'flex';
  };
  reader.readAsDataURL(file);
}

async function loadStudioSamples(query = '') {
  try {
    const qs = query ? `?q=${encodeURIComponent(query)}` : '';
    const res = await fetch(`/api/samples${qs}`);
    const data = await res.json();
    if (els.studioSampleCount) els.studioSampleCount.textContent = `${data.count || 0} samples`;

    if (!data.samples || data.samples.length === 0) {
      els.samplesContainer.innerHTML = '<div class="empty-state" style="grid-column:1/-1;padding:1.25rem;"><p>No CUFS samples matched your filter.</p></div>';
      return;
    }

    els.samplesContainer.innerHTML = '';
    data.samples.forEach(s => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `sample-item ${state.selectedSampleId === s.id ? 'selected' : ''}`;
      btn.innerHTML = `<img src="${s.preview}" alt="CUFS sample ${s.id}" title="${s.filename}">`;
      btn.addEventListener('click', () => {
        document.querySelectorAll('#samplesContainer .sample-item').forEach(el => el.classList.remove('selected'));
        btn.classList.add('selected');
        state.selectedSampleId = s.id;
        if (els.studioSamplePreviewBox) {
          els.studioSamplePreviewImg.src = s.preview;
          els.studioSamplePreviewTitle.textContent = s.filename;
          els.studioSamplePreviewMeta.textContent = `CUFS Identity: ${s.identity || s.id} • Dimensions: ${s.dimensions || '200x250'}`;
          els.studioSamplePreviewBox.style.display = 'flex';
        }
        hideStatusBanner();
      });
      els.samplesContainer.appendChild(btn);
    });
  } catch (err) {
    els.samplesContainer.innerHTML = '<div class="empty-state" style="grid-column:1/-1;"><p>Failed to fetch CUFS samples from backend.</p></div>';
  }
}

function initStudioControls() {
  if (els.closeStatusBannerBtn) els.closeStatusBannerBtn.addEventListener('click', hideStatusBanner);
  if (els.studioHealthCheckBtn) {
    els.studioHealthCheckBtn.addEventListener('click', async () => {
      const h = await checkModelHealth();
      if (h) showToast(`Backend Online • ${h.active_ai_model}`, 'success');
      else showToast('Flask backend unreachable on port 5000.', 'error');
    });
  }
  if (els.retryBackendBtn) {
    els.retryBackendBtn.addEventListener('click', async () => {
      const h = await checkModelHealth();
      if (h) {
        els.outputErrorState.style.display = 'none';
        els.emptyState.style.display = 'block';
        showToast('Backend connection verified.', 'success');
      } else {
        showToast('Still unable to reach Flask server.', 'error');
      }
    });
  }

  els.modeDrawBtn.addEventListener('click', () => setInputMode('draw'));
  els.modeUploadBtn.addEventListener('click', () => setInputMode('upload'));
  els.modeSamplesBtn.addEventListener('click', () => setInputMode('samples'));

  const pillP2p = document.getElementById('pillModelPix2Pix');
  const pillFg = document.getElementById('pillModelFaceGAN');
  if (pillP2p && pillFg) {
    pillP2p.addEventListener('click', () => {
      state.selectedModel = 'pix2pix';
      pillP2p.classList.add('active');
      pillFg.classList.remove('active');
    });
    pillFg.addEventListener('click', () => {
      state.selectedModel = 'facegan';
      pillFg.classList.add('active');
      pillP2p.classList.remove('active');
    });
  }

  if (els.optionsToggleBtn && els.optionsAccordion) {
    els.optionsToggleBtn.addEventListener('click', () => {
      const isOpen = els.optionsAccordion.classList.toggle('open');
      els.optionsToggleBtn.setAttribute('aria-expanded', String(isOpen));
    });
  }

  els.stylePills.forEach(p => {
    p.addEventListener('click', () => {
      els.stylePills.forEach(x => x.classList.remove('active'));
      p.classList.add('active');
      state.styleMode = p.getAttribute('data-style');
    });
  });

  if (els.skinSmoothingSlider) {
    els.skinSmoothingSlider.addEventListener('input', (e) => {
      state.skinSmoothing = parseInt(e.target.value, 10);
      els.skinSmoothingVal.textContent = `${state.skinSmoothing}%`;
    });
  }

  if (els.studioSampleSearch) {
    let t = null;
    els.studioSampleSearch.addEventListener('input', () => {
      clearTimeout(t);
      t = setTimeout(() => loadStudioSamples(els.studioSampleSearch.value.trim()), 200);
    });
  }

  els.generateBtn.addEventListener('click', triggerStudioGeneration);
  els.resetBtn.addEventListener('click', resetStudioWorkspace);
}

function setInputMode(mode) {
  state.currentMode = mode;
  hideStatusBanner();
  const isDraw = mode === 'draw';
  const isUpload = mode === 'upload';
  const isSamples = mode === 'samples';
  els.modeDrawBtn.classList.toggle('active', isDraw);
  els.modeUploadBtn.classList.toggle('active', isUpload);
  els.modeSamplesBtn.classList.toggle('active', isSamples);
  els.modeDrawBtn.setAttribute('aria-selected', String(isDraw));
  els.modeUploadBtn.setAttribute('aria-selected', String(isUpload));
  els.modeSamplesBtn.setAttribute('aria-selected', String(isSamples));
  els.subviewDraw.classList.toggle('active', isDraw);
  els.subviewUpload.classList.toggle('active', isUpload);
  els.subviewSamples.classList.toggle('active', isSamples);
}

function resetStudioWorkspace() {
  resetCanvasSurface(true);
  hideStatusBanner();
  state.uploadedFile = null;
  state.uploadedBase64 = null;
  state.selectedSampleId = null;
  els.fileInput.value = '';
  els.uploadPreviewWrapper.style.display = 'none';
  els.dropzone.style.display = 'block';
  if (els.studioSamplePreviewBox) els.studioSamplePreviewBox.style.display = 'none';
  document.querySelectorAll('#samplesContainer .sample-item').forEach(el => el.classList.remove('selected'));

  els.resultsContainer.style.display = 'none';
  els.viewToggleButtons.style.display = 'none';
  els.outputErrorState.style.display = 'none';
  els.loadingState.style.display = 'none';
  els.emptyState.style.display = 'block';
}

async function triggerStudioGeneration() {
  hideStatusBanner();
  let payload = null;
  let isMultipart = false;
  const opts = {
    model: state.selectedModel,
    style_mode: state.styleMode,
    skin_smoothing: state.skinSmoothing / 100.0
  };

  if (state.currentMode === 'draw') {
    payload = JSON.stringify({ image: els.sketchCanvas.toDataURL('image/png'), ...opts });
  } else if (state.currentMode === 'upload') {
    if (!state.uploadedFile) {
      showStatusBanner('Please upload a facial sketch image (PNG, JPG, JPEG, WEBP) before generating.', 'error');
      return;
    }
    const fd = new FormData();
    fd.append('sketch_file', state.uploadedFile);
    fd.append('model', opts.model);
    fd.append('style_mode', opts.style_mode);
    fd.append('skin_smoothing', opts.skin_smoothing);
    payload = fd;
    isMultipart = true;
  } else {
    if (!state.selectedSampleId) {
      showStatusBanner('Select a CUFS sample from the gallery first.', 'error');
      return;
    }
    payload = JSON.stringify({ sample_id: state.selectedSampleId, ...opts });
  }

  setStudioLoading(true);
  try {
    const res = await fetch('/api/generate', {
      method: 'POST',
      headers: isMultipart ? {} : { 'Content-Type': 'application/json' },
      body: payload
    });
    const result = await res.json();
    if (!res.ok) {
      throw new Error(result.error || `Server returned HTTP ${res.status}`);
    }
    state.lastGeneration = result;
    renderStudioSuccess(result);
  } catch (err) {
    setStudioError(err.message);
  }
}

function setStudioLoading(isLoading) {
  els.generateBtn.disabled = isLoading;
  if (isLoading) {
    els.emptyState.style.display = 'none';
    els.resultsContainer.style.display = 'none';
    els.outputErrorState.style.display = 'none';
    els.loadingState.style.display = 'block';
    els.loadingStepTitle.textContent = state.selectedModel === 'facegan'
      ? 'Loading / Running Sketch2Vision-FaceGAN...'
      : 'Running Pix2Pix U-Net Generator...';
    els.loadingStepDesc.textContent = 'Validating input sketch, padding to 256×256 RGB, and computing tensor synthesis...';
  } else {
    els.loadingState.style.display = 'none';
  }
}

function setStudioError(message) {
  setStudioLoading(false);
  els.resultsContainer.style.display = 'none';
  els.viewToggleButtons.style.display = 'none';
  els.emptyState.style.display = 'none';
  els.outputErrorTitle.textContent = 'Synthesis Failed';
  els.outputErrorDesc.textContent = message;
  els.outputErrorState.style.display = 'block';
  showStatusBanner(`Generation error: ${message}`, 'error');
}

function renderStudioSuccess(data) {
  setStudioLoading(false);
  els.outputErrorState.style.display = 'none';
  els.emptyState.style.display = 'none';
  els.resultsContainer.style.display = 'block';
  els.viewToggleButtons.style.display = 'flex';

  const sketchSrc = data.sketch_url || data.sketch_preview;
  const photoSrc = data.photo_url || data.photo_preview;

  els.resultSketchImg.src = sketchSrc;
  els.resultPhotoImg.src = photoSrc;
  els.sliderBgPhoto.src = photoSrc;
  els.sliderFgImg.src = sketchSrc;
  els.fsSketchImg.src = sketchSrc;
  els.fsPhotoImg.src = photoSrc;

  applyZoom(1.0);
  els.metaLatency.textContent = `${data.generation_time_ms} ms`;
  els.metaResolution.textContent = `${data.resolution || '256x256'} PNG`;
  els.metaInputDims.textContent = (data.preprocessing_details && data.preprocessing_details.original_dimensions) || '256x256';
  els.metaModel.textContent = data.model_used || 'Pix2Pix U-Net';
  els.metaLimitations.textContent = `Model Scope & Limitations: ${data.limitations || ''}`;

  renderQualityMetrics(data.quality_analysis, els.qualityAnalysisPanel, els.qaComparisonGrid, els.qaDisclaimer);

  els.downloadPhotoBtn.onclick = () => { window.location.href = data.download_url; };
  els.downloadSketchBtn.onclick = () => { window.location.href = data.sketch_download_url; };
  els.generateReportBtn.onclick = () => { window.location.href = data.report_url || `/api/report/${data.image_id}`; };

  switchResultView('sideBySide');
  showStatusBanner(`Synthesized ID ${data.image_id} cleanly in ${data.generation_time_ms} ms.`, 'success');
}

/* Reusable Quality Metrics Component */
function renderQualityMetrics(qa, panelEl, gridEl, disclaimerEl) {
  if (!panelEl || !gridEl) return;
  if (!qa || (!qa.input_sketch && !qa.generated_portrait)) {
    panelEl.style.display = 'none';
    return;
  }

  const colHtml = (title, s) => !s ? '' : `
    <div class="qa-col">
      <h5>${title}</h5>
      <div class="qa-rows">
        <div class="qa-row"><span>Sharpness (Laplacian)</span><strong>${s.sharpness_laplacian}</strong></div>
        <div class="qa-row"><span>Blur Status</span><strong>${s.blur_status}</strong></div>
        <div class="qa-row"><span>Brightness</span><strong>${s.brightness_mean} (${s.brightness_pct}%)</strong></div>
        <div class="qa-row"><span>Contrast (Std)</span><strong>${s.contrast_std}</strong></div>
        <div class="qa-row"><span>Dimensions</span><strong>${s.dimensions}</strong></div>
        <div class="qa-row"><span>Size / Format</span><strong>${s.file_size_kb} KB ${s.format}</strong></div>
      </div>
    </div>
  `;

  gridEl.innerHTML = colHtml('Input Sketch', qa.input_sketch) + colHtml('Generated Portrait', qa.generated_portrait);
  if (disclaimerEl) {
    disclaimerEl.textContent = qa.disclaimer || 'Objective pixel-level signal metrics only. Not biometric or AI accuracy.';
  }
  panelEl.style.display = 'block';
}

/* Reusable Comparison Slider & Zoom / Native Lightbox */
function bindComparisonSlider(wrapperEl, fgEl, handleEl) {
  if (!wrapperEl || !fgEl || !handleEl) return;
  let dragging = false;
  let currentPct = 50;

  const setPct = (pct) => {
    currentPct = Math.max(0, Math.min(100, pct));
    wrapperEl.style.setProperty('--split', `${currentPct}%`);
    handleEl.style.left = `${currentPct}%`;
    handleEl.setAttribute('aria-valuenow', String(Math.round(currentPct)));
  };
  setPct(50);

  const fromClientX = (clientX) => {
    const r = wrapperEl.getBoundingClientRect();
    setPct(((clientX - r.left) / r.width) * 100);
  };

  wrapperEl.addEventListener('pointerdown', (e) => { dragging = true; fromClientX(e.clientX); });
  window.addEventListener('pointermove', (e) => { if (dragging) fromClientX(e.clientX); });
  window.addEventListener('pointerup', () => { dragging = false; });

  handleEl.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft') setPct(currentPct - 5);
    else if (e.key === 'ArrowRight') setPct(currentPct + 5);
  });
}

function initResultsViewer() {
  els.viewSideBySideBtn.addEventListener('click', () => switchResultView('sideBySide'));
  els.viewSliderBtn.addEventListener('click', () => switchResultView('slider'));
  bindComparisonSlider(els.sliderWrapper, els.sliderFgSketch, els.sliderHandle);

  els.zoomInBtn.addEventListener('click', () => applyZoom(state.zoomLevel + 0.25));
  els.zoomOutBtn.addEventListener('click', () => applyZoom(state.zoomLevel - 0.25));
  els.zoomResetBtn.addEventListener('click', () => applyZoom(1.0));

  els.fsZoomInBtn.addEventListener('click', () => applyFsZoom(state.fsZoomLevel + 0.25));
  els.fsZoomOutBtn.addEventListener('click', () => applyFsZoom(state.fsZoomLevel - 0.25));
  els.fsZoomResetBtn.addEventListener('click', () => applyFsZoom(1.0));

  els.fullscreenPreviewBtn.addEventListener('click', () => {
    if (!state.lastGeneration) return;
    els.fullscreenModalSub.textContent = `Generation ${state.lastGeneration.image_id} • ${state.lastGeneration.resolution} PNG • ${state.lastGeneration.model_used}`;
    applyFsZoom(1.0);
    els.fullscreenPreviewDialog.showModal();
  });
}

function switchResultView(mode) {
  state.activeView = mode;
  els.viewSideBySideBtn.classList.toggle('active', mode === 'sideBySide');
  els.viewSliderBtn.classList.toggle('active', mode === 'slider');
  els.sideBySideView.style.display = mode === 'sideBySide' ? 'grid' : 'none';
  els.sliderCompareView.style.display = mode === 'slider' ? 'flex' : 'none';
}

function applyZoom(lvl) {
  state.zoomLevel = Math.max(0.5, Math.min(2.5, lvl));
  els.zoomLevelLabel.textContent = `${Math.round(state.zoomLevel * 100)}%`;
  [els.resultSketchImg, els.resultPhotoImg].forEach(im => {
    if (im) im.style.transform = `scale(${state.zoomLevel})`;
  });
}

function applyFsZoom(lvl) {
  state.fsZoomLevel = Math.max(0.5, Math.min(3.0, lvl));
  els.fsZoomLabel.textContent = `${Math.round(state.fsZoomLevel * 100)}%`;
  [els.fsSketchImg, els.fsPhotoImg].forEach(im => {
    if (im) im.style.transform = `scale(${state.fsZoomLevel})`;
  });
}

/* ==========================================================================
   HISTORY GALLERY & ACCESSIBLE DIALOGS
   ========================================================================== */
function initHistoryControls() {
  let timer = null;
  els.historySearchInput.addEventListener('input', () => {
    clearTimeout(timer);
    timer = setTimeout(loadHistory, 220);
  });
  els.historyDateFilter.addEventListener('change', loadHistory);
  els.clearHistoryFiltersBtn.addEventListener('click', () => {
    els.historySearchInput.value = '';
    els.historyDateFilter.value = '';
    loadHistory();
  });
  els.refreshHistoryBtn.addEventListener('click', loadHistory);

  els.confirmDeleteDialog.addEventListener('close', async () => {
    const val = els.confirmDeleteDialog.returnValue;
    const pendingId = els.confirmDeleteDialog.dataset.targetId;
    els.confirmDeleteDialog.returnValue = '';
    if (val === 'confirm' && pendingId) {
      await executeHistoryDelete(pendingId);
    }
  });
}

async function loadHistory() {
  els.refreshHistoryBtn.disabled = true;
  try {
    const params = new URLSearchParams();
    const q = els.historySearchInput.value.trim();
    const d = els.historyDateFilter.value.trim();
    if (q) params.set('q', q);
    if (d) params.set('date', d);

    const res = await fetch(`/api/history${params.toString() ? `?${params.toString()}` : ''}`);
    const items = await res.json();
    state.historyCache = Array.isArray(items) ? items : [];

    if (state.historyCache.length === 0) {
      els.historyContainer.innerHTML = `<div class="empty-state" style="grid-column:1/-1;"><h4>No Records Found</h4><p>${q || d ? 'No records match your search or date filter.' : 'Generate your first portrait in Studio to create history records.'}</p></div>`;
      return;
    }

    els.historyContainer.innerHTML = '';
    state.historyCache.forEach(item => {
      const card = document.createElement('article');
      card.className = 'history-card';
      card.innerHTML = `
        <div class="history-card-top">
          <span class="mono-pill">ID: ${item.id}</span>
          <span class="status-badge ${item.status === 'Success' ? '' : 'warn'}">${item.status}</span>
        </div>
        <div class="history-imgs">
          <img src="${item.sketch_url}" alt="Original sketch ${item.id}" loading="lazy">
          <img src="${item.photo_url}" alt="Generated portrait ${item.id}" loading="lazy">
        </div>
        <div class="history-meta-row">
          <span>${item.timestamp}</span>
          <span>${item.generation_time_ms} ms</span>
        </div>
        <span class="muted-note" title="${item.model_used || 'Pix2Pix U-Net'}" style="font-size:0.74rem;display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${item.model_used || 'Pix2Pix U-Net'} &bull; ${item.resolution} PNG</span>
        <div class="history-actions">
          <a href="${item.download_url}" class="btn btn-sm btn-primary">Download PNG</a>
          <a href="${item.sketch_download_url}" class="btn btn-sm btn-outline">Sketch</a>
          <button type="button" class="btn btn-sm btn-outline js-details-btn">Details</button>
          <button type="button" class="btn btn-sm btn-secondary js-regen-btn" ${item.can_regenerate ? '' : 'disabled'}>Regenerate</button>
          <a href="${item.report_url}" class="btn btn-sm btn-secondary">PDF</a>
          <button type="button" class="btn btn-sm btn-danger js-delete-btn">Delete</button>
        </div>
      `;

      card.querySelector('.js-details-btn').addEventListener('click', () => openHistoryDetailsModal(item));
      card.querySelector('.js-regen-btn').addEventListener('click', () => regenerateHistoryRecord(item));
      card.querySelector('.js-delete-btn').addEventListener('click', () => {
        els.confirmDeleteDialog.dataset.targetId = item.id;
        els.confirmDeleteMessage.textContent = `Delete generation record "${item.id}" (${item.timestamp}) and its PNG files from disk?`;
        els.confirmDeleteDialog.showModal();
      });
      els.historyContainer.appendChild(card);
    });
  } catch (e) {
    els.historyContainer.innerHTML = '<div class="empty-state" style="grid-column:1/-1;"><p>Failed to connect to /api/history.</p></div>';
  } finally {
    els.refreshHistoryBtn.disabled = false;
  }
}

async function executeHistoryDelete(imageId) {
  try {
    const res = await fetch(`/api/history/${encodeURIComponent(imageId)}`, { method: 'DELETE' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Delete failed.');
    if (state.lastGeneration && state.lastGeneration.image_id === imageId) {
      state.lastGeneration = null;
      resetStudioWorkspace();
    }
    if (state.demoLastResult && state.demoLastResult.image_id === imageId) {
      state.demoLastResult = null;
    }
    showToast(`Deleted record ${imageId}.`, 'success');
    loadHistory();
  } catch (err) {
    showToast(`Delete error: ${err.message}`, 'error');
  }
}

async function regenerateHistoryRecord(item) {
  try {
    const res = await fetch(`/api/regenerate/${encodeURIComponent(item.id)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: state.selectedModel })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Regeneration failed.');
    if (els.historyDetailsDialog.open) els.historyDetailsDialog.close();
    state.lastGeneration = data;
    renderStudioSuccess(data);
    setActivePage('studio');
    showToast(`Regenerated ${item.id} -> new ID ${data.image_id}`, 'success');
  } catch (err) {
    showToast(`Regeneration error: ${err.message}`, 'error');
  }
}

function openHistoryDetailsModal(item) {
  els.modalGenId.textContent = `Generation ID: ${item.id} • ${item.timestamp}`;
  els.modalSketchImg.src = item.sketch_url;
  els.modalPhotoImg.src = item.photo_url;

  const prep = item.preprocessing_details || {};
  els.modalMetaGrid.innerHTML = `
    <div class="modal-meta-item"><strong>Status</strong>${item.status}</div>
    <div class="modal-meta-item"><strong>Source Type</strong>${item.source_type || 'upload'}</div>
    <div class="modal-meta-item"><strong>Model</strong>${item.model_used || 'Pix2Pix U-Net'}</div>
    <div class="modal-meta-item"><strong>Architecture</strong>${item.architecture || '--'}</div>
    <div class="modal-meta-item"><strong>Output Format</strong>${item.resolution || '256x256'} (${item.output_format || 'PNG'})</div>
    <div class="modal-meta-item"><strong>Latency</strong>${item.generation_time_ms} ms</div>
    <div class="modal-meta-item"><strong>Preprocessing</strong>${prep.model_input_dimensions || '256x256x3'} ${prep.normalization_range || '[-1, 1]'}</div>
    <div class="modal-meta-item"><strong>Original Size</strong>${prep.original_dimensions || '256x256'}</div>
  `;

  renderQualityMetrics(item.quality_analysis, els.modalQualityPanel, els.modalQaGrid, null);
  els.modalLimitations.textContent = `Limitations: ${item.limitations || ''}`;
  els.modalRegenerateBtn.disabled = !item.can_regenerate;
  els.modalRegenerateBtn.onclick = () => regenerateHistoryRecord(item);
  els.modalDownloadPhotoBtn.href = item.download_url;
  els.modalDownloadSketchBtn.href = item.sketch_download_url;
  els.modalDownloadReportBtn.href = item.report_url;

  els.historyDetailsDialog.showModal();
}

/* ==========================================================================
   ANALYTICS & MONITORING DASHBOARD (STRICTLY AUTHENTIC DATA)
   ========================================================================== */
if (els.refreshAnalyticsBtn) {
  els.refreshAnalyticsBtn.addEventListener('click', loadAnalyticsDashboard);
}

async function loadAnalyticsDashboard() {
  try {
    const [anRes, trRes, prRes, evRes] = await Promise.all([
      fetch('/api/analytics'),
      fetch('/api/training/history'),
      fetch('/api/training/previews'),
      fetch('/api/evaluation')
    ]);
    const an = await anRes.json();
    const tr = await trRes.json();
    const pr = await prRes.json();
    const ev = await evRes.json();

    const t = an.totals || {};
    document.getElementById('anTotalGen').textContent = t.total_generations ?? 0;
    document.getElementById('anSuccessGen').textContent = t.successful_generations ?? 0;
    document.getElementById('anSuccessRateSub').textContent = t.success_rate_pct != null ? `${t.success_rate_pct}% success rate` : 'No attempts yet';
    document.getElementById('anFailedGen').textContent = t.failed_generations ?? 0;
    document.getElementById('anAvgLatency').textContent = t.avg_processing_ms != null ? `${t.avg_processing_ms} ms` : 'Unavailable';
    document.getElementById('anLatencyRange').textContent = t.min_processing_ms != null ? `Min ${t.min_processing_ms} ms / Max ${t.max_processing_ms} ms` : 'Run synthesis first';
    document.getElementById('anDatasetCount').textContent = t.raw_cufs_paired ?? '--';

    const p2pOk = an.models?.pix2pix?.loaded;
    const fgOk = an.models?.facegan?.loaded || an.models?.facegan?.checkpoint_exists;
    document.getElementById('anModelAvail').textContent = `${(p2pOk ? 1 : 0) + (fgOk ? 1 : 0)} / 2 Ready`;
    document.getElementById('anModelAvailSub').textContent = `Pix2Pix: ${p2pOk ? 'Loaded' : 'Missing'} • FaceGAN: ${fgOk ? 'Ready' : 'Missing'}`;

    renderLatencyTrendChart(an.latency_series || []);
    renderQualityTrendChart(an.quality_series || []);
    renderAnalyticsBreakdown(an);
    renderMonitoringCards(tr.monitoring);

    if (tr.history && tr.history.length > 0) {
      document.getElementById('kpiEpochsBadge').textContent = `${tr.history.length} Base + ${(tr.v2_history || []).length} v2 Ep`;
      renderFaceGanLossChart(tr.history);
      document.getElementById('trainingChartNote').textContent = `Genuine epochs from training_history.json. (Pix2Pix 100-epoch notebook did not export JSON losses.)`;
    }

    renderValidationPills(pr.previews || []);
    renderEvaluationSection(ev);
  } catch (err) {
    showToast(`Analytics load error: ${err.message}`, 'error');
  }
}

function renderLatencyTrendChart(series) {
  const svg = document.getElementById('latencyTrendChart');
  if (!svg) return;
  if (!series || series.length === 0) {
    svg.innerHTML = `<text x="300" y="110" text-anchor="middle" fill="#94A3B8" font-size="13">No generation latency runs logged yet.</text>`;
    return;
  }

  const w = 600, h = 220, padL = 44, padR = 20, padT = 20, padB = 30;
  const maxVal = Math.max(...series.map(d => d.generation_time_ms), 50) * 1.15;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  const stepX = series.length > 1 ? plotW / (series.length - 1) : plotW / 2;

  let lines = '';
  for (let i = 0; i <= 4; i++) {
    const val = (maxVal * i) / 4;
    const y = h - padB - (val / maxVal) * plotH;
    lines += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="rgba(148,163,184,0.18)" />`;
    lines += `<text x="${padL - 6}" y="${y + 4}" text-anchor="end" fill="#94A3B8" font-size="10">${Math.round(val)}</text>`;
  }

  const pts = series.map((d, i) => {
    const x = series.length > 1 ? padL + i * stepX : w / 2;
    const y = h - padB - (d.generation_time_ms / maxVal) * plotH;
    return `${x},${y}`;
  }).join(' ');

  const circles = series.map((d, i) => {
    const x = series.length > 1 ? padL + i * stepX : w / 2;
    const y = h - padB - (d.generation_time_ms / maxVal) * plotH;
    return `<circle cx="${x}" cy="${y}" r="3.6" fill="#A78BFA"><title>${d.id}: ${d.generation_time_ms} ms (${d.model_id})</title></circle>`;
  }).join('');

  svg.innerHTML = `${lines}<polyline fill="none" stroke="#4F7CFF" stroke-width="2.5" points="${pts}" />${circles}`;
}

function renderQualityTrendChart(series) {
  const svg = document.getElementById('qualityTrendChart');
  if (!svg) return;
  if (!series || series.length === 0) {
    svg.innerHTML = `<text x="300" y="110" text-anchor="middle" fill="#94A3B8" font-size="13">No quality measurements logged yet.</text>`;
    return;
  }

  const w = 600, h = 220, padL = 48, padR = 20, padT = 20, padB = 30;
  const maxSharp = Math.max(...series.map(d => d.output_sharpness), 100) * 1.15;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  const barW = Math.max(8, Math.min(26, (plotW / series.length) * 0.6));

  let out = '';
  for (let i = 0; i <= 4; i++) {
    const val = (maxSharp * i) / 4;
    const y = h - padB - (val / maxSharp) * plotH;
    out += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="rgba(148,163,184,0.18)" />`;
    out += `<text x="${padL - 6}" y="${y + 4}" text-anchor="end" fill="#94A3B8" font-size="10">${Math.round(val)}</text>`;
  }

  series.forEach((d, i) => {
    const x = padL + (i + 0.5) * (plotW / series.length) - barW / 2;
    const bh = (d.output_sharpness / maxSharp) * plotH;
    const y = h - padB - bh;
    out += `<rect x="${x}" y="${y}" width="${barW}" height="${bh}" rx="3" fill="#7551F5"><title>${d.id}: Laplacian=${d.output_sharpness}, Contrast=${d.output_contrast}</title></rect>`;
  });
  svg.innerHTML = out;
}

function renderAnalyticsBreakdown(an) {
  const box = document.getElementById('analyticsBreakdownBody');
  if (!box) return;
  const t = an.totals || {};
  const totalAttempts = t.total_attempts || 0;
  if (totalAttempts === 0) {
    box.innerHTML = '<div class="empty-state"><p>Generate at least one portrait to see success, model, and source distributions.</p></div>';
    return;
  }

  const barRow = (label, count, max) => {
    const pct = max > 0 ? Math.round((count / max) * 100) : 0;
    return `
      <div class="breakdown-bar-row">
        <div class="breakdown-label-row"><span>${label}</span><strong>${count} (${pct}%)</strong></div>
        <div class="breakdown-track"><div class="breakdown-fill" style="width:${pct}%;"></div></div>
      </div>
    `;
  };

  let html = barRow('Successful Generations', t.successful_generations || 0, totalAttempts);
  html += barRow('Failed / Invalid Attempts', t.failed_generations || 0, totalAttempts);
  Object.entries(an.by_model || {}).forEach(([k, v]) => {
    html += barRow(`Model: ${k}`, v, t.successful_generations || totalAttempts);
  });
  Object.entries(an.by_source || {}).forEach(([k, v]) => {
    html += barRow(`Source: ${k}`, v, t.successful_generations || totalAttempts);
  });
  box.innerHTML = html;
}

function renderFaceGanLossChart(history) {
  const svg = document.getElementById('lossSvgChart');
  if (!svg || history.length === 0) return;
  const w = 600, h = 220, padL = 44, padR = 20, padT = 20, padB = 28;
  const maxVal = Math.max(...history.map(x => Math.max(x.g_loss, x.l1_loss)), 5) * 1.1;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  const toXY = (i, v) => `${padL + (history.length > 1 ? (i * plotW) / (history.length - 1) : plotW / 2)},${h - padB - (v / maxVal) * plotH}`;

  const gPts = history.map((d, i) => toXY(i, d.g_loss)).join(' ');
  const l1Pts = history.map((d, i) => toXY(i, d.l1_loss)).join(' ');
  const dPts = history.map((d, i) => toXY(i, d.d_loss * 15)).join(' ');
  svg.innerHTML = `
    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${h - padB}" stroke="rgba(148,163,184,0.25)"/>
    <line x1="${padL}" y1="${h - padB}" x2="${w - padR}" y2="${h - padB}" stroke="rgba(148,163,184,0.25)"/>
    <polyline fill="none" stroke="#7551F5" stroke-width="2.5" points="${gPts}"/>
    <polyline fill="none" stroke="#4F7CFF" stroke-width="2" points="${l1Pts}"/>
    <polyline fill="none" stroke="#10B981" stroke-width="2" points="${dPts}"/>
  `;
}

function renderMonitoringCards(mon) {
  const grid = document.getElementById('modelMonitoringGrid');
  const badge = document.getElementById('monitoringLatencyBadge');
  if (!grid || !mon) return;
  const lat = mon.runtime_latency || {};
  const avgVal = lat.avg_latency_ms ?? lat.avg_ms;
  const runCount = lat.total_generations ?? lat.total_measured_runs ?? 0;
  if (badge) badge.textContent = avgVal != null ? `Avg ${avgVal} ms (${runCount} runs)` : 'No runs measured';

  grid.innerHTML = '';
  [{ title: 'Pix2Pix CUFS Baseline', info: mon.pix2pix }, { title: 'Sketch2Vision-FaceGAN', info: mon.facegan }].forEach(({ title, info }) => {
    if (!info) return;
    const isAvailable = info.checkpoint_exists ?? info.available ?? false;
    const statusLabel = info.loaded ? 'Loaded & Ready' : (isAvailable ? 'Available (Lazy)' : 'Weights Missing');
    const cls = info.loaded ? '' : (isAvailable ? 'warn' : 'err');
    const ckpt = info.checkpoint_name || info.checkpoint || info.model_path || '--';
    const dims = info.input_resolution || info.input_dimensions || '256x256x3';
    const card = document.createElement('div');
    card.className = 'monitoring-card';
    card.innerHTML = `
      <div class="history-card-top"><strong>${title}</strong><span class="status-badge ${cls}">${statusLabel}</span></div>
      <div class="monitoring-kv"><span>Architecture</span><strong>${info.architecture || '--'}</strong></div>
      <div class="monitoring-kv"><span>Input Dims</span><strong>${dims}</strong></div>
      <div class="monitoring-kv"><span>Parameters</span><strong>${info.parameters ? `${(info.parameters / 1e6).toFixed(2)}M` : 'Lazy Load'}</strong></div>
      <div class="monitoring-kv"><span>Checkpoint</span><strong>${ckpt}</strong></div>
    `;
    grid.appendChild(card);
  });
}

function renderValidationPills(previews) {
  const pills = document.getElementById('epochPills');
  const img = document.getElementById('tripletImg');
  const cap = document.getElementById('tripletCaption');
  if (!pills || !img || previews.length === 0) return;

  pills.innerHTML = '';
  previews.forEach((p, idx) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = `chip-btn ${idx === previews.length - 1 ? 'active' : ''}`;
    b.textContent = `Ep ${p.epoch}`;
    b.addEventListener('click', () => {
      pills.querySelectorAll('.chip-btn').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      img.src = p.url;
      cap.textContent = `Epoch ${p.epoch} (${p.source}): Sketch | Ground Truth | Generated Output`;
    });
    pills.appendChild(b);
  });
  const latest = previews[previews.length - 1];
  img.src = latest.url;
  cap.textContent = `Epoch ${latest.epoch} (${latest.source}): Sketch | Ground Truth | Generated Output`;
}

function renderEvaluationSection(evalData) {
  const summaryRow = document.getElementById('evalSummaryRow');
  const tbody = document.getElementById('evalTableBody');
  const fidBadge = document.getElementById('evalFidBadge');
  if (!tbody) return;
  const ev = evalData && evalData.evaluation;
  if (!ev || evalData.status !== 'success') {
    tbody.innerHTML = '<tr><td colspan="6">Evaluation not computed yet. Run evaluate_facegan.py on dataset_facegan/test.</td></tr>';
    return;
  }
  if (fidBadge) fidBadge.textContent = evalData.fid_implemented ? 'FID Available' : 'FID: Not Implemented';
  if (summaryRow) {
    summaryRow.innerHTML = `<p class="muted-note" style="margin-bottom:0.75rem;">Mean PSNR: <strong>${ev.mean_psnr_db.toFixed(2)} dB</strong> &bull; Mean SSIM: <strong>${ev.mean_ssim.toFixed(4)}</strong> &bull; Mean Landmark NME: <strong>${ev.mean_landmark_nme.toFixed(4)}</strong> (${ev.evaluation_dataset})</p>`;
  }
  tbody.innerHTML = (ev.test_records || []).map(r => `
    <tr>
      <td><strong>${r.identity}</strong></td>
      <td>${r.psnr.toFixed(2)}</td>
      <td>${r.ssim.toFixed(4)}</td>
      <td>${r.landmark_nme.toFixed(4)}</td>
      <td>${r.edge_correlation.toFixed(4)}</td>
      <td>${r.latency_ms}</td>
    </tr>
  `).join('');
}

/* ==========================================================================
   DATASET EXPLORER
   ========================================================================== */
function initDatasetControls() {
  if (els.refreshDatasetBtn) els.refreshDatasetBtn.addEventListener('click', loadDatasetExplorer);
  if (els.datasetSplitSelect) els.datasetSplitSelect.addEventListener('change', loadDatasetExplorer);
  if (els.datasetSearchInput) {
    let t = null;
    els.datasetSearchInput.addEventListener('input', () => {
      clearTimeout(t);
      t = setTimeout(loadDatasetExplorer, 220);
    });
  }
}

async function loadDatasetExplorer() {
  const split = els.datasetSplitSelect.value || 'raw_cufs';
  const q = els.datasetSearchInput.value.trim();
  try {
    const params = new URLSearchParams({ split });
    if (q) params.set('q', q);
    const res = await fetch(`/api/dataset/samples?${params.toString()}`);
    const data = await res.json();

    els.datasetActiveSplitLabel.textContent = data.split_label || split;
    els.datasetCountBadge.textContent = `${data.total_matched || 0} samples`;

    if (els.datasetStatsGrid && data.stats) {
      els.datasetStatsGrid.innerHTML = Object.entries(data.stats).map(([k, st]) => `
        <div class="stat-card">
          <span class="stat-label">${st.label}</span>
          <span class="stat-value ${k === split ? 'gradient-text' : ''}">${st.sketches}</span>
          <span class="stat-sub">${st.photos} photos &bull; ${st.paired} paired</span>
        </div>
      `).join('');
    }

    state.datasetCache = data.samples || [];
    if (state.datasetCache.length === 0) {
      els.datasetGalleryGrid.innerHTML = '<div class="empty-state" style="grid-column:1/-1;"><p>No samples matched this split and search query.</p></div>';
      return;
    }

    els.datasetGalleryGrid.innerHTML = '';
    state.datasetCache.forEach((s, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `dataset-card ${idx === 0 ? 'active' : ''}`;
      btn.innerHTML = `
        <img src="${s.sketch_url}" alt="${s.identity}" loading="lazy">
        <strong style="font-size:0.72rem;font-family:'JetBrains Mono',monospace;">${s.identity}</strong>
        <span style="font-size:0.65rem;color:var(--text-secondary);">${s.sketch_dimensions || '--'}</span>
      `;
      btn.addEventListener('click', () => {
        els.datasetGalleryGrid.querySelectorAll('.dataset-card').forEach(x => x.classList.remove('active'));
        btn.classList.add('active');
        renderDatasetInspector(s);
      });
      els.datasetGalleryGrid.appendChild(btn);
    });
    renderDatasetInspector(state.datasetCache[0]);
  } catch (err) {
    els.datasetGalleryGrid.innerHTML = '<div class="empty-state" style="grid-column:1/-1;"><p>Failed to load dataset files.</p></div>';
  }
}

function renderDatasetInspector(sample) {
  state.selectedDatasetSample = sample;
  els.datasetInspectorBody.innerHTML = `
    <div class="dataset-pair-grid">
      <div class="dataset-pair-col">
        <span class="pane-tag">Sketch (${sample.sketch_dimensions || '--'})</span>
        <img src="${sample.sketch_url}" alt="Dataset sketch ${sample.identity}">
      </div>
      <div class="dataset-pair-col">
        <span class="pane-tag accent">Reference Photo (${sample.photo_dimensions || 'N/A'})</span>
        ${sample.has_paired_photo ? `<img src="${sample.photo_url}" alt="Reference photo ${sample.identity}">` : '<p class="muted-note">No paired reference photo in this split.</p>'}
      </div>
    </div>
    <div class="monitoring-card">
      <div class="monitoring-kv"><span>Sample Identity</span><strong>${sample.identity}</strong></div>
      <div class="monitoring-kv"><span>Split</span><strong>${sample.split_label}</strong></div>
      <div class="monitoring-kv"><span>Sketch Dimensions</span><strong>${sample.sketch_dimensions || '--'} px</strong></div>
      <div class="monitoring-kv"><span>Photo Dimensions</span><strong>${sample.photo_dimensions || '--'} px</strong></div>
      <div class="monitoring-kv"><span>Sketch Filename</span><strong>${sample.sketch_filename}</strong></div>
    </div>
    <div style="margin-top:0.85rem;">
      <button type="button" class="btn btn-primary btn-sm" id="loadDatasetSampleBtn">Load Sketch into Studio</button>
    </div>
  `;

  document.getElementById('loadDatasetSampleBtn').addEventListener('click', async () => {
    try {
      const r = await fetch(sample.sketch_url);
      const blob = await r.blob();
      const f = new File([blob], sample.sketch_filename, { type: blob.type || 'image/jpeg' });
      setActivePage('studio');
      setInputMode('upload');
      handleUploadedFile(f);
      showToast(`Loaded "${sample.identity}" into Studio`, 'success');
    } catch (e) {
      showToast('Failed to transfer dataset image to Studio.', 'error');
    }
  });
}

/* ==========================================================================
   REPORT CENTER (INLINE PREVIEW + PDF DOWNLOAD)
   ========================================================================== */
function initReportCenter() {
  if (els.refreshReportsBtn) els.refreshReportsBtn.addEventListener('click', loadReportCenter);
  if (els.reportSearchInput) {
    let t = null;
    els.reportSearchInput.addEventListener('input', () => {
      clearTimeout(t);
      t = setTimeout(() => renderReportList(els.reportSearchInput.value.trim().toLowerCase()), 180);
    });
  }
}

async function loadReportCenter() {
  try {
    const res = await fetch('/api/history');
    const items = await res.json();
    state.historyCache = Array.isArray(items) ? items : [];
    renderReportList(els.reportSearchInput ? els.reportSearchInput.value.trim().toLowerCase() : '');
  } catch (e) {
    els.reportsList.innerHTML = '<div class="empty-state"><p>Failed to load saved generations for reporting.</p></div>';
  }
}

function renderReportList(q = '') {
  const list = state.historyCache.filter(item => {
    if (!q) return true;
    return `${item.id} ${item.model_used} ${item.timestamp}`.toLowerCase().includes(q);
  });
  els.reportsCountBadge.textContent = `${list.length} records`;

  if (list.length === 0) {
    els.reportsList.innerHTML = '<div class="empty-state"><p>No generation records available for PDF reporting.</p></div>';
    els.reportPreviewContainer.innerHTML = '<div class="empty-state"><p>Generate a portrait first to preview and download its academic PDF report.</p></div>';
    els.reportCenterDownloadBtn.disabled = true;
    return;
  }

  els.reportsList.innerHTML = '';
  list.forEach((item, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `report-list-item ${idx === 0 ? 'active' : ''}`;
    btn.innerHTML = `
      <img src="${item.photo_url}" alt="Portrait ${item.id}">
      <div style="min-width:0;">
        <strong style="display:block;font-size:0.82rem;">Report #${item.id}</strong>
        <span class="muted-note" style="font-size:0.72rem;">${item.timestamp} &bull; ${item.generation_time_ms} ms</span>
      </div>
    `;
    btn.addEventListener('click', () => {
      els.reportsList.querySelectorAll('.report-list-item').forEach(x => x.classList.remove('active'));
      btn.classList.add('active');
      renderInlineAcademicReport(item);
    });
    els.reportsList.appendChild(btn);
  });
  renderInlineAcademicReport(list[0]);
}

function renderInlineAcademicReport(item) {
  state.selectedReportRecord = item;
  els.reportCenterDownloadBtn.disabled = false;
  els.reportCenterDownloadBtn.onclick = () => { window.location.href = item.report_url || `/api/report/${item.id}`; };

  const qa = item.quality_analysis || {};
  const sk = qa.input_sketch || {};
  const ph = qa.generated_portrait || {};
  const prep = item.preprocessing_details || {};

  els.reportPreviewContainer.innerHTML = `
    <div class="academic-report-sheet">
      <div class="academic-sheet-top">
        <div>
          <h4>Sketch2Vision AI — Academic Synthesis Report</h4>
          <small style="color:#475569;">From Sketch to Vision &bull; Conditional GAN Evaluation</small>
        </div>
        <div style="text-align:right;font-size:0.76rem;color:#475569;white-space:nowrap;flex-shrink:0;">
          <div><strong>ID:</strong> ${item.id}</div>
          <div><strong>Date:</strong> ${item.timestamp}</div>
        </div>
      </div>

      <p style="font-size:0.82rem;margin:0 0 0.7rem;">
        <strong>Model:</strong> ${item.model_used || 'Pix2Pix U-Net'} (${item.architecture || 'cGAN'}) &bull;
        <strong>Duration:</strong> ${item.generation_time_ms} ms &bull;
        <strong>Dimensions:</strong> ${item.resolution} (${item.output_format})
      </p>

      <div class="academic-sheet-grid">
        <div style="text-align:center;">
          <div style="font-size:0.75rem;font-weight:700;color:#7551F5;margin-bottom:0.35rem;">Original Input Sketch</div>
          <img src="${item.sketch_url}" alt="Sketch ${item.id}">
        </div>
        <div style="text-align:center;">
          <div style="font-size:0.75rem;font-weight:700;color:#1E3A8A;margin-bottom:0.35rem;">Generated Portrait</div>
          <img src="${item.photo_url}" alt="Portrait ${item.id}">
        </div>
      </div>

      <table class="data-table" style="color:#0F172A;margin-bottom:0.75rem;">
        <thead>
          <tr style="background:#F1F5F9;">
            <th style="color:#1E3A8A;">Pixel Quality Metric (Not AI Accuracy)</th>
            <th style="color:#1E3A8A;">Input Sketch</th>
            <th style="color:#1E3A8A;">Generated Portrait</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>Laplacian Sharpness</td><td>${sk.sharpness_laplacian ?? '--'} (${sk.blur_status ?? '--'})</td><td>${ph.sharpness_laplacian ?? '--'} (${ph.blur_status ?? '--'})</td></tr>
          <tr><td>Brightness Mean</td><td>${sk.brightness_mean ?? '--'} (${sk.brightness_pct ?? '--'}%)</td><td>${ph.brightness_mean ?? '--'} (${ph.brightness_pct ?? '--'}%)</td></tr>
          <tr><td>Contrast Std Dev</td><td>${sk.contrast_std ?? '--'}</td><td>${ph.contrast_std ?? '--'}</td></tr>
          <tr><td>Dimensions &amp; Size</td><td>${sk.dimensions ?? prep.original_dimensions ?? '--'} | ${sk.file_size_kb ?? '--'} KB</td><td>${ph.dimensions ?? item.resolution} | ${ph.file_size_kb ?? '--'} KB</td></tr>
        </tbody>
      </table>

      <p style="font-size:0.8rem;margin:0 0 0.5rem;"><strong>Technical Observations:</strong> ${item.technical_observations || 'Generated cleanly via TensorFlow/Keras evaluation forward pass.'}</p>
      <p style="font-size:0.77rem;color:#92400E;background:#FFFBEB;padding:0.55rem;border-radius:6px;border:1px solid #F59E0B;margin:0;"><strong>Limitations:</strong> ${item.limitations || '256x256 native resolution trained on CUFS frontal portraits.'}</p>
    </div>
  `;
}

/* ==========================================================================
   COMPETITION DEMO MODE (10 LIVE SLIDES WITH REAL GENERATION & COMPARISON)
   ========================================================================== */
const DEMO_SLIDES = [
  { num: 1, title: 'Sketch2Vision AI — From Sketch to Vision', eyebrow: 'Introduction' },
  { num: 2, title: 'The Facial Sketch-to-Photo Problem', eyebrow: 'Problem Statement' },
  { num: 3, title: 'Proposed End-to-End cGAN Studio Solution', eyebrow: 'Proposed Solution' },
  { num: 4, title: 'Deep Learning cGAN Architecture', eyebrow: 'AI Architecture' },
  { num: 5, title: 'Live Input Acquisition (CUFS or Sketch Upload)', eyebrow: 'Live Demo Step 1' },
  { num: 6, title: 'Real-Time Conditional GAN Synthesis', eyebrow: 'Live Demo Step 2' },
  { num: 7, title: 'Interactive Before / After Inspection', eyebrow: 'Live Demo Step 3' },
  { num: 8, title: 'CUFS Paired Sketch-Photo Dataset', eyebrow: 'Dataset Overview' },
  { num: 9, title: 'Trained Models & Quantitative Evaluation', eyebrow: 'Model Benchmarks' },
  { num: 10, title: 'Observed Results & Honest Limitations', eyebrow: 'Conclusion' }
];

function initDemoMode() {
  if (!els.demoPrevBtn || !els.demoNextBtn) return;

  els.demoSlideTotal.textContent = String(DEMO_SLIDES.length);
  els.demoStepDots.innerHTML = '';
  DEMO_SLIDES.forEach((s, idx) => {
    const dot = document.createElement('button');
    dot.type = 'button';
    dot.className = 'demo-dot';
    dot.textContent = String(s.num);
    dot.title = s.title;
    dot.addEventListener('click', () => {
      state.demoSlideIndex = idx;
      renderDemoSlide();
    });
    els.demoStepDots.appendChild(dot);
  });

  els.demoPrevBtn.addEventListener('click', () => {
    if (state.demoSlideIndex > 0) {
      state.demoSlideIndex--;
      renderDemoSlide();
    }
  });
  els.demoNextBtn.addEventListener('click', () => {
    if (state.demoSlideIndex < DEMO_SLIDES.length - 1) {
      state.demoSlideIndex++;
      renderDemoSlide();
    }
  });

  if (els.demoFullscreenToggleBtn) {
    els.demoFullscreenToggleBtn.addEventListener('click', () => {
      if (!document.fullscreenElement) {
        els.demoStageShell.requestFullscreen?.().catch(() => {});
      } else {
        document.exitFullscreen?.().catch(() => {});
      }
    });
  }

  document.addEventListener('keydown', (e) => {
    if (state.activePage !== 'demo') return;
    if (e.target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
    if (e.key === 'ArrowRight' && state.demoSlideIndex < DEMO_SLIDES.length - 1) {
      state.demoSlideIndex++;
      renderDemoSlide();
    } else if (e.key === 'ArrowLeft' && state.demoSlideIndex > 0) {
      state.demoSlideIndex--;
      renderDemoSlide();
    }
  });
}

async function renderDemoSlide() {
  const idx = state.demoSlideIndex;
  const meta = DEMO_SLIDES[idx];
  els.demoSlideNum.textContent = String(meta.num);
  els.demoProgressFill.style.width = `${((idx + 1) / DEMO_SLIDES.length) * 100}%`;
  els.demoPrevBtn.disabled = idx === 0;
  els.demoNextBtn.disabled = idx === DEMO_SLIDES.length - 1;
  els.demoStepDots.querySelectorAll('.demo-dot').forEach((d, i) => d.classList.toggle('active', i === idx));

  const vp = els.demoSlideViewport;

  if (meta.num === 1) {
    vp.innerHTML = `
      <span class="demo-slide-eyebrow">Slide 1 &bull; ${meta.eyebrow}</span>
      <h3>${meta.title}</h3>
      <p class="hero-desc">An interactive Conditional GAN platform that translates human facial sketches into 256×256 RGB portraits with training-matched preprocessing, live quality telemetry, and automated academic PDF reporting.</p>
      <div class="stat-grid">
        <div class="stat-card"><span class="stat-label">Core Task</span><span class="stat-value">Sketch &rarr; Photo</span><span class="stat-sub">Image-to-Image Translation</span></div>
        <div class="stat-card"><span class="stat-label">Backend</span><span class="stat-value">Flask + TF</span><span class="stat-sub">Python 3.11 / TensorFlow 2.21</span></div>
        <div class="stat-card"><span class="stat-label">Output</span><span class="stat-value">256 × 256</span><span class="stat-sub">Lossless PNG + PDF Export</span></div>
      </div>
    `;
  } else if (meta.num === 2) {
    vp.innerHTML = `
      <span class="demo-slide-eyebrow">Slide 2 &bull; ${meta.eyebrow}</span>
      <h3>${meta.title}</h3>
      <div class="arch-specs-grid">
        <div class="monitoring-card"><strong>Ill-Posed Structural Reconstruction</strong><p class="muted-note">Sketches capture coarse contours without skin color, illumination, or iris micro-texture.</p></div>
        <div class="monitoring-card"><strong>Blur &amp; Domain Shift Challenges</strong><p class="muted-note">Pure pixel-L1 objectives blur skin, while external drawings differ from studio CUFS paper tones.</p></div>
      </div>
    `;
  } else if (meta.num === 3) {
    vp.innerHTML = `
      <span class="demo-slide-eyebrow">Slide 3 &bull; ${meta.eyebrow}</span>
      <h3>${meta.title}</h3>
      <div class="workflow-strip">
        <div class="wf-node"><span>01</span><strong>Canvas / Upload / CUFS</strong><small>Validated formats &amp; EXIF</small></div>
        <div class="wf-node"><span>02</span><strong>White-Padded RGB</strong><small>256×256 normalized [-1,1]</small></div>
        <div class="wf-node active"><span>03</span><strong>U-Net Generator</strong><small>Pix2Pix &amp; FaceGAN models</small></div>
        <div class="wf-node"><span>04</span><strong>QA + PDF Report</strong><small>Pixel metrics &amp; white A4 export</small></div>
      </div>
    `;
  } else if (meta.num === 4) {
    vp.innerHTML = `
      <span class="demo-slide-eyebrow">Slide 4 &bull; ${meta.eyebrow}</span>
      <h3>${meta.title}</h3>
      <div class="arch-specs-grid">
        <div class="monitoring-card">
          <strong>Pix2Pix cGAN Baseline (Default)</strong>
          <p class="muted-note">4-Level U-Net Generator (6.17M params) + 70×70 PatchGAN ([256,256,6] &rarr; [30,30,1]) trained 100 epochs on CUFS.</p>
        </div>
        <div class="monitoring-card">
          <strong>Sketch2Vision-FaceGAN v2</strong>
          <p class="muted-note">6-Level Res-UNet + Residual Bottleneck (33.97M params) + 70×70 PatchGAN with Adversarial + L1 + Sobel Edge + Laplacian losses.</p>
        </div>
      </div>
    `;
  } else if (meta.num === 5) {
    vp.innerHTML = `
      <span class="demo-slide-eyebrow">Slide 5 &bull; ${meta.eyebrow}</span>
      <h3>Select a CUFS Sample or Upload a Sketch for Live Synthesis</h3>
      <div style="display:flex;flex-wrap:wrap;gap:0.75rem;align-items:center;">
        <input type="file" id="demoUploadInput" accept="image/png,image/jpeg,image/webp" class="ui-input" style="max-width:300px;">
        <span class="mono-pill" id="demoSelectedLabel">${state.demoSketchInput ? state.demoSketchInput.label : 'None selected yet'}</span>
      </div>
      <div class="samples-grid" id="demoSamplePickerGrid"><p class="muted-note">Loading CUFS samples...</p></div>
    `;
    const r = await fetch('/api/samples');
    const d = await r.json();
    if (state.demoSlideIndex !== idx || state.activePage !== 'demo') return;
    const grid = document.getElementById('demoSamplePickerGrid');
    const lbl = document.getElementById('demoSelectedLabel');
    const up = document.getElementById('demoUploadInput');
    if (!grid) return;
    grid.innerHTML = '';
    (d.samples || []).slice(0, 12).forEach(s => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = `sample-item ${state.demoSketchInput?.sampleId === s.id ? 'selected' : ''}`;
      b.innerHTML = `<img src="${s.preview}" alt="${s.id}">`;
      b.addEventListener('click', () => {
        grid.querySelectorAll('.sample-item').forEach(x => x.classList.remove('selected'));
        b.classList.add('selected');
        state.demoSketchInput = { type: 'sample', sampleId: s.id, previewUrl: s.preview, label: `CUFS: ${s.filename}` };
        if (lbl) lbl.textContent = state.demoSketchInput.label;
      });
      grid.appendChild(b);
    });
    if (!state.demoSketchInput && d.samples && d.samples[0]) {
      const first = d.samples[0];
      state.demoSketchInput = { type: 'sample', sampleId: first.id, previewUrl: first.preview, label: `CUFS: ${first.filename}` };
      if (lbl) lbl.textContent = state.demoSketchInput.label;
      grid.firstChild?.classList.add('selected');
    }
    if (up) {
      up.addEventListener('change', (ev) => {
        const file = ev.target.files?.[0];
        if (!file) return;
        state.demoSketchInput = { type: 'upload', file, previewUrl: URL.createObjectURL(file), label: `Upload: ${file.name}` };
        if (lbl) lbl.textContent = state.demoSketchInput.label;
      });
    }
  } else if (meta.num === 6) {
    const chosen = state.demoSketchInput;
    vp.innerHTML = `
      <span class="demo-slide-eyebrow">Slide 6 &bull; ${meta.eyebrow}</span>
      <h3>Live Conditional GAN Inference</h3>
      <div style="display:flex;flex-wrap:wrap;gap:1.25rem;align-items:center;">
        <div>
          <span class="pane-tag">Selected Input</span>
          <div style="margin-top:0.35rem;"><img src="${chosen ? chosen.previewUrl : ''}" alt="Demo input" style="width:160px;height:160px;object-fit:contain;background:#fff;border-radius:8px;"></div>
        </div>
        <div style="flex:1;min-width:220px;">
          <p class="muted-note" style="margin-bottom:0.85rem;">Input: <strong>${chosen ? chosen.label : 'Go back to Slide 5 to choose a sketch'}</strong></p>
          <div style="display:flex;flex-wrap:wrap;gap:0.55rem;">
            <button type="button" class="btn btn-primary" id="demoRunPix2PixBtn" ${chosen ? '' : 'disabled'}>Synthesize with Pix2Pix</button>
            <button type="button" class="btn btn-secondary" id="demoRunFaceGanBtn" ${chosen ? '' : 'disabled'}>Synthesize with FaceGAN</button>
          </div>
          <p class="mono-meta" id="demoSynthStatus" style="margin-top:0.75rem;">${state.demoLastResult ? `Last result: ID ${state.demoLastResult.image_id} in ${state.demoLastResult.generation_time_ms} ms` : 'Ready to run real /api/generate call.'}</p>
        </div>
      </div>
    `;
    const runDemoGen = async (modelId) => {
      const statusEl = document.getElementById('demoSynthStatus');
      statusEl.textContent = `Running ${modelId} forward pass...`;
      try {
        let res;
        if (chosen.type === 'upload') {
          const fd = new FormData();
          fd.append('sketch_file', chosen.file);
          fd.append('model', modelId);
          res = await fetch('/api/generate', { method: 'POST', body: fd });
        } else {
          res = await fetch('/api/generate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ sample_id: chosen.sampleId, model: modelId })
          });
        }
        const out = await res.json();
        if (!res.ok) throw new Error(out.error || 'Synthesis failed');
        state.demoLastResult = out;
        state.lastGeneration = out;
        statusEl.textContent = `Success! ID ${out.image_id} • ${out.generation_time_ms} ms • ${out.model_used}`;
        showToast(`Demo synthesis completed (${out.generation_time_ms} ms)`, 'success');
      } catch (err) {
        statusEl.textContent = `Error: ${err.message}`;
      }
    };
    document.getElementById('demoRunPix2PixBtn')?.addEventListener('click', () => runDemoGen('pix2pix'));
    document.getElementById('demoRunFaceGanBtn')?.addEventListener('click', () => runDemoGen('facegan'));
  } else if (meta.num === 7) {
    const resObj = state.demoLastResult || state.lastGeneration;
    if (!resObj) {
      vp.innerHTML = `<span class="demo-slide-eyebrow">Slide 7 &bull; ${meta.eyebrow}</span><h3>Before / After Comparison</h3><div class="empty-state"><p>Run synthesis on Slide 6 (or in Studio) first to compare input vs output here.</p></div>`;
      return;
    }
    vp.innerHTML = `
      <span class="demo-slide-eyebrow">Slide 7 &bull; ${meta.eyebrow}</span>
      <h3>Before / After Comparison (ID: ${resObj.image_id})</h3>
      <div class="slider-compare-stage">
        <div class="comparison-slider" id="demoSliderWrapper">
          <img src="${resObj.photo_url || resObj.photo_preview}" alt="Generated Portrait">
          <div class="comparison-fg" id="demoSliderFg">
            <img src="${resObj.sketch_url || resObj.sketch_preview}" alt="Input Sketch">
          </div>
          <div class="comparison-handle" id="demoSliderHandle" role="slider" tabindex="0" aria-valuemin="0" aria-valuemax="100" aria-valuenow="50">
            <span class="handle-grip">&#x2194;</span>
          </div>
        </div>
        <p class="slider-hint">${resObj.model_used} &bull; ${resObj.generation_time_ms} ms &bull; Drag slider to inspect structural alignment</p>
      </div>
    `;
    bindComparisonSlider(
      document.getElementById('demoSliderWrapper'),
      document.getElementById('demoSliderFg'),
      document.getElementById('demoSliderHandle')
    );
  } else if (meta.num === 8) {
    vp.innerHTML = `<span class="demo-slide-eyebrow">Slide 8 &bull; ${meta.eyebrow}</span><h3>${meta.title}</h3><p class="muted-note">Loading dataset statistics...</p>`;
    const r = await fetch('/api/dataset/samples?split=raw_cufs');
    const ds = await r.json();
    if (state.demoSlideIndex !== idx || state.activePage !== 'demo') return;
    const cards = Object.values(ds.stats || {}).map(s => `
      <div class="stat-card"><span class="stat-label">${s.label}</span><span class="stat-value">${s.sketches}</span><span class="stat-sub">${s.paired} paired images</span></div>
    `).join('');
    vp.innerHTML = `<span class="demo-slide-eyebrow">Slide 8 &bull; ${meta.eyebrow}</span><h3>${meta.title}</h3><div class="stat-grid stat-grid-3col">${cards}</div>`;
  } else if (meta.num === 9) {
    vp.innerHTML = `<span class="demo-slide-eyebrow">Slide 9 &bull; ${meta.eyebrow}</span><h3>${meta.title}</h3><p class="muted-note">Loading benchmark metrics...</p>`;
    const r = await fetch('/api/evaluation');
    const evData = await r.json();
    if (state.demoSlideIndex !== idx || state.activePage !== 'demo') return;
    const ev = evData.evaluation;
    vp.innerHTML = `
      <span class="demo-slide-eyebrow">Slide 9 &bull; ${meta.eyebrow}</span>
      <h3>${meta.title}</h3>
      ${ev ? `
        <div class="stat-grid">
          <div class="stat-card"><span class="stat-label">Mean PSNR</span><span class="stat-value">${ev.mean_psnr_db.toFixed(2)} dB</span><span class="stat-sub">dataset_facegan/test</span></div>
          <div class="stat-card"><span class="stat-label">Mean SSIM</span><span class="stat-value">${ev.mean_ssim.toFixed(4)}</span><span class="stat-sub">Structural similarity</span></div>
          <div class="stat-card"><span class="stat-label">Landmark NME</span><span class="stat-value text-success">${ev.mean_landmark_nme.toFixed(4)}</span><span class="stat-sub">Eye-normalized geometric error</span></div>
          <div class="stat-card"><span class="stat-label">FID Status</span><span class="stat-value">N/A</span><span class="stat-sub">Not implemented</span></div>
        </div>
      ` : '<div class="empty-state"><p>Evaluation summary JSON not yet generated.</p></div>'}
    `;
  } else if (meta.num === 10) {
    vp.innerHTML = `<span class="demo-slide-eyebrow">Slide 10 &bull; ${meta.eyebrow}</span><h3>${meta.title}</h3><p class="muted-note">Loading live platform telemetry...</p>`;
    const r = await fetch('/api/analytics');
    const an = await r.json();
    if (state.demoSlideIndex !== idx || state.activePage !== 'demo') return;
    const t = an.totals || {};
    vp.innerHTML = `
      <span class="demo-slide-eyebrow">Slide 10 &bull; ${meta.eyebrow}</span>
      <h3>${meta.title}</h3>
      <div class="arch-specs-grid">
        <div class="monitoring-card">
          <strong>Live Platform Telemetry</strong>
          <div class="monitoring-kv"><span>Recorded Syntheses</span><strong>${t.total_generations ?? 0}</strong></div>
          <div class="monitoring-kv"><span>Average Latency</span><strong>${t.avg_processing_ms ?? '--'} ms</strong></div>
          <div class="monitoring-kv"><span>Lossless Output</span><strong>256 × 256 RGB PNG + Academic PDF</strong></div>
        </div>
        <div class="monitoring-card">
          <strong>Honest Model Limitations</strong>
          <p class="muted-note">Trained natively at 256×256 on CUFS frontal studio pairs; FaceGAN (10+6 epochs on CPU) is softer than the 100-epoch Pix2Pix checkpoint; external sketches outside studio alignment remain domain-sensitive.</p>
        </div>
      </div>
    `;
  }
}
