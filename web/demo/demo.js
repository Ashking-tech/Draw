const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));

const state = {
  result: null,
  mode: 'model',
  title: 'Result',
  busy: false,
  samples: [],
  modelStatus: null,
  desmosAvailable: false,
  plotOpen: false,
  engine: 'hybrid',
  detail: 'detailed',
  lastBlob: null,
  lastTitle: '',
  showInputPreview: true,
  autoLoaded: false,
  copyTimer: null,
};

const els = {
  dropzone: $('#dropzone'),
  fileInput: $('#file-input'),
  dropEmpty: $('#drop-empty'),
  inputPreview: $('#input-preview'),
  samples: $('#samples'),
  sampleStatus: $('#sample-status'),
  modelPill: $('#model-pill'),
  steps: $('#steps'),
  error: $('#error'),
  viewer: $('#viewer'),
  resultTitle: $('#result-title'),
  compare: $('#compare'),
  range: $('#compare-range'),
  beforeImg: $('#before-img'),
  afterImg: $('#after-img'),
  afterTag: $('#after-tag'),
  stats: $('#stats'),
  ultraNote: $('#ultra-note'),
  loading: $('#loading'),
  loadingDetail: $('#loading-detail'),
  downloadPng: $('#download-png'),
  downloadJson: $('#download-json'),
  resetBtn: $('#reset-btn'),
  copyExpressions: $('#copy-expressions'),
  plotBtn: $('#plot-btn'),
  plotOpen: $('#plot-open'),
  desmosPanel: $('#desmos-panel'),
  desmosFrame: $('#desmos-frame'),
  desmosNote: $('#desmos-note'),
  engineControls: $('#engine-controls'),
  detailControls: $('#detail-controls'),
};

const ENGINES = {
  hybrid: 'hybrid',
  classical: 'classical',
  model: 'model',
};

const STEPS = ['upload', 'lines', 'curves'];

function engineLabel(method) {
  if (method === 'classical') return 'classical';
  if (method === 'hybrid') return 'hybrid';
  return 'model';
}

function setStep(active) {
  const activeIndex = STEPS.indexOf(active);
  $$('#steps [data-step]').forEach((step) => {
    const index = STEPS.indexOf(step.dataset.step);
    step.classList.toggle('active', index === activeIndex);
    step.classList.toggle('done', index < activeIndex);
    if (index === activeIndex) step.setAttribute('aria-current', 'step');
    else step.removeAttribute('aria-current');
  });
}

function setModelPill(status) {
  if (!status || !status.available) {
    els.modelPill.textContent = status?.error ? 'Model unavailable' : 'No model checkpoint';
    els.modelPill.className = 'status-text missing';
    els.modelPill.title = status?.error || 'Train with scripts/train_synthetic.py';
    return;
  }
  els.modelPill.textContent = 'Model ready';
  els.modelPill.className = 'status-text ready';
  els.modelPill.title = `${status.checkpoint || 'model'} · device=${status.device || 'auto'}`;
}

async function loadHealth() {
  try {
    const response = await fetch('/api/health', { cache: 'no-store' });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'health check failed');
    state.modelStatus = data.model;
    setModelPill(data.model);
    state.desmosAvailable = Boolean(data.desmos?.available);
  } catch (error) {
    state.desmosAvailable = false;
    els.modelPill.textContent = 'Server offline';
    els.modelPill.className = 'status-text missing';
    els.modelPill.title = String(error);
  }
  syncDesmosControls();
}

function closeDesmosPanel() {
  state.plotOpen = false;
  els.desmosPanel.hidden = true;
  els.plotBtn.textContent = 'Open in Desmos';
  els.plotOpen.hidden = true;
  els.desmosFrame.removeAttribute('src');
}

function syncDesmosControls() {
  if (!els.plotBtn) return;
  if (!state.result) return;
  const available = state.desmosAvailable && Boolean(state.result.plot_url);
  els.plotBtn.disabled = !available;
  if (!available) {
    closeDesmosPanel();
    els.plotBtn.title = state.result.desmos?.available === false || !state.desmosAvailable
      ? 'Add DESMOS_API_KEY to .env, then restart "dcomp demo" to enable plotting.'
      : '';
    els.desmosNote.textContent = state.result.desmos?.available === false || !state.desmosAvailable
      ? 'Add DESMOS_API_KEY to .env, then restart "dcomp demo" to enable plotting.'
      : 'Uses the same cubic strokes shown in the output panel.';
    return;
  }
  els.plotBtn.title = '';
  if (!state.plotOpen) {
    const count = state.result.stats?.stroke_count ?? 0;
    els.desmosNote.textContent = `Plot all ${count} predicted cubic curves on an interactive Desmos graph.`;
  }
}

function toggleDesmosPanel() {
  if (!state.result || !state.desmosAvailable || !state.result.plot_url) return;
  if (state.plotOpen) {
    closeDesmosPanel();
    els.desmosNote.textContent = `Plot all ${state.result.stats?.stroke_count ?? 0} predicted cubic curves on an interactive Desmos graph.`;
    return;
  }
  state.plotOpen = true;
  els.desmosFrame.src = state.result.plot_url;
  els.plotOpen.href = state.result.plot_url;
  els.plotOpen.hidden = false;
  els.desmosPanel.hidden = false;
  els.plotBtn.textContent = 'Hide Desmos';
  els.desmosNote.textContent = `Plotted ${state.result.stats?.stroke_count ?? 0} cubic curves on Desmos.`;
  els.desmosPanel.scrollIntoView({ block: 'nearest' });
}

async function loadSamples() {
  els.sampleStatus.textContent = 'Loading samples…';
  try {
    const response = await fetch('/api/samples', { cache: 'no-store' });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'could not load samples');
    state.samples = data.samples || [];
    els.sampleStatus.textContent = state.samples.length ? '' : 'No samples available';
    const ordered = renderSamples();
    if (!state.autoLoaded && ordered.length && !state.result && !state.busy) {
      state.autoLoaded = true;
      const firstChip = els.samples.querySelector('.sample-chip');
      if (firstChip) chooseSample(ordered[0], firstChip, { auto: true });
    }
  } catch (error) {
    els.sampleStatus.textContent = 'Samples unavailable';
  }
}

function renderSamples() {
  els.samples.innerHTML = '';
  const wanted = ['lineart', 'portrait', 'graphic', 'logo', 'text', 'landscape'];
  const ordered = wanted
    .map((id) => state.samples.find((sample) => sample.id === id))
    .filter(Boolean);
  for (const sample of ordered) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'sample-chip';
    button.dataset.sampleId = sample.id;
    button.title = `Try ${sample.name}`;
    button.setAttribute('aria-label', `Try ${sample.name}`);
    const image = document.createElement('img');
    image.src = sample.url;
    image.alt = '';
    image.loading = 'lazy';
    const label = document.createElement('span');
    label.textContent = sample.name;
    button.append(image, label);
    button.addEventListener('click', () => chooseSample(sample, button));
    els.samples.append(button);
  }
  return ordered;
}

async function chooseSample(sample, button, { auto = false } = {}) {
  if (state.busy) return;
  $$('.sample-chip').forEach((chip) => chip.classList.remove('active'));
  button.classList.add('active');
  try {
    const response = await fetch(sample.url, { cache: 'no-store' });
    if (!response.ok) throw new Error('could not load sample image');
    const blob = await response.blob();
    const typedBlob = blob.type ? blob : new Blob([blob], { type: 'image/png' });
    await processBlob(typedBlob, sample.name, { showInput: !auto });
  } catch (error) {
    setStep(state.result ? 'curves' : 'upload');
    showError(error.message || String(error));
  }
}

function showError(message) {
  els.error.textContent = message;
  els.error.hidden = false;
}

function clearError() {
  els.error.hidden = true;
  els.error.textContent = '';
}

function setBusy(busy, detail) {
  state.busy = busy;
  els.loading.hidden = !busy;
  els.dropzone.classList.toggle('busy', busy);
  if (detail) els.loadingDetail.textContent = detail;
  els.fileInput.disabled = busy;
}

async function processBlob(blob, title, { showInput = true } = {}) {
  clearError();
  state.showInputPreview = showInput;
  const engine = ENGINES[state.engine] || 'model';
  const detail = state.detail || 'standard';
  setStep('lines');
  setBusy(true, `Reading your image and drawing curves with the ${engineLabel(engine)} engine (${detail})… (${blob.size > 1024 * 1024 ? `${(blob.size / 1024 / 1024).toFixed(1)} MB` : `${Math.max(1, Math.round(blob.size / 1024))} KB`})`);
  try {
    const response = await fetch(`/api/process?method=${encodeURIComponent(engine)}&detail=${encodeURIComponent(detail)}`, {
      method: 'POST',
      headers: { 'Content-Type': blob.type || 'application/octet-stream' },
      body: blob,
    });
    const data = await response.json().catch(() => ({ error: response.statusText }));
    if (!response.ok) throw new Error(data.error || `request failed (${response.status})`);
    state.result = data;
    state.mode = 'model';
    state.title = title || 'Result';
    state.lastBlob = blob;
    state.lastTitle = state.title;
    state.desmosAvailable = Boolean(data.desmos?.available);
    closeDesmosPanel();
    renderResult();
    syncDesmosControls();
    if (data.method === 'model' && data.model) {
      state.modelStatus = {
        ...(state.modelStatus || {}),
        available: true,
        checkpoint: data.model.checkpoint,
        device: data.model.device,
      };
      setModelPill(state.modelStatus);
    } else if (state.modelStatus) {
      setModelPill(state.modelStatus);
    } else {
      setModelPill({ available: false });
    }
  } catch (error) {
    setStep(state.result ? 'curves' : 'upload');
    showError(error.message || String(error));
  } finally {
    setBusy(false);
  }
}

function setComparePosition(value) {
  const clamped = Math.max(0, Math.min(100, Number(value)));
  els.compare.style.setProperty('--pos', `${clamped}%`);
  els.range.value = String(clamped);
  els.compare.classList.toggle('at-edge', clamped <= 0 || clamped >= 100);
}

function updateAfterMode() {
  if (!state.result) return;
  const isModel = state.mode === 'model';
  els.afterImg.src = isModel ? state.result.after : state.result.target;
  const engine = engineLabel(state.result?.method);
  els.afterImg.alt = isModel ? `${engine} curve render` : 'Extracted line map';
  els.afterTag.textContent = isModel ? `Curves · ${engine}` : 'Lines';
  $$('[data-mode]').forEach((button) => {
    button.classList.toggle('active', button.dataset.mode === state.mode);
  });
}

function formatMs(ms) {
  if (!Number.isFinite(ms)) return '—';
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${Math.round(ms)}ms`;
}

function renderResult() {
  const result = state.result;
  if (!result) return;
  els.resultTitle.textContent = state.title;

  if (state.showInputPreview) {
    els.inputPreview.src = result.original;
    els.inputPreview.alt = `${state.title} input preview`;
    els.inputPreview.hidden = false;
    els.dropEmpty.hidden = true;
    els.dropzone.classList.add('has-image');
  } else {
    els.inputPreview.removeAttribute('src');
    els.inputPreview.hidden = true;
    els.dropEmpty.hidden = false;
    els.dropzone.classList.remove('has-image');
  }

  els.beforeImg.src = result.original;
  els.beforeImg.alt = `${state.title} original`;
  els.compare.classList.remove('is-empty');
  updateAfterMode();
  setComparePosition(0);

  const stats = result.stats || {};
  const keptCount = Number(stats.stroke_count);
  const rawCount = Number(stats.candidate_strokes);
  const method = engineLabel(result.method);
  const detail = result.detail || 'standard';
  const f1 = stats.f1_at_2px != null
    ? `${Math.round(stats.f1_at_2px * 100)}%`
    : '—';
  const chamfer = stats.chamfer_distance_px != null
    ? `${Number(stats.chamfer_distance_px).toFixed(2)}px`
    : '—';
  const pieces = [
    `${Number.isFinite(keptCount) ? keptCount : '—'} curves`,
    formatMs(stats.processing_ms),
    `chamfer ${chamfer}`,
  ];
  els.stats.textContent = pieces.join(' · ');
  els.stats.title = `${rawCount} raw candidates · line match ${f1} · ${method} · ${detail}`;
  els.ultraNote.hidden = detail !== 'ultra';
  els.copyExpressions.disabled = !(Array.isArray(result.expressions) && result.expressions.length);
  els.copyExpressions.textContent = 'Copy expressions';
  els.viewer.hidden = false;
  setStep('curves');
}

function resetView() {
  closeDesmosPanel();
  state.result = null;
  state.mode = 'model';
  state.title = 'Result';
  state.lastBlob = null;
  state.lastTitle = '';
  state.showInputPreview = true;
  els.fileInput.value = '';
  els.dropzone.classList.remove('has-image');
  els.dropEmpty.hidden = false;
  els.inputPreview.hidden = true;
  els.inputPreview.removeAttribute('src');
  els.beforeImg.removeAttribute('src');
  els.afterImg.removeAttribute('src');
  els.afterTag.textContent = 'Curves';
  els.compare.classList.add('is-empty');
  els.compare.classList.remove('at-edge');
  els.stats.textContent = '';
  els.stats.removeAttribute('title');
  els.ultraNote.hidden = true;
  els.copyExpressions.disabled = true;
  els.copyExpressions.textContent = 'Copy expressions';
  $$('[data-mode]').forEach((button) => {
    button.classList.toggle('active', button.dataset.mode === 'model');
  });
  $$('.sample-chip').forEach((chip) => chip.classList.remove('active'));
  setComparePosition(0);
  setStep('upload');
  clearError();
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function safeName(text) {
  return String(text || 'inkline').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'inkline';
}

function downloadCurrentPng() {
  if (!state.result) return;
  const dataUri = state.mode === 'model' ? state.result.after : state.result.target;
  const link = document.createElement('a');
  link.href = dataUri;
  link.download = `${safeName(state.title)}-${state.mode === 'model' ? 'line-art' : 'lines'}.png`;
  document.body.append(link);
  link.click();
  link.remove();
}

function downloadStrokes() {
  if (!state.result) return;
  const blob = new Blob([JSON.stringify(state.result.strokes, null, 2) + '\n'], { type: 'application/json' });
  downloadBlob(blob, `${safeName(state.title)}-strokes.json`);
}

function copyWithFallback(text) {
  const area = document.createElement('textarea');
  area.value = text;
  area.setAttribute('readonly', '');
  area.style.position = 'fixed';
  area.style.opacity = '0';
  document.body.append(area);
  area.select();
  const copied = document.execCommand('copy');
  area.remove();
  if (!copied) throw new Error('Clipboard copy failed.');
}

async function copyExpressions() {
  if (!state.result) return;
  const expressions = Array.isArray(state.result.expressions) ? state.result.expressions : [];
  if (!expressions.length) {
    showError('No expressions available to copy.');
    return;
  }
  try {
    const text = expressions.join('\n');
    if (navigator.clipboard?.writeText) await navigator.clipboard.writeText(text);
    else copyWithFallback(text);
    els.copyExpressions.textContent = 'Copied';
    window.clearTimeout(state.copyTimer);
    state.copyTimer = window.setTimeout(() => {
      els.copyExpressions.textContent = 'Copy expressions';
    }, 1500);
  } catch (error) {
    try {
      copyWithFallback(expressions.join('\n'));
      els.copyExpressions.textContent = 'Copied';
      window.clearTimeout(state.copyTimer);
      state.copyTimer = window.setTimeout(() => {
        els.copyExpressions.textContent = 'Copy expressions';
      }, 1500);
    } catch (fallbackError) {
      showError(fallbackError.message || 'Could not copy expressions.');
    }
  }
}

function reprocessCurrent() {
  if (!state.lastBlob || state.busy) return;
  processBlob(state.lastBlob, state.lastTitle, { showInput: state.showInputPreview });
}

// Events
els.fileInput.addEventListener('change', () => {
  const file = els.fileInput.files?.[0];
  if (!file) return;
  $$('.sample-chip').forEach((chip) => chip.classList.remove('active'));
  processBlob(file, file.name.replace(/\.[^.]+$/, '') || 'Uploaded image');
});

els.dropzone.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' || event.key === ' ') {
    event.preventDefault();
    if (!state.busy) els.fileInput.click();
  }
});

for (const eventName of ['dragenter', 'dragover']) {
  els.dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    els.dropzone.classList.add('dragover');
  });
}
for (const eventName of ['dragleave', 'drop']) {
  els.dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    els.dropzone.classList.remove('dragover');
  });
}
els.dropzone.addEventListener('drop', (event) => {
  if (state.busy) return;
  const file = event.dataTransfer?.files?.[0];
  if (!file) return;
  if (!file.type.startsWith('image/')) {
    showError('Please drop an image file (PNG, JPG or WebP).');
    return;
  }
  $$('.sample-chip').forEach((chip) => chip.classList.remove('active'));
  processBlob(file, file.name.replace(/\.[^.]+$/, '') || 'Dropped image');
});

window.addEventListener('dragover', (event) => event.preventDefault());
window.addEventListener('drop', (event) => event.preventDefault());

els.range.addEventListener('input', (event) => setComparePosition(event.target.value));

$$('[data-mode]').forEach((button) => {
  button.addEventListener('click', () => {
    state.mode = button.dataset.mode;
    updateAfterMode();
  });
});

$$('[data-engine]').forEach((button) => {
  button.addEventListener('click', () => {
    state.engine = button.dataset.engine;
    $$('[data-engine]').forEach((other) => {
      other.classList.toggle('active', other === button);
    });
    reprocessCurrent();
  });
});

$$('[data-detail]').forEach((button) => {
  button.addEventListener('click', () => {
    state.detail = button.dataset.detail;
    $$('[data-detail]').forEach((other) => {
      other.classList.toggle('active', other === button);
    });
    reprocessCurrent();
  });
});

els.downloadPng.addEventListener('click', downloadCurrentPng);
els.downloadJson.addEventListener('click', downloadStrokes);
els.resetBtn.addEventListener('click', resetView);
els.copyExpressions.addEventListener('click', copyExpressions);
els.plotBtn.addEventListener('click', toggleDesmosPanel);

// Boot
setStep('upload');
setComparePosition(0);
loadHealth();
loadSamples();
