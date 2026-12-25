const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));

const state = {
  result: null,
  mode: 'model',
  title: 'Result',
  busy: false,
  samples: [],
  desmosAvailable: false,
  plotOpen: false,
};

const els = {
  dropzone: $('#dropzone'),
  fileInput: $('#file-input'),
  samples: $('#samples'),
  sampleStatus: $('#sample-status'),
  modelPill: $('#model-pill'),
  error: $('#error'),
  viewer: $('#viewer'),
  resultTitle: $('#result-title'),
  compare: $('#compare'),
  range: $('#compare-range'),
  beforeImg: $('#before-img'),
  afterImg: $('#after-img'),
  afterTag: $('#after-tag'),
  stats: $('#stats'),
  loading: $('#loading'),
  loadingDetail: $('#loading-detail'),
  downloadPng: $('#download-png'),
  downloadJson: $('#download-json'),
  resetBtn: $('#reset-btn'),
  plotBtn: $('#plot-btn'),
  plotOpen: $('#plot-open'),
  desmosPanel: $('#desmos-panel'),
  desmosFrame: $('#desmos-frame'),
  desmosNote: $('#desmos-note'),
};

function setModelPill(status) {
  if (!status || !status.available) {
    els.modelPill.textContent = 'no model checkpoint yet';
    els.modelPill.className = 'status-pill missing';
    els.modelPill.title = status?.error || 'Train with scripts/train_synthetic.py';
    return;
  }
  const shortName = status.checkpoint ? status.checkpoint.split('/').slice(-2, -1)[0] || status.checkpoint : 'model';
  els.modelPill.textContent = `model ready · ${shortName}`;
  els.modelPill.className = 'status-pill ready';
  els.modelPill.title = `${status.checkpoint} · device=${status.device}`;
}

async function loadHealth() {
  try {
    const response = await fetch('/api/health', { cache: 'no-store' });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'health check failed');
    setModelPill(data.model);
    state.desmosAvailable = Boolean(data.desmos?.available);
  } catch (error) {
    state.desmosAvailable = false;
    els.modelPill.textContent = 'server offline';
    els.modelPill.className = 'status-pill missing';
    els.modelPill.title = String(error);
  }
  syncDesmosControls();
}

function closeDesmosPanel() {
  state.plotOpen = false;
  els.desmosPanel.hidden = true;
  els.plotBtn.textContent = 'Plot in Desmos';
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
    els.desmosNote.textContent = state.result.desmos?.available === false || !state.desmosAvailable
      ? 'Add DESMOS_API_KEY to .env, then restart "dcomp demo" to enable plotting.'
      : 'Uses the same cubic strokes shown in the comparison above.';
    return;
  }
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
  els.plotBtn.textContent = 'Hide Desmos graph';
  els.desmosNote.textContent = `Plotted ${state.result.stats?.stroke_count ?? 0} cubic curves on Desmos.`;
  els.desmosPanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

async function loadSamples() {
  els.sampleStatus.textContent = 'loading…';
  try {
    const response = await fetch('/api/samples', { cache: 'no-store' });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'could not load samples');
    state.samples = data.samples || [];
    els.sampleStatus.textContent = state.samples.length ? '' : 'none available';
    renderSamples();
  } catch (error) {
    els.sampleStatus.textContent = 'unavailable';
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
}

async function chooseSample(sample, button) {
  if (state.busy) return;
  $$('.sample-chip').forEach((chip) => chip.classList.remove('active'));
  button.classList.add('active');
  try {
    const response = await fetch(sample.url, { cache: 'no-store' });
    if (!response.ok) throw new Error('could not load sample image');
    const blob = await response.blob();
    const typedBlob = blob.type ? blob : new Blob([blob], { type: 'image/png' });
    await processBlob(typedBlob, sample.name);
  } catch (error) {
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

async function processBlob(blob, title) {
  clearError();
  setBusy(true, `Reading your image and drawing curves… (${blob.size > 1024 * 1024 ? `${(blob.size / 1024 / 1024).toFixed(1)} MB` : `${Math.max(1, Math.round(blob.size / 1024))} KB`})`);
  try {
    const response = await fetch('/api/process', {
      method: 'POST',
      headers: { 'Content-Type': blob.type || 'application/octet-stream' },
      body: blob,
    });
    const data = await response.json().catch(() => ({ error: response.statusText }));
    if (!response.ok) throw new Error(data.error || `request failed (${response.status})`);
    state.result = data;
    state.mode = 'model';
    state.title = title || 'Result';
    state.desmosAvailable = Boolean(data.desmos?.available);
    closeDesmosPanel();
    renderResult();
    syncDesmosControls();
    setModelPill({ available: true, checkpoint: data.model?.checkpoint || '', device: data.model?.device || '' });
  } catch (error) {
    showError(error.message || String(error));
  } finally {
    setBusy(false);
  }
}

function setComparePosition(value) {
  const clamped = Math.max(0, Math.min(100, Number(value)));
  els.compare.style.setProperty('--pos', `${clamped}%`);
  els.range.value = String(clamped);
}

function updateAfterMode() {
  if (!state.result) return;
  const isModel = state.mode === 'model';
  els.afterImg.src = isModel ? state.result.after : state.result.target;
  els.afterImg.alt = isModel ? 'Model line-art result' : 'Extracted line map';
  els.afterTag.textContent = isModel ? 'After · model' : 'After · lines';
  $$('.segmented button').forEach((button) => {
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
  els.compare.style.aspectRatio = `${result.width} / ${result.height}`;
  els.beforeImg.src = result.original;
  els.beforeImg.alt = 'Original image';
  updateAfterMode();
  setComparePosition(50);
  const stats = result.stats || {};
  const rawCount = Number(stats.candidate_strokes);
  const keptCount = Number(stats.stroke_count);
  const maxCount = Number(stats.max_strokes);
  const curveNote =
    maxCount > 0 && keptCount >= maxCount && rawCount > keptCount
      ? `${rawCount} raw · capped at ${maxCount} for Desmos`
      : rawCount > keptCount
        ? `${rawCount} raw · ${rawCount - keptCount} duplicates merged`
        : `${stats.candidate_strokes ?? '—'} raw candidates`;
  const tiles = [
    ['Curves', String(stats.stroke_count ?? '—'), curveNote],
    ['Patches', String(stats.patch_count ?? '—'), '64×64 tiles'],
    ['Time', formatMs(stats.processing_ms), `inference ${formatMs(stats.inference_ms)}`],
    ['Line match', stats.f1_at_2px != null ? `${Math.round(stats.f1_at_2px * 100)}%` : '—', 'F1 @ 2px vs lines'],
    ['Chamfer', stats.chamfer_distance_px != null ? `${Number(stats.chamfer_distance_px).toFixed(2)}px` : '—', 'to extracted lines'],
  ];
  els.stats.innerHTML = '';
  for (const [label, value, note] of tiles) {
    const card = document.createElement('div');
    card.className = 'stat';
    const labelEl = document.createElement('span');
    labelEl.textContent = label;
    const valueEl = document.createElement('strong');
    valueEl.textContent = value;
    const noteEl = document.createElement('small');
    noteEl.textContent = note;
    card.append(labelEl, valueEl, noteEl);
    els.stats.append(card);
  }
  els.viewer.hidden = false;
  els.viewer.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function resetView() {
  closeDesmosPanel();
  state.result = null;
  state.mode = 'model';
  state.title = 'Result';
  els.viewer.hidden = true;
  els.fileInput.value = '';
  clearError();
  $$('.sample-chip').forEach((chip) => chip.classList.remove('active'));
  window.scrollTo({ top: 0, behavior: 'smooth' });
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

$$('.segmented button').forEach((button) => {
  button.addEventListener('click', () => {
    state.mode = button.dataset.mode;
    updateAfterMode();
  });
});

els.downloadPng.addEventListener('click', downloadCurrentPng);
els.downloadJson.addEventListener('click', downloadStrokes);
els.resetBtn.addEventListener('click', resetView);
els.plotBtn.addEventListener('click', toggleDesmosPanel);

// Boot
loadHealth();
loadSamples();
setComparePosition(50);
