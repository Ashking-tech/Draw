/* dcomp studio — dependency-free viewer for pipeline artifacts. */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const PREFERRED_IMAGES = [
    { name: "00-pre.png", label: "Reference (preprocessed)", cls: "reference" },
    { name: "01-labels.png", label: "Quantized labels", cls: "labels" },
    { name: "render-self.png", label: "Self render", cls: "self" },
    { name: "render-desmos.png", label: "Desmos render", cls: "desmos" },
  ];
  const PREFERRED_NAMES = new Set(PREFERRED_IMAGES.map((item) => item.name));

  const state = {
    runs: [],
    currentRun: null,
    detail: null,
    detailSig: "",
    runTimer: null,
    runsTimer: null,
    jobTimer: null,
    job: null,
    previewName: null,
    configMeta: null,
  };

  // ---------- utilities ----------
  function esc(value) {
    return String(value ?? "").replace(/[&<>"']/g, (ch) => {
      if (ch === "&") return "&amp;";
      if (ch === "<") return "&lt;";
      if (ch === ">") return "&gt;";
      if (ch === '"') return "&quot;";
      return "&#39;";
    });
  }

  function fmtBytes(bytes) {
    const n = Number(bytes) || 0;
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  }

  function relTime(epochSeconds) {
    if (!epochSeconds) return "";
    const delta = Date.now() / 1000 - Number(epochSeconds);
    if (delta < 45) return "just now";
    if (delta < 3600) return `${Math.round(delta / 60)}m ago`;
    if (delta < 86400) return `${Math.round(delta / 3600)}h ago`;
    return `${Math.round(delta / 86400)}d ago`;
  }

  function fmtNum(value, digits) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "–";
    return Number(value).toFixed(digits);
  }

  function safeColor(value) {
    return /^#[0-9a-fA-F]{3,8}$/.test(String(value || "")) ? value : "transparent";
  }

  function artifactUrl(runId, filename) {
    return `/artifact?run=${encodeURIComponent(runId)}&file=${encodeURIComponent(filename)}`;
  }

  async function api(url, options) {
    const response = await fetch(url, {
      cache: "no-store",
      ...(options || {}),
    });
    let payload = null;
    try {
      payload = await response.json();
    } catch (_err) {
      payload = null;
    }
    if (!response.ok) {
      throw new Error((payload && payload.error) || `${response.status} ${response.statusText}`);
    }
    return payload;
  }

  let toastTimer = null;
  function toast(message, isError) {
    const node = $("toast");
    node.textContent = message;
    node.classList.toggle("error", Boolean(isError));
    node.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      node.hidden = true;
    }, isError ? 6000 : 3600);
  }

  // ---------- run list ----------
  async function loadRuns(options) {
    const opts = Object.assign({ autoSelect: true }, options || {});
    try {
      const payload = await api("/api/runs");
      state.runs = payload.runs || [];
      renderRunList();
      const exists = state.currentRun && state.runs.some((run) => run.id === state.currentRun);
      if (opts.autoSelect && !exists) {
        if (state.runs.length) {
          selectRun(state.runs[0].id);
        } else {
          showWelcome();
        }
      }
    } catch (err) {
      toast(`Could not load runs: ${err.message}`, true);
    }
  }

  function renderRunList() {
    const query = $("runSearch").value.trim().toLowerCase();
    const filtered = state.runs.filter((run) => {
      if (!query) return true;
      const haystack = `${run.id} ${run.source} ${run.name}`.toLowerCase();
      return haystack.includes(query);
    });
    $("runCount").textContent = `${state.runs.length} run${state.runs.length === 1 ? "" : "s"}`;
    const list = $("runList");
    if (!filtered.length) {
      list.innerHTML = `<div class="empty-small" style="padding:12px 8px;color:#93a0a4">${
        state.runs.length ? "No runs match that filter." : "No runs found in out/. Start one with New run."
      }</div>`;
      return;
    }
    list.innerHTML = filtered
      .map((run) => {
        const active = run.id === state.currentRun ? " active" : "";
        const thumb = run.thumbnail
          ? `<img src="${esc(run.thumbnail)}" alt="" onerror="this.remove()">`
          : "no img";
        const badges = [];
        if (run.has_self) badges.push('<span class="badge self">self</span>');
        if (run.has_desmos) badges.push('<span class="badge desmos">desmos</span>');
        if (state.job && state.job.run_id === run.id && state.job.state === "running") {
          badges.push('<span class="badge live">running</span>');
        }
        const layers = run.layers ? `${run.layers}L` : "";
        const sub = [layers, run.updated ? relTime(run.updated) : ""].filter(Boolean).join(" · ");
        return `<button class="run-item${active}" type="button" data-run-id="${esc(run.id)}">
          <span class="run-thumb">${thumb}</span>
          <span class="run-meta">
            <span class="run-name" title="${esc(run.id)}">${esc(run.name)}</span>
            <span class="run-sub"><span>${esc(sub)}</span>${badges.join("")}</span>
          </span>
        </button>`;
      })
      .join("");
  }

  function showWelcome() {
    state.currentRun = null;
    state.detail = null;
    state.detailSig = "";
    clearInterval(state.runTimer);
    $("welcome").hidden = false;
    $("runView").hidden = true;
    $("runTitle").textContent = "Select a run";
    $("runSub").textContent = "Pick a run from the sidebar or start a new one.";
  }

  // ---------- run detail ----------
  function selectRun(runId) {
    if (!runId) return;
    state.currentRun = runId;
    state.detail = null;
    state.detailSig = "";
    closePreview();
    $("welcome").hidden = true;
    $("runView").hidden = false;
    $("runTitle").textContent = runId === "." ? "root" : runId.split("/").pop();
    $("runSub").textContent = "loading…";
    renderRunList();
    clearInterval(state.runTimer);
    loadRunDetail(true);
    state.runTimer = setInterval(() => {
      if (state.currentRun && document.visibilityState !== "hidden") loadRunDetail(false);
    }, 1500);
  }

  async function loadRunDetail(force) {
    const runId = state.currentRun;
    if (!runId) return;
    try {
      const data = await api(`/api/run?run=${encodeURIComponent(runId)}`);
      if (runId !== state.currentRun) return;
      const sig = JSON.stringify({
        artifacts: data.artifacts,
        metrics: data.metrics,
        layers: data.layers,
        config: data.config,
        budget: data.budget,
        metadata: data.metadata,
        source: data.source,
        updated: data.updated,
        viewer: data.viewer_available,
      });
      if (!force && sig === state.detailSig) return;
      state.detail = data;
      state.detailSig = sig;
      renderRunDetail(data);
    } catch (err) {
      if (runId === state.currentRun && force) {
        $("runSub").textContent = `could not load run: ${err.message}`;
      }
    }
  }

  function renderRunDetail(data) {
    $("welcome").hidden = true;
    $("runView").hidden = false;
    const sourceMeta = (data.metadata && data.metadata.source) || {};
    const sourcePath =
      typeof data.source === "string" && data.source
        ? data.source
        : sourceMeta.path || "unknown source";
    const running = state.job && state.job.run_id === data.id && state.job.state === "running";
    $("runTitle").textContent = data.name || data.id;
    $("runSub").textContent = [
      sourcePath,
      data.updated ? `updated ${relTime(data.updated)}` : "",
      running ? "pipeline running…" : "",
    ]
      .filter(Boolean)
      .join(" · ");

    renderMetrics(data, running);
    renderCompare(data);
    renderArtifacts(data);
    renderBudgetAndSource(data);
    renderConfigAndTimings(data);
    renderLayers(data);
    renderWarnings(data);
  }

  function renderMetrics(data, running) {
    const metrics = data.metrics || {};
    const cards = [];
    if (metrics.desmos) cards.push(metricCard("Desmos screenshot", "Ground truth", metrics.desmos, "desmos"));
    if (metrics.self) cards.push(metricCard("Self render", "Proxy", metrics.self, "self"));
    if (!cards.length) {
      cards.push(
        `<div class="metric-card empty"><span>${
          running
            ? "Pipeline running — stage artifacts appear below as they are written."
            : "No render artifacts yet. Start a run or render this graph to compute fidelity metrics."
        }</span></div>`
      );
    }
    $("metricsStrip").innerHTML = cards.join("");
  }

  function metricCard(title, tag, m, cls) {
    const items = [
      ["SSIM", fmtNum(m.ssim, 3)],
      ["MS-SSIM", fmtNum(m.ms_ssim, 3)],
      ["Bnd IoU", fmtNum(m.boundary_iou, 3)],
      ["ΔE mean", fmtNum(m.delta_e_mean, 2)],
      ["Seam ΔE", fmtNum(m.seam_delta_e, 2)],
    ];
    return `<article class="metric-card ${cls}">
      <div class="metric-title"><span>${esc(title)}</span><span class="tag">${esc(tag)}</span></div>
      <div class="metric-values">${items
        .map(
          ([label, value]) =>
            `<div class="metric-value"><div class="num">${esc(value)}</div><div class="lbl">${esc(label)}</div></div>`
        )
        .join("")}</div>
    </article>`;
  }

  function renderCompare(data) {
    const artifacts = data.artifacts || [];
    const byName = new Map(artifacts.map((art) => [art.name, art]));
    const cards = [];
    for (const item of PREFERRED_IMAGES) {
      const art = byName.get(item.name);
      if (art) {
        cards.push(compareCard(art, item.label, item.cls));
      } else {
        cards.push(missingCard(item.name, item.label, item.cls));
      }
    }
    // Future pipeline stages that add images show up here automatically.
    artifacts
      .filter((art) => art.kind === "image" && !PREFERRED_NAMES.has(art.name))
      .forEach((art) => cards.push(compareCard(art, art.stage || art.name, "other")));
    $("compareGrid").innerHTML = cards.join("");
    const imageCount = artifacts.filter((art) => art.kind === "image").length;
    const expressions = data.budget && data.budget.expressions;
    $("imageLegend").innerHTML = [
      `<span class="chip"><strong>${imageCount}</strong> image${imageCount === 1 ? "" : "s"}</span>`,
      expressions !== undefined
        ? `<span class="chip"><strong>${esc(expressions)}</strong> expressions</span>`
        : "",
    ].join("");
  }

  function compareCard(art, label, cls) {
    return `<article class="compare-card ${esc(cls)}">
      <div class="compare-media">
        <a href="${esc(art.url)}" target="_blank" rel="noopener">
          <img src="${esc(art.url)}" alt="${esc(label)}" loading="lazy">
        </a>
      </div>
      <div class="compare-foot">
        <span class="compare-label">${esc(label)}</span>
        <span class="compare-file">${esc(art.name)} · ${fmtBytes(art.size)}</span>
      </div>
    </article>`;
  }

  function missingCard(name, label, cls) {
    return `<article class="compare-card missing ${esc(cls)}">
      <div class="compare-media"><div class="compare-missing">${esc(name)} is not present yet</div></div>
      <div class="compare-foot">
        <span class="compare-label">${esc(label)}</span>
        <span class="compare-file">${esc(name)}</span>
      </div>
    </article>`;
  }

  function renderArtifacts(data) {
    const artifacts = data.artifacts || [];
    $("artifactHint").textContent = `${artifacts.length} file${
      artifacts.length === 1 ? "" : "s"
    } discovered in this run directory · new pipeline outputs appear automatically`;
    if (!artifacts.length) {
      $("artifactsGrid").innerHTML =
        '<div class="empty-small">Waiting for the pipeline to write its first artifact…</div>';
      return;
    }
    $("artifactsGrid").innerHTML = artifacts
      .map((art) => {
        if (art.kind === "image") {
          return `<div class="artifact">
            <a href="${esc(art.url)}" target="_blank" rel="noopener">
              <img class="artifact-thumb" src="${esc(art.url)}" alt="${esc(art.name)}" loading="lazy">
            </a>
            <div class="artifact-body">
              <div class="artifact-name" title="${esc(art.name)}">${esc(art.name)}</div>
              <div class="artifact-meta"><span>${esc(art.stage)}</span><span>${fmtBytes(art.size)}</span></div>
              <div class="artifact-actions"><a href="${esc(art.url)}" target="_blank" rel="noopener">Open ↗</a></div>
            </div>
          </div>`;
        }
        const ext = (art.name.split(".").pop() || "file").toUpperCase().slice(0, 5);
        const previewBtn =
          art.kind === "text"
            ? `<button type="button" data-preview="${esc(art.name)}">Preview</button>`
            : "";
        return `<div class="artifact artifact-file">
          <div class="artifact-icon">${esc(ext)}</div>
          <div class="artifact-body">
            <div class="artifact-name" title="${esc(art.name)}">${esc(art.name)}</div>
            <div class="artifact-meta"><span>${esc(art.stage)}</span><span>${fmtBytes(art.size)}</span></div>
            <div class="artifact-actions">
              ${previewBtn}
              <a href="${esc(art.url)}" target="_blank" rel="noopener">${art.kind === "text" ? "Raw ↗" : "Open ↗"}</a>
            </div>
          </div>
        </div>`;
      })
      .join("");
    if (state.previewName && !artifacts.some((art) => art.name === state.previewName)) {
      closePreview();
    }
  }

  function renderBudgetAndSource(data) {
    const sourceMeta = (data.metadata && data.metadata.source) || {};
    const budget = data.budget || {};
    const sourcePath =
      typeof data.source === "string" && data.source
        ? data.source
        : sourceMeta.path || "—";
    const rows = [
      ["source", sourcePath],
      ["sha256", sourceMeta.sha256 ? `${String(sourceMeta.sha256).slice(0, 12)}…` : "—"],
      ["dimensions", sourceMeta.width_px ? `${sourceMeta.width_px} × ${sourceMeta.height_px} px` : "—"],
      ["code version", (data.metadata && data.metadata.code_version) || "—"],
      ["expressions", budget.expressions ?? "—"],
      ["vertices", budget.vertices ?? "—"],
      ["curves", budget.curves ?? "—"],
      ["fills", budget.fills ?? "—"],
      ["est. state bytes", budget.estimated_state_bytes != null ? fmtBytes(budget.estimated_state_bytes) : "—"],
      ["viewer.html", data.viewer_available ? "present (use dcomp view)" : "not generated"],
    ];
    $("budgetPanel").innerHTML = rows
      .map(
        ([key, value]) =>
          `<div class="kv"><span class="k">${esc(key)}</span><span class="v" title="${esc(value)}">${esc(value)}</span></div>`
      )
      .join("");
  }

  function renderConfigAndTimings(data) {
    const config = data.config || {};
    const keys = Object.keys(config);
    const parts = [];
    if (keys.length) {
      parts.push(
        `<table class="config-table"><tbody>${keys
          .map(
            (key) =>
              `<tr><td>${esc(key)}</td><td>${esc(
                typeof config[key] === "object" ? JSON.stringify(config[key]) : config[key]
              )}</td></tr>`
          )
          .join("")}</tbody></table>`
      );
    } else {
      parts.push('<div class="empty-small">Config metadata will appear after assembly.</div>');
    }
    const timings = (data.metadata && data.metadata.stage_timings_ms) || {};
    const timingRows = Object.entries(timings);
    if (timingRows.length) {
      const max = Math.max(...timingRows.map(([, value]) => Number(value) || 0), 1);
      parts.push('<div class="subhead">Stage timings</div>');
      parts.push(
        timingRows
          .map(([stage, value]) => {
            const ms = Number(value) || 0;
            const width = Math.max(2, Math.min(100, (ms / max) * 100));
            return `<div class="timing-row">
              <span class="t-label" title="${esc(stage)}">${esc(stage)}</span>
              <span class="timing-bar"><i style="width:${width.toFixed(1)}%"></i></span>
              <span class="t-val">${ms.toFixed(ms >= 100 ? 0 : 1)} ms</span>
            </div>`;
          })
          .join("")
      );
    }
    $("configPanel").innerHTML = parts.join("");
  }

  function renderLayers(data) {
    const layers = data.layers || [];
    if (!layers.length) {
      $("layersList").innerHTML =
        '<div class="empty-small">Layers appear after the graph IR is assembled.</div>';
      return;
    }
    $("layersList").innerHTML = layers
      .map((layer) => {
        const area = layer.area != null ? `${Number(layer.area).toFixed(0)} px²` : "—";
        const ringText = `${layer.outer_rings} outer${layer.holes ? ` · ${layer.holes} hole` : ""}`;
        return `<div class="layer-row">
          <span class="swatch" style="background:${safeColor(layer.color)}"></span>
          <span class="layer-hex">${esc(layer.color || "—")}</span>
          <span class="layer-detail" title="layer ${esc(layer.id)}, z ${esc(layer.z)}, ${esc(area)}">${esc(
            ringText
          )} · z${esc(layer.z)} · ${esc(area)}</span>
        </div>`;
      })
      .join("");
  }

  function renderWarnings(data) {
    const warnings = (data.metadata && data.metadata.warnings) || [];
    if (!warnings.length) {
      $("warningsPanel").hidden = true;
      return;
    }
    $("warningsPanel").hidden = false;
    $("warningsBox").innerHTML = warnings
      .map((warning) => `<div class="warning-item">${esc(warning)}</div>`)
      .join("");
  }

  // ---------- artifact preview ----------
  function closePreview() {
    state.previewName = null;
    $("previewPanel").hidden = true;
    $("previewBody").textContent = "";
  }

  async function showPreview(name) {
    const art = state.detail && (state.detail.artifacts || []).find((item) => item.name === name);
    if (!art) return;
    state.previewName = name;
    $("previewPanel").hidden = false;
    $("previewName").textContent = name;
    $("previewBody").textContent = "Loading…";
    try {
      const response = await fetch(art.url, { cache: "no-store" });
      if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
      const text = await response.text();
      const limit = 20000;
      $("previewBody").textContent =
        text.length > limit
          ? `${text.slice(0, limit)}\n\n… truncated (${fmtBytes(text.length)} total)`
          : text;
      $("previewPanel").scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (err) {
      $("previewBody").textContent = `Could not load preview: ${err.message}`;
    }
  }

  // ---------- new run modal ----------
  async function openRunModal() {
    $("runModal").hidden = false;
    $("formError").hidden = true;
    $("configFields").innerHTML = '<div class="empty-small">Loading configuration…</div>';
    $("submitRun").disabled = true;
    try {
      const meta = await api("/api/config");
      state.configMeta = meta;
      populateRunForm(meta);
      $("submitRun").disabled = false;
    } catch (err) {
      showFormError(`Could not load config: ${err.message}`);
    }
  }

  function closeRunModal() {
    $("runModal").hidden = true;
  }

  function showFormError(message) {
    const box = $("formError");
    box.textContent = message;
    box.hidden = false;
  }

  function populateRunForm(meta) {
    const samples = meta.samples || [];
    $("sampleSelect").innerHTML = samples.length
      ? samples.map((sample) => `<option value="${esc(sample)}">${esc(sample)}</option>`).join("")
      : '<option value="">No sample images found</option>';
    $("customImage").value = "";
    $("runName").value = "";

    const fields = meta.fields || [];
    $("configFields").innerHTML = fields
      .map((field) => {
        const label = field.name.replace(/_/g, " ");
        const id = `cfg-${field.name}`;
        let input = "";
        if (field.type === "choice") {
          input = `<select id="${esc(id)}" data-config-field="${esc(field.name)}" data-kind="str">${(
            field.choices || []
          )
            .map(
              (choice) =>
                `<option value="${esc(choice)}" ${
                  String(choice) === String(field.default) ? "selected" : ""
                }>${esc(choice)}</option>`
            )
            .join("")}</select>`;
        } else if (field.type === "bool") {
          input = `<input id="${esc(id)}" type="checkbox" data-config-field="${esc(
            field.name
          )}" data-kind="bool" ${field.default ? "checked" : ""}>`;
        } else if (field.type === "int" || field.type === "float") {
          input = `<input id="${esc(id)}" type="number" step="${field.type === "float" ? "any" : "1"}" value="${esc(
            field.default
          )}" data-config-field="${esc(field.name)}" data-kind="${field.type}">`;
        } else {
          input = `<input id="${esc(id)}" type="text" value="${esc(
            field.default
          )}" data-config-field="${esc(field.name)}" data-kind="str">`;
        }
        return `<label class="field" for="${esc(id)}"><span>${esc(label)}</span>${input}</label>`;
      })
      .join("");

    const checkbox = $("renderDesmos");
    const option = $("desmosOption");
    checkbox.checked = Boolean(meta.desmos_available);
    checkbox.disabled = !meta.desmos_available;
    option.classList.toggle("disabled", !meta.desmos_available);
    $("desmosHint").textContent = meta.desmos_available
      ? "Renders viewer.html in headless Chrome after the pipeline finishes (slower; trial-key watermark may appear)."
      : "Set DESMOS_API_KEY in .env (and install Playwright) to enable live Desmos screenshots.";
  }

  function readRunForm() {
    const custom = $("customImage").value.trim();
    const image = custom || $("sampleSelect").value;
    if (!image) throw new Error("choose or enter an image path");
    const config = {};
    document.querySelectorAll("[data-config-field]").forEach((input) => {
      const name = input.dataset.configField;
      const kind = input.dataset.kind;
      if (kind === "bool") {
        config[name] = Boolean(input.checked);
      } else if (kind === "int") {
        if (input.value === "" || !Number.isFinite(Number(input.value))) {
          throw new Error(`${name} must be an integer`);
        }
        config[name] = parseInt(input.value, 10);
      } else if (kind === "float") {
        if (input.value === "" || !Number.isFinite(Number(input.value))) {
          throw new Error(`${name} must be a number`);
        }
        config[name] = parseFloat(input.value);
      } else {
        config[name] = input.value;
      }
    });
    return {
      image,
      config,
      name: $("runName").value.trim() || undefined,
      render_desmos: $("renderDesmos").checked,
    };
  }

  async function submitRun(event) {
    event.preventDefault();
    $("formError").hidden = true;
    let payload;
    try {
      payload = readRunForm();
    } catch (err) {
      showFormError(err.message);
      return;
    }
    $("submitRun").disabled = true;
    $("submitRun").textContent = "Starting…";
    try {
      const job = await api("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      closeRunModal();
      toast(`Started ${job.run_id}`);
      startJobPolling(job);
    } catch (err) {
      showFormError(err.message);
    } finally {
      $("submitRun").disabled = false;
      $("submitRun").textContent = "Run pipeline";
    }
  }

  // ---------- job polling ----------
  function setLivePill(running) {
    const pill = $("livePill");
    pill.classList.toggle("running", Boolean(running));
    pill.innerHTML = running
      ? '<span class="pulse"></span> pipeline running'
      : '<span class="pulse"></span> auto-refresh';
  }

  function startJobPolling(job) {
    clearInterval(state.jobTimer);
    state.job = job;
    setLivePill(true);
    selectRun(job.run_id);
    loadRuns({ autoSelect: false });
    state.jobTimer = setInterval(async () => {
      if (!state.job) return;
      try {
        const current = await api(`/api/jobs?id=${encodeURIComponent(state.job.id)}`);
        state.job = current;
        if (current.state === "running") {
          loadRuns({ autoSelect: false });
          renderRunList();
          return;
        }
        clearInterval(state.jobTimer);
        state.jobTimer = null;
        setLivePill(false);
        const finished = current;
        state.job = null;
        await loadRuns({ autoSelect: false });
        if (current.run_id === state.currentRun) loadRunDetail(true);
        if (finished.state === "done") {
          if (finished.warning) toast(finished.warning, true);
          else toast(`Finished ${finished.run_id}`);
        } else {
          toast(finished.error || `Run failed: ${finished.run_id}`, true);
        }
        renderRunList();
      } catch (err) {
        clearInterval(state.jobTimer);
        state.jobTimer = null;
        state.job = null;
        setLivePill(false);
        toast(`Job polling failed: ${err.message}`, true);
      }
    }, 1000);
  }

  // ---------- wiring ----------
  function wireEvents() {
    $("newRunBtn").addEventListener("click", openRunModal);
    $("welcomeNewBtn").addEventListener("click", openRunModal);
    $("modalClose").addEventListener("click", closeRunModal);
    $("cancelRun").addEventListener("click", closeRunModal);
    $("runModal").addEventListener("click", (event) => {
      if (event.target === $("runModal")) closeRunModal();
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && !$("runModal").hidden) closeRunModal();
    });
    $("runForm").addEventListener("submit", submitRun);
    $("runSearch").addEventListener("input", renderRunList);
    $("runList").addEventListener("click", (event) => {
      const item = event.target.closest(".run-item");
      if (item && item.dataset.runId) selectRun(item.dataset.runId);
    });
    $("refreshBtn").addEventListener("click", async () => {
      await loadRuns({ autoSelect: false });
      if (state.currentRun) await loadRunDetail(true);
    });
    $("artifactsGrid").addEventListener("click", (event) => {
      const button = event.target.closest("button[data-preview]");
      if (button) showPreview(button.dataset.preview);
    });
    $("previewClose").addEventListener("click", closePreview);
    $("runModal").hidden = true;
  }

  wireEvents();
  loadRuns();
  state.runsTimer = setInterval(() => {
    if (document.visibilityState !== "hidden" && !state.job) {
      loadRuns({ autoSelect: false });
    }
  }, 5000);
})();
