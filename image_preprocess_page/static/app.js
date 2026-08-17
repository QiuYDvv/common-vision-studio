const base = document.body.dataset.base;
const $ = (id) => document.getElementById(id);
const form = $("settings-form");
const roiPicker = {
  sourceWidth: 0,
  sourceHeight: 0,
  roi: null,
  dragStart: null,
  pointerId: null,
};

async function api(path, options = {}) {
  const response = await fetch(`${base}${path}`, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "请求失败");
  return data;
}

function jsonOptions(method, body) {
  return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

function setMessage(id, text = "", error = false) {
  $(id).textContent = text;
  $(id).style.color = error ? "#b33a3a" : "";
}
const message = (text, error) => setMessage("message", text, error);
const cameraMessage = (text, error) => setMessage("camera-message", text, error);

function updateForm(settings) {
  Object.entries(settings).forEach(([name, value]) => {
    const field = form.elements[name];
    if (!field || document.activeElement === field) return;
    field.type === "checkbox" ? field.checked = Boolean(value) : field.value = value;
  });
}

function formData() {
  const data = Object.fromEntries(new FormData(form));
  ["roi_enabled", "background_enabled", "gamma_enabled", "clahe_enabled"].forEach((name) => { data[name] = Boolean(form.elements[name].checked); });
  ["roi_x", "roi_y", "roi_width", "roi_height", "background_sigma", "background_offset", "gamma", "clahe_clip_limit", "clahe_grid_size"].forEach((name) => { data[name] = Number(data[name]); });
  return data;
}

function setRoiFields(roi, enabled = true) {
  form.elements.roi_enabled.checked = enabled;
  form.elements.roi_x.value = enabled ? roi.x : 0;
  form.elements.roi_y.value = enabled ? roi.y : 0;
  form.elements.roi_width.value = enabled ? roi.width : 0;
  form.elements.roi_height.value = enabled ? roi.height : 0;
}

function roiPoint(event) {
  const image = $("roi-source-image");
  const rect = image.getBoundingClientRect();
  if (!rect.width || !rect.height || !roiPicker.sourceWidth || !roiPicker.sourceHeight) return null;
  return {
    x: Math.max(0, Math.min(roiPicker.sourceWidth, (event.clientX - rect.left) / rect.width * roiPicker.sourceWidth)),
    y: Math.max(0, Math.min(roiPicker.sourceHeight, (event.clientY - rect.top) / rect.height * roiPicker.sourceHeight)),
  };
}

function roiFromPoints(first, second) {
  const x = Math.min(roiPicker.sourceWidth - 1, Math.floor(Math.min(first.x, second.x)));
  const y = Math.min(roiPicker.sourceHeight - 1, Math.floor(Math.min(first.y, second.y)));
  const right = Math.max(x + 1, Math.min(roiPicker.sourceWidth, Math.ceil(Math.max(first.x, second.x))));
  const bottom = Math.max(y + 1, Math.min(roiPicker.sourceHeight, Math.ceil(Math.max(first.y, second.y))));
  return {
    x,
    y,
    width: right - x,
    height: bottom - y,
  };
}

function positionRoiSelection(roi, visible = true) {
  const selector = $("roi-selector");
  const image = $("roi-source-image");
  const selection = $("roi-selection");
  if (!visible || !roi || !selector.classList.contains("ready")) {
    selection.hidden = true;
    return;
  }
  const selectorRect = selector.getBoundingClientRect();
  const imageRect = image.getBoundingClientRect();
  selection.style.left = `${imageRect.left - selectorRect.left + roi.x / roiPicker.sourceWidth * imageRect.width}px`;
  selection.style.top = `${imageRect.top - selectorRect.top + roi.y / roiPicker.sourceHeight * imageRect.height}px`;
  selection.style.width = `${roi.width / roiPicker.sourceWidth * imageRect.width}px`;
  selection.style.height = `${roi.height / roiPicker.sourceHeight * imageRect.height}px`;
  selection.hidden = false;
}

function renderRoiPicker(source, stats) {
  const selector = $("roi-selector");
  const image = $("roi-source-image");
  const sourceStats = stats.source || {};
  const roi = stats.roi || {};
  roiPicker.sourceWidth = Number(sourceStats.width || stats.width || 0);
  roiPicker.sourceHeight = Number(sourceStats.height || stats.height || 0);
  roiPicker.roi = roi.enabled ? {
    x: Number(roi.x), y: Number(roi.y), width: Number(roi.width), height: Number(roi.height),
  } : null;
  $("roi-readout").textContent = roi.enabled
    ? `${roi.x}, ${roi.y} · ${roi.width} × ${roi.height}`
    : `全图 · ${roiPicker.sourceWidth} × ${roiPicker.sourceHeight}`;
  if (source && image.src !== source) image.src = source;
  if (image.complete && image.naturalWidth) selector.classList.add("ready");
  if (!roiPicker.dragStart) positionRoiSelection(roiPicker.roi, Boolean(roi.enabled));
}

async function applySettings(done = "参数已应用") {
  const data = await api("/api/settings", jsonOptions("POST", formData()));
  updateForm(data.settings);
  await processImage(true);
  if (done) message(done);
}

function renderStatus(state) {
  const source = state.source || {};
  const camera = state.camera || {};
  $("source-name").textContent = source.name || "-";
  $("source-status").textContent = source.mode === "camera" ? (camera.running ? "摄像头采集中" : "摄像头未启动") : source.mode === "upload" ? "上传图片" : "内置样例";
  $("source-status").style.color = camera.camera_error ? "#b33a3a" : "#087f8c";
  $("camera-start").disabled = camera.running; $("camera-stop").disabled = !camera.running;
  renderLiveStream(source, camera); updateForm(state.settings || {}); renderProfiles(state.profiles || []);
  if (camera.camera_error) cameraMessage(camera.camera_error, true);
}

function renderLiveStream(source, camera) {
  const live = $("live-video");
  const active = source.mode === "camera" && camera.running;
  if (active && !live.hasAttribute("src")) live.src = `${base}/video_feed?${Date.now()}`;
  if (!active) live.removeAttribute("src");
  live.hidden = !active; $("live-empty").hidden = active;
}

function renderProfiles(names) {
  const select = $("profile");
  const selected = select.value;
  select.innerHTML = '<option value="">选择配置</option>' + names.map((name) => `<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`).join("");
  select.value = names.includes(selected) ? selected : ""; $("load-profile").disabled = !select.value;
}

function escapeHtml(value) {
  return String(value).replace(/[&<>'"]/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;" }[char]));
}

function renderStats(stats) {
  const source = stats.source || {};
  const roi = stats.roi || {};
  $("size").textContent = `${source.width || stats.width} x ${source.height || stats.height}`;
  $("roi-summary").textContent = `处理区域 ${roi.x ?? 0}, ${roi.y ?? 0} · ${roi.width || 0} x ${roi.height || 0} · 像素减少 ${stats.pixel_reduction_percent ?? 0}%`;
  const original = stats.original || {};
  const output = stats.output || {};
  [["original-mean", original.mean], ["output-mean", output.mean], ["original-std", original.std], ["output-std", output.std],
   ["original-dark", `${original.dark_percent}%`], ["output-dark", `${output.dark_percent}%`],
   ["original-bright", `${original.bright_percent}%`], ["output-bright", `${output.bright_percent}%`]
  ].forEach(([id, value]) => { $(id).textContent = value ?? "-"; });
  $("processing-time").textContent = `处理耗时 ${stats.processing_ms} ms · 实际处理像素 ${stats.processed_pixels ?? "-"}`;
}

function renderProcess(result) {
  renderRoiPicker(result.images?.source, result.stats || {});
  Object.entries(result.images || {}).forEach(([name, source]) => {
    const image = $(`image-${name}`);
    if (image) image.src = source;
  });
  $("histogram").src = result.histogram; renderStats(result.stats);
  $("processing-status").textContent = `${result.source.name} · ${result.stats.processing_ms} ms`;
}

async function refreshStatus() {
  try { renderStatus(await api("/api/status")); } catch (error) { cameraMessage(error.message, true); }
}

async function processImage(showError = false) {
  try { renderProcess(await api("/api/process")); } catch (error) { if (showError) message(error.message, true); }
}

async function refreshProcess(showError = true) {
  await refreshStatus(); await processImage(showError);
}

async function chooseSource(path, body, errorId = "message") {
  try {
    await api(path, body ? jsonOptions("POST", body) : { method: "POST" });
    await refreshProcess();
  } catch (error) { setMessage(errorId, error.message, true); }
}

async function run(task, id = "message", done = "") {
  try { await task(); if (done) setMessage(id, done); }
  catch (error) { setMessage(id, error.message, true); }
}

async function runCamera(path, success) {
  try {
    const data = await api(path, { method: "POST" });
    cameraMessage(success || "");
    renderStatus(await api("/api/status"));
    if (data.running) await processImage(true);
  } catch (error) { cameraMessage(error.message, true); }
}

$("camera-source").addEventListener("click", async () => {
  chooseSource("/api/source/camera", null, "camera-message");
});
$("camera-start").addEventListener("click", async () => {
  try {
    await api("/api/source/camera", { method: "POST" });
    await runCamera("/api/camera/start", "摄像头已启动");
  } catch (error) { cameraMessage(error.message, true); }
});
$("camera-stop").addEventListener("click", () => runCamera("/api/camera/stop", "摄像头已停止"));

$("sample").addEventListener("change", async (event) => {
  chooseSource("/api/source/sample", { name: event.target.value });
});

$("upload").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  await run(async () => {
    const body = new FormData(); body.append("file", file);
    await api("/api/source/upload", { method: "POST", body });
    await refreshProcess();
  }, "message", `已加载 ${file.name}`);
  event.target.value = "";
});

$("roi-source-image").addEventListener("load", () => {
  $("roi-selector").classList.add("ready");
  requestAnimationFrame(() => positionRoiSelection(roiPicker.roi, Boolean(roiPicker.roi)));
});

$("roi-selector").addEventListener("pointerdown", (event) => {
  if (event.button !== 0 || !$("roi-selector").classList.contains("ready")) return;
  const point = roiPoint(event);
  if (!point) return;
  event.preventDefault();
  roiPicker.pointerId = event.pointerId;
  roiPicker.dragStart = { ...point, clientX: event.clientX, clientY: event.clientY };
  $("roi-selector").setPointerCapture(event.pointerId);
  positionRoiSelection({ x: Math.floor(point.x), y: Math.floor(point.y), width: 1, height: 1 });
});

$("roi-selector").addEventListener("pointermove", (event) => {
  if (roiPicker.pointerId !== event.pointerId || !roiPicker.dragStart) return;
  const point = roiPoint(event);
  if (point) positionRoiSelection(roiFromPoints(roiPicker.dragStart, point));
});

async function finishRoiSelection(event) {
  if (roiPicker.pointerId !== event.pointerId || !roiPicker.dragStart) return;
  const start = roiPicker.dragStart;
  const point = roiPoint(event);
  roiPicker.dragStart = null;
  roiPicker.pointerId = null;
  if ($("roi-selector").hasPointerCapture(event.pointerId)) $("roi-selector").releasePointerCapture(event.pointerId);
  if (!point || Math.hypot(event.clientX - start.clientX, event.clientY - start.clientY) < 4) {
    positionRoiSelection(roiPicker.roi, Boolean(roiPicker.roi));
    return;
  }
  const roi = roiFromPoints(start, point);
  roiPicker.roi = roi;
  setRoiFields(roi, true);
  $("roi-readout").textContent = `${roi.x}, ${roi.y} · ${roi.width} × ${roi.height}`;
  positionRoiSelection(roi);
  try { await applySettings("ROI 已应用"); }
  catch (error) { message(error.message, true); }
}

$("roi-selector").addEventListener("pointerup", finishRoiSelection);
$("roi-selector").addEventListener("pointercancel", (event) => {
  if (roiPicker.pointerId !== event.pointerId) return;
  roiPicker.dragStart = null;
  roiPicker.pointerId = null;
  positionRoiSelection(roiPicker.roi, Boolean(roiPicker.roi));
});

$("roi-reset").addEventListener("click", async () => {
  setRoiFields({ x: 0, y: 0, width: 0, height: 0 }, false);
  roiPicker.roi = null;
  positionRoiSelection(null, false);
  try { await applySettings("已恢复全图处理"); }
  catch (error) { message(error.message, true); }
});

window.addEventListener("resize", () => positionRoiSelection(roiPicker.roi, Boolean(roiPicker.roi)));

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  await run(() => applySettings(""), "message", "参数已应用");
});

$("save-profile").addEventListener("click", async () => {
  const name = $("profile-name").value.trim();
  await run(async () => {
    await api("/api/profiles", jsonOptions("POST", { name }));
    await refreshStatus();
    $("profile").value = name;
    $("load-profile").disabled = false;
  }, "message", `已保存配置 ${name}`);
});

$("profile").addEventListener("change", (event) => { $("load-profile").disabled = !event.target.value; });
$("load-profile").addEventListener("click", async () => {
  const name = $("profile").value;
  if (!name) return;
  await run(async () => {
    const data = await api(`/api/profiles/${encodeURIComponent(name)}`);
    updateForm(data.settings);
    await processImage(true);
  }, "message", `已加载配置 ${name}`);
});

async function refresh() {
  await refreshStatus();
  await processImage(false);
}

refresh();
setInterval(refresh, 1000);
