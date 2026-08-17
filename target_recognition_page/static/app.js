const baseUrl = document.body.dataset.baseUrl;
const elements = {
  video: document.querySelector("#video"), summary: document.querySelector("#summary"),
  recognizers: document.querySelector("#recognizers"), targets: document.querySelector("#targets"),
  rawJson: document.querySelector("#rawJson"), systemState: document.querySelector("#systemState"),
  modelSelect: document.querySelector("#modelSelect"), modelState: document.querySelector("#modelState"),
  modelButton: document.querySelector("#modelButton"),
};
let controlsBuilt = false;

async function api(path, options = {}) {
  const response = await fetch(`${baseUrl}${path}`, {
    headers: {"Content-Type": "application/json"}, ...options,
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || `HTTP ${response.status}`);
  return payload;
}

function text(value) { return value === null || value === undefined ? "--" : String(value); }
function html(value) {
  return text(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&#039;");
}

function buildRecognizerControls(recognizers) {
  elements.recognizers.replaceChildren();
  for (const [name, state] of Object.entries(recognizers)) {
    const row = document.createElement("label");
    row.className = "recognizer";
    row.innerHTML = `<input type="checkbox" data-name="${html(name)}" ${state.enabled ? "checked" : ""}>
      <strong>${html(name)}</strong><label>每 <input type="number" min="1" max="120" value="${Number(state.interval)}" data-interval="${html(name)}"> 帧</label>
      <small data-health="${html(name)}"></small>`;
    elements.recognizers.append(row);
  }
  for (const input of elements.recognizers.querySelectorAll("input")) input.addEventListener("change", saveRecognizerSettings);
  controlsBuilt = true;
}

async function saveRecognizerSettings() {
  const recognizers = {};
  for (const checkbox of elements.recognizers.querySelectorAll("input[type=checkbox]")) {
    const name = checkbox.dataset.name;
    const interval = Number(elements.recognizers.querySelector(`[data-interval="${name}"]`).value);
    recognizers[name] = {enabled: checkbox.checked, interval};
  }
  try { await api("/api/settings", {method: "POST", body: JSON.stringify({recognizers})}); }
  catch (error) { elements.summary.textContent = error.message; elements.summary.className = "error"; }
}

function updateModels(models) {
  const registry = models.registry || {models: []};
  const selected = elements.modelSelect.value;
  elements.modelSelect.replaceChildren();
  const placeholder = document.createElement("option");
  placeholder.value = "";
  placeholder.textContent = registry.models.length ? "选择模型" : "没有注册模型";
  elements.modelSelect.append(placeholder);
  for (const model of registry.models) {
    const option = document.createElement("option");
    option.value = model.id;
    option.textContent = `${model.id} (${model.backend})`;
    elements.modelSelect.append(option);
  }
  if ([...elements.modelSelect.options].some(option => option.value === selected)) elements.modelSelect.value = selected;
  const yolo = models.yolo || {};
  elements.modelState.textContent = models.switching
    ? `正在预热 ${models.switching}`
    : models.switch_error
      ? `切换失败：${models.switch_error}`
      : yolo.active_model
        ? `当前模型：${yolo.active_model} / ${yolo.backend}`
        : "可选能力未启用 / Optional capability disabled";
  elements.modelState.className = models.switch_error ? "hint error" : "hint";
  elements.modelButton.disabled = Boolean(models.switching) || !registry.models.length;
}

function updateTargets(results) {
  elements.targets.replaceChildren();
  for (const target of results.targets || []) {
    const row = document.createElement("tr");
    const extra = target.attributes?.payload || target.attributes?.text ||
      (target.attributes?.order ? target.attributes.order.join(" → ") : target.attributes?.marker_id ?? "");
    row.innerHTML = `<td>${html(target.target_id)}</td><td>${html(target.category)}</td>
      <td>${target.center.x.toFixed(1)}, ${target.center.y.toFixed(1)}</td>
      <td>${target.confidence.toFixed(3)}</td><td>${target.distance_m === null ? "--" : `${target.distance_m.toFixed(3)} m`}</td>
      <td>${html(target.recognizer)}</td><td title="${html(extra)}">${html(extra)}</td>`;
    elements.targets.append(row);
  }
  if (!(results.targets || []).length) {
    const row = document.createElement("tr"); row.innerHTML = `<td colspan="7">当前没有目标</td>`; elements.targets.append(row);
  }
  elements.rawJson.textContent = JSON.stringify(results, null, 2);
}

function updateStatus(state) {
  if (!controlsBuilt) buildRecognizerControls(state.recognizers || {});
  for (const [name, recognizer] of Object.entries(state.recognizers || {})) {
    const health = elements.recognizers.querySelector(`[data-health="${name}"]`);
    if (health) health.textContent = recognizer.last_error
      ? `错误：${recognizer.last_error}` : `p95 ${recognizer.latency_ms.p95} ms，最近 ${recognizer.last_target_count} 个目标`;
  }
  elements.summary.textContent = state.last_error
    ? `错误：${state.last_error}` : state.running ? `${state.processing_fps} FPS / ${state.results.target_count} 个目标` : "已停止";
  elements.summary.className = state.last_error ? "error" : "";
  const rows = {
    "共享相机": state.camera.running ? `${state.camera.active_backend} / ${state.camera.actual_fps} FPS` : "未运行",
    "相机标定": state.calibration.available ? `${state.calibration.image_size.join("×")}` : "不可用",
    "输入帧": state.last_input_frame_id,
    "跳过帧": state.skipped_frames,
  };
  elements.systemState.innerHTML = Object.entries(rows).map(([key, value]) => `<dt>${html(key)}</dt><dd>${html(value)}</dd>`).join("");
  updateTargets(state.results);
  updateModels(state.models);
}

async function refresh() {
  try { updateStatus(await api("/api/status")); }
  catch (error) { elements.summary.textContent = error.message; elements.summary.className = "error"; }
}

document.querySelector("#startButton").addEventListener("click", async () => {
  try {
    await api("/api/start", {method: "POST", body: "{}"});
    elements.video.src = `${baseUrl}/video_feed?ts=${Date.now()}`;
    await refresh();
  } catch (error) { elements.summary.textContent = error.message; }
});
document.querySelector("#stopButton").addEventListener("click", async () => {
  try { await api("/api/stop", {method: "POST", body: "{}"}); elements.video.removeAttribute("src"); await refresh(); }
  catch (error) { elements.summary.textContent = error.message; }
});
document.querySelector("#reloadButton").addEventListener("click", async () => {
  try { await api("/api/resources/reload", {method: "POST", body: "{}"}); await refresh(); }
  catch (error) { elements.summary.textContent = error.message; }
});
elements.modelButton.addEventListener("click", async () => {
  if (!elements.modelSelect.value) return;
  try { await api("/api/models/activate", {method: "POST", body: JSON.stringify({model_id: elements.modelSelect.value})}); await refresh(); }
  catch (error) { elements.modelState.textContent = error.message; elements.modelState.className = "hint error"; }
});

refresh();
setInterval(refresh, 1000);
