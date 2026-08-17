const base = document.body.dataset.base;
const $ = (id) => document.getElementById(id);
const form = $("settings-form");
const video = $("video");

async function api(path, options = {}) {
  const response = await fetch(`${base}${path}`, {
    headers: { "Content-Type": "application/json" }, ...options,
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "请求失败");
  return data;
}

function message(text = "", error = false) {
  $("message").textContent = text;
  $("message").style.color = error ? "#b33a3a" : "";
}

function showStream(running) {
  if (running && !video.hasAttribute("src")) video.src = `${base}/video_feed?${Date.now()}`;
  if (!running) video.removeAttribute("src");
  video.hidden = !running;
  $("video-empty").hidden = running;
}

function renderCaptures(names) {
  const box = $("captures");
  box.innerHTML = names.length ? names.map((name) =>
    `<span class="capture-item"><a href="${base}/captures/${name}" target="_blank">${name}</a>` +
    `<button type="button" data-name="${name}" title="删除 ${name}">×</button></span>`
  ).join("") : '<span class="muted">暂无图像</span>';
  box.querySelectorAll("button").forEach((button) => button.addEventListener("click", () =>
    run(`/api/captures/${button.dataset.name}`, "DELETE", (data) => `已删除 ${data.deleted}`)
  ));
}

function controlValue(name, value) {
  if (value === null || value === undefined) return "-";
  if (name === "resolution") return `${value.width} x ${value.height}`;
  return String(value);
}

function renderControls(controls = {}) {
  const labels = { auto: "自动", manual: "手动", unsupported: "不支持" };
  Object.entries(controls).forEach(([name, state]) => {
    const row = $(`control-${name}`);
    if (!row) return;
    const mode = row.querySelector(".mode");
    mode.textContent = labels[state.mode] || "未启动";
    mode.className = `mode ${state.mode || ""}`;
    row.querySelector(".requested").textContent = controlValue(name, state.requested) +
      (state.unit && name !== "resolution" ? ` ${state.unit}` : "");
    row.querySelector(".actual").textContent = controlValue(name, state.actual) +
      (state.actual !== null && state.actual !== undefined && state.unit && name !== "resolution" ? ` ${state.unit}` : "");
  });
}

function render(state) {
  const running = state.running;
  const values = {
    "frame-count": `${state.frame_count} 帧`, "actual-fps": state.actual_fps ? `${state.actual_fps} Hz` : "-",
    latency: state.frame_count ? `${state.read_latency_ms} ms` : "-",
    "max-latency": state.frame_count ? `${state.max_latency_ms} ms` : "-",
    interval: state.frame_interval_ms ? `${state.frame_interval_ms} ms` : "-", dropped: state.frame_count ? state.dropped_frames : "-",
    failures: state.read_failures, "capture-count": `${state.capture_count} 张`, backend: state.active_backend || state.settings.camera_backend,
  };
  Object.entries(values).forEach(([id, value]) => { $(id).textContent = value; });
  $("connection").textContent = running ? (state.reconnecting ? "重连中" : state.camera_error ? "采集异常" : "采集中") : "未启动";
  $("connection").style.color = state.camera_error ? "#b33a3a" : "#087f8c";
  $("camera-error").textContent = state.camera_error || "";
  $("start").disabled = running;
  $("stop").disabled = !running;
  $("capture").disabled = !running || !state.frame_ready;
  Object.entries(state.settings).forEach(([name, value]) => {
    const field = form.elements[name];
    if (field && document.activeElement !== field) field.value = value;
  });
  showStream(running);
  renderControls(state.controls);
  renderCaptures(state.captures);
}

async function refresh() {
  try { render(await api("/api/status")); }
  catch (error) { $("connection").textContent = "连接失败"; message(error.message, true); }
}

async function run(path, method, success) {
  try {
    const data = await api(path, { method });
    message(typeof success === "function" ? success(data) : success);
    await refresh();
  } catch (error) { message(error.message, true); }
}

$("start").addEventListener("click", () => run("/api/start", "POST", ""));
$("stop").addEventListener("click", () => run("/api/stop", "POST", "已停止"));
$("capture").addEventListener("click", () => run("/api/capture", "POST", (data) => `已保存 ${data.name}`));

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const data = Object.fromEntries(new FormData(form));
  ["camera_index", "width", "height", "fps", "exposure", "white_balance", "gain"].forEach((name) => { data[name] = Number(data[name]); });
  try {
    await api("/api/settings", { method: "POST", body: JSON.stringify(data) });
    message("参数已应用");
    await refresh();
  } catch (error) { message(error.message, true); }
});

refresh();
setInterval(refresh, 1000);
