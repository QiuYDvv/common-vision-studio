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

function formatNumber(value, digits = 2) { return value === null || value === undefined ? "-" : Number(value).toFixed(digits); }

function renderTargets(result) {
  const body = $("targets");
  const balls = result?.balls || [];
  if (!balls.length) {
    body.innerHTML = '<tr><td colspan="7" class="muted">暂无检测结果</td></tr>';
    $("frame-source").textContent = "-";
    $("quality").textContent = "光流质量 -";
    return;
  }
  const sourceNames = { ransac: "RANSAC", yolo_box: "YOLO 框", cached_ransac: "缓存精修", tracked: "光流" };
  body.replaceChildren(...balls.map((ball, index) => {
    const row = document.createElement("tr");
    const values = [
      ball.track_id === null || ball.track_id === undefined ? `#${index + 1}` : `T${ball.track_id}`,
      ball.track_state === "confirmed" ? "已确认" : "待确认",
      `(${formatNumber(ball.center_px[0])}, ${formatNumber(ball.center_px[1])})`,
      `${formatNumber(ball.radius_px)} px`,
      formatNumber(ball.confidence, 3),
      `${formatNumber(ball.measurement_confidence, 3)} / ${ball.geometry_valid ? "有效" : "拒绝"}`,
      sourceNames[ball.source] || ball.source,
    ];
    values.forEach((value) => { const cell = document.createElement("td"); cell.textContent = value; row.appendChild(cell); });
    return row;
  }));
  $("frame-source").textContent = result.frame_source === "tracked" ? "光流帧" : "YOLO 校正帧";
  $("quality").textContent = `追踪 ${result.tracking_valid ? "可用" : "禁止"} / 确认 ${result.confirmed_count || 0} / 几何有效 ${result.geometry_valid_count || 0} / 光流 ${formatNumber(result.tracking_quality, 3)}`;
}

function render(state) {
  const running = state.running;
  const camera = state.camera || {};
  const result = state.result;
  $("connection").textContent = running ? (state.last_error ? "追踪异常" : "追踪中") : "未启动";
  $("connection").style.color = state.last_error ? "#b33a3a" : "#087f8c";
  $("camera-state").textContent = camera.active_backend || "-";
  $("camera-error").textContent = state.last_error || camera.camera_error || "";
  $("model-state").textContent = state.model_exists
    ? "模型已找到"
    : "可选能力未启用 / Optional capability disabled";
  $("model-state").style.color = state.model_exists ? "#087f8c" : "#b33a3a";
  const native = state.native_backends || {};
  $("native-state").textContent = `C++ NCNN ${native.ncnn_available ? "可用" : "未编译"} / C++ 圆拟合 ${native.circle_available ? "可用" : "未编译"}`;
  const values = {
    "processing-fps": state.processing_fps ? `${state.processing_fps} Hz` : "-",
    "input-frame": state.last_input_frame_id >= 0 ? state.last_input_frame_id : "-",
    processed: state.processed_frames,
    skipped: state.skipped_frames,
    corrections: state.correction_requests,
    "ball-count": result ? result.count : "-",
  };
  Object.entries(values).forEach(([id, value]) => { $(id).textContent = value; });
  $("start").disabled = running;
  $("stop").disabled = !running;
  Object.entries(state.settings || {}).forEach(([name, value]) => {
    const field = form.elements[name];
    if (field && document.activeElement !== field) field.value = value;
  });
  showStream(running);
  renderTargets(result);
}

async function refresh() {
  try { render(await api("/api/status")); }
  catch (error) { $("connection").textContent = "连接失败"; message(error.message, true); }
}

async function run(path, method, success = "") {
  try {
    await api(path, { method });
    message(success);
    await refresh();
  } catch (error) { message(error.message, true); }
}

$("start").addEventListener("click", () => run("/api/start", "POST"));
$("stop").addEventListener("click", () => run("/api/stop", "POST", "已停止"));
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const data = Object.fromEntries(new FormData(form));
  ["image_size", "detection_interval", "ncnn_threads"].forEach((name) => { data[name] = Number(data[name]); });
  ["confidence", "iou_threshold", "track_scale"].forEach((name) => { data[name] = Number(data[name]); });
  try {
    await api("/api/settings", { method: "POST", body: JSON.stringify(data) });
    message("参数已应用");
    await refresh();
  } catch (error) { message(error.message, true); }
});

refresh();
setInterval(refresh, 1000);
