const base = document.body.dataset.base;
const $ = (id) => document.getElementById(id);
const form = $("settings-form");
const video = $("video");

async function api(path, options = {}) {
  const response = await fetch(`${base}${path}`, { headers: { "Content-Type": "application/json" }, ...options });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "请求失败");
  return data;
}

function message(text = "", error = false) {
  $("message").textContent = text;
  $("message").classList.toggle("error", error);
}

function showStream(running) {
  if (running && !video.hasAttribute("src")) video.src = `${base}/video_feed?${Date.now()}`;
  if (!running) video.removeAttribute("src");
  video.hidden = !running;
  $("video-empty").hidden = running;
}

function formatPoint(point) { return point ? `(${Number(point[0]).toFixed(1)}, ${Number(point[1]).toFixed(1)})` : "-"; }

function setCalibrationValue(id, value) {
  const field = $(id);
  if (!field || document.activeElement === field) return;
  field.value = Number(value).toFixed(1);
}

function updateCalibrationFields(result) {
  const laserReady = Boolean(result?.laser_detected && result?.laser_observed && Array.isArray(result.laser_pixel));
  const height = result?.debug?.board_height_px;
  const heightReady = Number.isFinite(Number(height));
  if (laserReady) {
    setCalibrationValue("default-u", result.laser_pixel[0]);
    setCalibrationValue("default-v", result.laser_pixel[1]);
    setCalibrationValue("sample-u", result.laser_pixel[0]);
    setCalibrationValue("sample-v", result.laser_pixel[1]);
  }
  if (heightReady) setCalibrationValue("sample-height", height);
  $("save-default").disabled = !laserReady;
  $("save-sample").disabled = !(laserReady && heightReady);
  const state = $("calibration-live-state");
  if (state) {
    state.textContent = laserReady
      ? (heightReady ? "已读取当前激光点和靶纸高度" : "已读取激光点，等待靶纸高度")
      : "等待当前帧识别激光点";
    state.classList.toggle("bad", !laserReady);
  }
}

function renderValidity(result) {
  const values = result ? {
    "原始靶框": result.raw_target_detected,
    "跟踪靶框": result.tracked_target_valid,
    "单应矩阵": result.homography_valid,
    "相机标定": result.calibration_valid,
    "激光观测": result.laser_observed,
    "激光参考": result.laser_reference_calibrated,
    "控制允许": result.control_allowed,
  } : {};
  $("validity").replaceChildren(...Object.entries(values).map(([name, ok]) => {
    const item = document.createElement("span"); item.textContent = `${name}: ${ok ? "有效" : "无效"}`; item.className = ok ? "valid" : "invalid"; return item;
  }));
}

function render(state) {
  const running = state.running;
  const result = state.result;
  const camera = state.camera || {};
  $("connection").textContent = running ? (state.last_error ? "异常" : "运行中") : "未启动";
  $("connection").classList.toggle("bad", Boolean(state.last_error));
  $("camera-state").textContent = camera.active_backend || "-";
  $("camera-error").textContent = state.last_error || camera.camera_error || "";
  const calibration = state.calibration || {};
  $("calibration-state").textContent = calibration.available ? `标定 ${calibration.image_size.join("x")}` : (calibration.error || "标定不可用");
  $("calibration-state").classList.toggle("bad", !calibration.available);
  const reference = state.laser_reference || {};
  $("laser-reference-state").textContent = reference.calibrated ? `已标定 ${reference.samples} 个高度样本` : (reference.error || "未标定");
  $("laser-reference-state").classList.toggle("bad", !reference.calibrated);
  $("processing-fps").textContent = state.processing_fps ? `${state.processing_fps} Hz` : "-";
  $("input-frame").textContent = state.last_input_frame_id >= 0 ? state.last_input_frame_id : "-";
  $("board-confidence").textContent = result ? Number(result.board_confidence).toFixed(3) : "-";
  $("target-pixel").textContent = formatPoint(result?.target_pixel);
  $("laser-pixel").textContent = formatPoint(result?.laser_pixel);
  $("control-output").textContent = result ? `(${Number(result.control.pan).toFixed(3)}, ${Number(result.control.tilt).toFixed(3)})` : "-";
  $("result-state").textContent = result ? (result.control_allowed ? "控制链路有效" : "仅诊断") : "暂无结果";
  updateCalibrationFields(result);
  Object.entries(state.settings || {}).forEach(([name, value]) => {
    const field = form.elements[name]; if (!field || document.activeElement === field) return;
    if (field.type === "checkbox") field.checked = Boolean(value); else if (name === "ring_radii_mm") field.value = value.join(","); else field.value = value;
  });
  renderValidity(result);
  $("start").disabled = running; $("stop").disabled = !running; showStream(running);
}

async function refresh() { try { render(await api("/api/status")); } catch (error) { message(error.message, true); $("connection").textContent = "连接失败"; } }
async function run(path, method, success = "") { try { await api(path, { method }); message(success); await refresh(); } catch (error) { message(error.message, true); } }

$("start").addEventListener("click", () => run("/api/start", "POST"));
$("stop").addEventListener("click", () => run("/api/stop", "POST", "已停止"));
$("reset").addEventListener("click", () => run("/api/reset", "POST", "已复位"));
$("save-default").addEventListener("click", async () => {
  try {
    await api("/api/laser-reference/default", { method: "POST", body: JSON.stringify({ use_current: true }) });
    message("已保存固定参考点"); await refresh();
  } catch (error) { message(error.message, true); }
});
$("save-sample").addEventListener("click", async () => {
  try {
    await api("/api/laser-reference/sample", { method: "POST", body: JSON.stringify({ use_current: true }) });
    message("已保存激光高度样本"); await refresh();
  } catch (error) { message(error.message, true); }
});
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const data = Object.fromEntries(new FormData(form));
  ["require_calibration", "laser_detection_enabled", "allow_reference_fallback", "require_fresh_target", "ring_loop"].forEach((name) => { data[name] = form.elements[name].checked; });
  ["seconds_per_ring", "dwell_seconds"].forEach((name) => { data[name] = Number(data[name]); });
  try { await api("/api/settings", { method: "POST", body: JSON.stringify(data) }); message("参数已应用"); await refresh(); } catch (error) { message(error.message, true); }
});

refresh();
setInterval(refresh, 1000);
