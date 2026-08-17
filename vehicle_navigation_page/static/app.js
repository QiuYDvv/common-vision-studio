const base = document.body.dataset.baseUrl;
const $ = (id) => document.getElementById(id);
let route = [];
let settingsLoaded = false;

function value(number, digits = 2, suffix = "") {
  return number === null || number === undefined ? "—" : `${Number(number).toFixed(digits)}${suffix}`;
}

function showError(message) {
  $("error").textContent = message || "";
  $("error").classList.toggle("hidden", !message);
}

async function api(path, options = {}) {
  const response = await fetch(`${base}${path}`, {
    headers: {"Content-Type": "application/json"},
    ...options,
  });
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || `HTTP ${response.status}`);
  return body;
}

function loadSettings(settings) {
  if (settingsLoaded) return;
  $("polarity").value = settings.polarity;
  $("roi-top").value = settings.roi_top_ratio;
  $("confidence").value = settings.confidence_threshold;
  $("lookahead").value = settings.lookahead_norm;
  $("perspective").checked = settings.perspective_enabled;
  $("source-points").value = (settings.source_points_norm || []).map((point) => point.join(",")).join("; ");
  $("ground-width").value = settings.ground_width_m;
  $("ground-depth").value = settings.ground_depth_m;
  $("require-calibration").checked = settings.require_calibration;
  $("require-perspective").checked = settings.require_metric_perspective;
  $("target-enabled").checked = settings.target_enabled;
  $("marker-size").value = settings.marker_size_m;
  settingsLoaded = true;
}

function render(state) {
  const result = state.results || {};
  const line = result.line || {};
  const events = result.events || {};
  const nav = result.navigation || {};
  const recovery = result.recovery || {};
  const target = result.target || {};
  $("run-state").textContent = state.running ? "运行中" : "已停止";
  $("run-state").classList.toggle("running", state.running);
  $("offset").textContent = value(line.center_offset_norm, 3);
  $("offset-metric").textContent = line.center_offset_m == null ? "未完成米制标定" : value(line.center_offset_m * 100, 1, " cm");
  $("heading").textContent = value(line.heading_error_deg, 2, "°");
  $("curvature").textContent = value(line.curvature_per_m ?? line.curvature_norm, 4);
  $("curvature-metric").textContent = line.curvature_per_m == null ? "归一化" : "1/m";
  $("line-confidence").textContent = `${Math.round(Number(line.confidence || 0) * 100)}%`;
  $("line-state").textContent = line.detected ? "已检测" : "未检测";
  $("fps").textContent = `${Number(state.processing_fps || 0).toFixed(1)} FPS`;
  $("latency").textContent = `${Number(result.processing_ms || 0).toFixed(1)} ms`;
  $("nav-state").textContent = nav.state || "idle";
  $("command").textContent = nav.command || "hold";
  $("reason").textContent = nav.reason || "—";
  $("intersection").textContent = events.intersection || "none";
  $("directions").textContent = (events.available_directions || []).join("、") || "—";
  const stopDistance = events.stop_line_distance_m == null ? "" : `，${Number(events.stop_line_distance_m).toFixed(2)} m`;
  $("stop-line").textContent = events.stop_line ? `已发现${stopDistance}` : "未发现";
  $("target").textContent = target.detected ? `${target.category} / ${target.target_id}` : "未发现";
  $("bearing").textContent = value(target.bearing_deg, 2, "°");
  $("distance").textContent = value(target.distance_m, 3, " m");
  $("lost-frames").textContent = recovery.lost_frames || 0;
  $("search-direction").textContent = recovery.search_direction || "—";
  $("control-allowed").textContent = result.control_allowed ? "是（仍未连接执行器）" : "否（仅诊断）";
  const routeState = state.route || {};
  route = [...(routeState.pending || [])];
  const routeText = [...(routeState.active ? [`执行中:${routeState.active}`] : []), ...route];
  $("route").textContent = routeText.join(" → ") || "空";
  loadSettings(state.settings || {});
  showError(state.last_error);
}

async function refresh() {
  try { render(await api("/api/status")); } catch (error) { showError(error.message); }
}

async function action(path, payload = {}) {
  try {
    const state = await api(path, {method: "POST", body: JSON.stringify(payload)});
    if (state.results) render(state);
    showError("");
  } catch (error) { showError(error.message); }
}

$("start").addEventListener("click", async () => {
  $("video").src = `${base}/video_feed?t=${Date.now()}`;
  await action("/api/start");
});
$("stop").addEventListener("click", () => action("/api/stop"));
$("reset").addEventListener("click", () => action("/api/reset"));
document.querySelectorAll("[data-route]").forEach((button) => button.addEventListener("click", async () => {
  route.push(button.dataset.route);
  await action("/api/route", {commands: route});
  await refresh();
}));
$("clear-route").addEventListener("click", async () => {
  route = [];
  await action("/api/route", {commands: []});
  await refresh();
});
$("save-settings").addEventListener("click", async () => {
  const sourcePoints = $("source-points").value.split(";").map((item) => item.trim()).filter(Boolean).map((item) => item.split(",").map(Number));
  const payload = {
    polarity: $("polarity").value,
    roi_top_ratio: Number($("roi-top").value),
    confidence_threshold: Number($("confidence").value),
    lookahead_norm: Number($("lookahead").value),
    perspective_enabled: $("perspective").checked,
    source_points_norm: sourcePoints,
    ground_width_m: Number($("ground-width").value),
    ground_depth_m: Number($("ground-depth").value),
    require_calibration: $("require-calibration").checked,
    require_metric_perspective: $("require-perspective").checked,
    target_enabled: $("target-enabled").checked,
    marker_size_m: Number($("marker-size").value),
  };
  try {
    await api("/api/settings", {method: "POST", body: JSON.stringify(payload)});
    showError("");
    await refresh();
  } catch (error) { showError(error.message); }
});

refresh();
setInterval(refresh, 500);
