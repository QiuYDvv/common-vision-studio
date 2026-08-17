const base = document.body.dataset.base;
const $ = (id) => document.getElementById(id);
const form = $("source-form");
const video = $("video");
let streamKey = "";

async function api(path, options = {}) {
  const response = await fetch(`${base}${path}`, { headers: { "Content-Type": "application/json" }, ...options });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "请求失败");
  return data;
}

function message(value = "", error = false) {
  $("message").textContent = value;
  $("message").className = error ? "message error" : "message";
}

function setVisible(selector, visible) {
  document.querySelectorAll(selector).forEach((element) => { element.hidden = !visible; });
}

function sourceFields() {
  const kind = form.elements.kind.value;
  setVisible(".source-uri", kind !== "local");
  setVisible(".rtsp-field", kind === "rtsp");
  setVisible(".udp-field", kind === "udp");
  setVisible(".file-field", kind === "file");
  const hints = { file: "sample.mp4", rtsp: "rtsp://user:password@host/stream", mjpeg: "http://host/video", udp: "udp://0.0.0.0:5600" };
  $("uri").placeholder = hints[kind] || "本地摄像头不需要地址";
}

function payload() {
  const data = Object.fromEntries(new FormData(form));
  data.file_loop = form.elements.file_loop.checked;
  data.file_realtime = form.elements.file_realtime.checked;
  ["open_timeout_seconds", "stall_timeout_seconds", "reconnect_initial_seconds", "reconnect_max_seconds", "expected_fps", "output_fps", "preview_fps", "max_frame_age_ms"].forEach((name) => { data[name] = Number(data[name]); });
  ["output_width", "output_height"].forEach((name) => { data[name] = Number(data[name]); });
  return data;
}

function showStream(state) {
  const running = state.running || ["connecting", "backoff", "streaming"].includes(state.source?.state);
  const key = `${state.source?.kind}:${state.source?.generation}:${running}`;
  if (running && key !== streamKey) {
    video.src = `${base}/video_feed?${Date.now()}`;
    streamKey = key;
  }
  if (!running) { video.removeAttribute("src"); streamKey = key; }
  video.hidden = !running;
  $("video-empty").hidden = running;
}

function render(state) {
  const source = state.source || {};
  const freshness = state.freshness || {};
  const metrics = state.metrics || {};
  const info = source.info || {};
  $("connection").textContent = ({ streaming: "在线", connecting: "连接中", backoff: "重连等待", ended: "播放结束", stopped: "未启动" })[source.state] || source.state || "未知";
  $("connection").className = `badge ${source.state || "stopped"}`;
  $("source-id").textContent = source.source_id || "-";
  $("source-state").textContent = source.state || "stopped";
  $("source-error").textContent = state.camera_error || "";
  $("actual-fps").textContent = state.actual_fps ? `${state.actual_fps} Hz` : "-";
  $("frame-age").textContent = freshness.frame_age_ms === null || freshness.frame_age_ms === undefined ? "-" : `${freshness.frame_age_ms} ms`;
  $("frame-freshness").textContent = freshness.stale ? "画面已过期" : `新鲜 ${freshness.frame_age_ms} ms`;
  $("read-latency").textContent = state.frame_count ? `${state.read_latency_ms} ms` : "-";
  $("frame-interval").textContent = state.frame_interval_ms ? `${state.frame_interval_ms} ms` : "-";
  $("jitter").textContent = metrics.jitter_ms === undefined ? "-" : `${metrics.jitter_ms} ms`;
  $("drops").textContent = metrics.estimated_drops ?? state.dropped_frames ?? "-";
  $("queue-drops").textContent = metrics.queue_drops ?? "-";
  $("reconnects").textContent = state.reconnect_count ?? 0;
  $("generation").textContent = source.generation ?? 0;
  $("stream-info").textContent = info.width ? `${info.width}×${info.height} ${info.codec || ""}` : "-";
  $("leases").textContent = source.leases?.length ? source.leases.join(", ") : "-";
  $("stale").textContent = freshness.stale ? "STALE" : "FRESH";
  $("stale").style.color = freshness.stale ? "#a63d40" : "#087f5b";
  showStream(state);
}

async function refresh() {
  try { render(await api("/api/status")); }
  catch (error) { message(error.message, true); }
}

async function connect() {
  try {
    await api("/api/configure", { method: "POST", body: JSON.stringify(payload()) });
    await api("/api/start", { method: "POST" });
    message("已应用视频源，正在连接");
    streamKey = "";
    await refresh();
  } catch (error) { message(error.message, true); }
}

async function disconnect() {
  try { await api("/api/stop", { method: "POST" }); message("已释放页面连接"); await refresh(); }
  catch (error) { message(error.message, true); }
}

async function reloadFiles() {
  try {
    const data = await api("/api/files");
    $("media-files").innerHTML = '<option value="">选择 data/videos 中的文件</option>' + data.files.map((name) => `<option value="${name}">${name}</option>`).join("");
  } catch (error) { message(error.message, true); }
}

async function reloadProfiles() {
  try {
    const data = await api("/api/profiles");
    $("profiles").innerHTML = data.profiles.length ? data.profiles.map((item) => `<span class="profile"><strong>${item.name}</strong><span>${item.settings?.kind || "错误"}</span><button data-action="activate" data-name="${item.name}">启用</button><button data-action="delete" data-name="${item.name}">删除</button></span>`).join("") : '<span class="muted">暂无配置</span>';
    $("profiles").querySelectorAll("button").forEach((button) => button.addEventListener("click", async () => {
      try {
        await api(`/api/profiles/${encodeURIComponent(button.dataset.name)}${button.dataset.action === "activate" ? "/activate" : ""}`, { method: button.dataset.action === "activate" ? "POST" : "DELETE" });
        message(button.dataset.action === "activate" ? "配置已启用" : "配置已删除");
        streamKey = ""; await reloadProfiles(); await refresh();
      } catch (error) { message(error.message, true); }
    }));
  } catch (error) { message(error.message, true); }
}

$("kind").addEventListener("change", sourceFields);
$("connect").addEventListener("click", connect);
$("disconnect").addEventListener("click", disconnect);
$("reload-files").addEventListener("click", reloadFiles);
$("use-file").addEventListener("click", () => { if ($("media-files").value) { form.elements.kind.value = "file"; form.elements.uri.value = $("media-files").value; sourceFields(); } });
$("save-profile").addEventListener("click", async () => {
  const name = $("profile-name").value.trim();
  if (!name) { message("请输入配置名称", true); return; }
  try { await api(`/api/profiles/${encodeURIComponent(name)}`, { method: "POST", body: JSON.stringify(payload()) }); message("配置已保存"); await reloadProfiles(); }
  catch (error) { message(error.message, true); }
});

sourceFields(); reloadFiles(); reloadProfiles(); refresh(); setInterval(refresh, 1000);
