const base = document.body.dataset.gimbalBaseUrl || "/gimbal-comm";
const $ = (id) => document.getElementById(id);
let sendTimer = null;

async function api(path, options = {}) {
  const response = await fetch(`${base}${path}`, { headers: { "Content-Type": "application/json" }, ...options });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `请求失败 (${response.status})`);
  return data;
}

function value(id) { return Number($(id).value); }

function updateInput(id, nextValue) {
  const input = $(id);
  if (document.activeElement !== input) input.value = nextValue;
}

function render(data) {
  const state = $("state");
  state.textContent = data.running ? (data.connected ? "已连接" : data.state) : "未启动";
  state.className = `status ${data.connected ? "good" : data.running ? "" : "bad"}`;
  $("port").textContent = data.port || "-";
  $("baudrate").textContent = data.baudrate || "-";
  $("link-state").textContent = data.state || "-";
  $("estop").textContent = data.estop_active ? "已激活" : "未激活";
  $("rx-age").textContent = data.link?.last_rx_age_seconds == null ? "-" : `${(data.link.last_rx_age_seconds * 1000).toFixed(0)} ms`;
  $("send-failures").textContent = `${data.failed_send_count || 0} / ${data.send_count || 0}`;
  $("command-age").textContent = data.latest_command ? `${data.latest_command.source} · ${data.latest_command.age_ms.toFixed(0)} ms` : "暂无控制量";
  const command = data.latest_command;
  updateInput("target-angle-deg", command ? command.target_angle_deg : 0);
  updateInput("target-gz-dps", command ? command.target_gz_dps : 0);
  updateInput("motor-r-target-velocity", command ? command.motorR_target_velocity : 0);
  updateInput("motor-l-target-velocity", command ? command.motorL_target_velocity : 0);
  const telemetry = data.telemetry;
  $("target-angle-telemetry").textContent = telemetry ? `${telemetry.target_angle_deg.toFixed(2)} deg` : "-";
  $("actual-angle-telemetry").textContent = telemetry ? `${telemetry.actual_angle_deg.toFixed(2)} deg` : "-";
  $("target-gz-telemetry").textContent = telemetry ? `${telemetry.target_gz_dps.toFixed(2)} dps` : "-";
  $("actual-gz-telemetry").textContent = telemetry ? `${telemetry.actual_gz_dps.toFixed(2)} dps` : "-";
  $("motor-r-target-telemetry").textContent = telemetry ? telemetry.motorR_target_velocity : "-";
  $("motor-r-actual-telemetry").textContent = telemetry ? telemetry.motorR_actual_velocity : "-";
  $("motor-l-target-telemetry").textContent = telemetry ? telemetry.motorL_target_velocity : "-";
  $("motor-l-actual-telemetry").textContent = telemetry ? telemetry.motorL_actual_velocity : "-";
  $("status-flags").textContent = telemetry ? `0x${telemetry.status_flags.toString(16).toUpperCase().padStart(4, "0")}` : "-";
  $("uptime-ms").textContent = telemetry ? `${telemetry.uptime_ms} ms` : "-";
  $("last-control-sequence").textContent = telemetry ? telemetry.last_control_sequence : "-";
  $("fault").textContent = data.fault ? `${data.fault.code} / ${data.fault.severity} / ${data.fault.detail}` : "-";
  $("error").textContent = data.last_send_error || data.link?.last_error || "-";
  $("laser-authorized").checked = Boolean(data.laser_authorized);
  $("laser-on").disabled = !data.laser_authorized;
}

async function refresh() {
  try { render(await api("/api/status")); } catch (error) { $("error").textContent = error.message; }
}

async function sendControl() {
  clearTimeout(sendTimer);
  sendTimer = setTimeout(async () => {
    try {
      await api("/api/control", { method: "POST", body: JSON.stringify({
        target_angle_deg: value("target-angle-deg"),
        target_gz_dps: value("target-gz-dps"),
        motorR_target_velocity: value("motor-r-target-velocity"),
        motorL_target_velocity: value("motor-l-target-velocity"),
        enable: $("enable").checked,
        laser_on: $("laser-on").checked, source: "manual",
      }) });
      await refresh();
    } catch (error) { $("error").textContent = error.message; }
  }, 50);
}

for (const id of ["target-angle-deg", "target-gz-dps", "motor-r-target-velocity", "motor-l-target-velocity"]) $(id).addEventListener("input", sendControl);
$("enable").addEventListener("change", sendControl);
$("laser-on").addEventListener("change", sendControl);
$("laser-authorized").addEventListener("change", async () => {
  try { await api("/api/laser", { method: "POST", body: JSON.stringify({ authorized: $("laser-authorized").checked }) }); await refresh(); }
  catch (error) { $("error").textContent = error.message; }
});
$("start").addEventListener("click", async () => { try { await api("/api/start", { method: "POST" }); await refresh(); } catch (error) { $("error").textContent = error.message; } });
$("stop").addEventListener("click", async () => { try { await api("/api/stop", { method: "POST" }); await refresh(); } catch (error) { $("error").textContent = error.message; } });
$("estop-button").addEventListener("click", async () => { if (!window.confirm("确认立即急停？")) return; try { await api("/api/estop", { method: "POST" }); await refresh(); } catch (error) { $("error").textContent = error.message; } });
$("clear-estop").addEventListener("click", async () => { if (!window.confirm("确认清除急停？请先确认机械和硬件安全。")) return; try { await api("/api/clear-estop", { method: "POST" }); await refresh(); } catch (error) { $("error").textContent = error.message; } });

$("exit-control").addEventListener("click", async () => {
  if (!window.confirm("\u9000\u51fa\u5e76\u505c\u6b62\u4e91\u53f0\u63a7\u5236\uff1f\u8bbe\u5907\u5c06\u4fdd\u6301\u6025\u505c\u72b6\u6001\u3002")) return;
  try {
    await api("/api/stop", { method: "POST" });
    window.location.assign("/");
  } catch (error) { $("error").textContent = error.message; }
});

setInterval(refresh, 500);
refresh();
