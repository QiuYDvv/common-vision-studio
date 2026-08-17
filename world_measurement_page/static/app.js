const base = document.body.dataset.baseUrl;
const el = id => document.getElementById(id);
const mountPoints = [];
const groundPoints = [];
let lastStatus = null;

async function api(path, options = {}) {
  const response = await fetch(`${base}${path}`, {
    headers: {"Content-Type": "application/json"},
    ...options,
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `${response.status}`);
  return data;
}

function fixed(value, digits = 3, suffix = "") {
  return value == null ? "—" : `${Number(value).toFixed(digits)}${suffix}`;
}

function showMeasurement(value) {
  const box = el("measurement");
  if (!value) {
    box.className = "measurement empty";
    box.textContent = "尚未测量";
    return;
  }
  const p = value.position_m;
  const fields = [
    ["状态", value.valid ? "有效" : `无效：${value.failure_reason || "未知"}`],
    ["方法", value.method],
    ["X 前方", p ? fixed(p.x, 3, " m") : "—"],
    ["Y 左侧", p ? fixed(p.y, 3, " m") : "—"],
    ["Z 高度", p ? fixed(p.z, 3, " m") : "—"],
    ["直线距离", fixed(value.distance_m, 3, " m")],
    ["水平距离", fixed(value.horizontal_distance_m, 3, " m")],
    ["方位角", fixed(value.bearing_deg, 2, "°")],
    ["俯仰角", fixed(value.elevation_deg, 2, "°")],
    ["坐标系", value.target_frame || "—"],
  ];
  box.className = "measurement";
  box.innerHTML = fields.map(([name, text]) => `<div><strong>${name}</strong><span>${text}</span></div>`).join("");
}

function renderStatus(data) {
  lastStatus = data;
  el("running").textContent = data.running ? "运行中" : "未运行";
  el("running").classList.toggle("on", data.running);
  el("undistort").checked = data.settings.undistort_preview;
  el("grid").checked = data.settings.grid_enabled;
  const profile = data.profile || {};
  const intrinsics = profile.intrinsics || {};
  el("intrinsics").textContent = profile.available
    ? `标定：${intrinsics.calibration_id}\n分辨率：${(intrinsics.image_size || []).join("×")}\n当前匹配：${profile.matches_frame == null ? "等待画面" : profile.matches_frame ? "是" : "否"}\n平均重投影：${fixed((intrinsics.quality || {}).mean_reprojection_error_px, 3, " px")}`
    : `不可用：${profile.error || "未找到标定"}`;
  const transform = profile.camera_to_target;
  const angles = profile.mount_angles;
  el("extrinsics").textContent = transform
    ? `高度：${fixed(profile.camera_height_m, 3, " m")}\n光轴偏航：${fixed(angles.yaw_deg, 2, "°")}\n向下俯角：${fixed(angles.downward_pitch_deg, 2, "°")}\n光轴横滚：${fixed(angles.roll_deg, 2, "°")}`
    : "未完成安装外参标定";
  el("capability").textContent = `角度：${profile.available ? "可输出" : "不可用"}\n车辆坐标：${profile.can_measure_ground ? "可输出" : "需地面标定"}\n绝对场地坐标：${profile.target_frame === "field" && profile.can_measure_ground ? "可输出" : "未锚定"}\n控制输出：关闭（output_only）`;
  showMeasurement(data.measurement);
  el("diagnostics").textContent = JSON.stringify({
    profile_error: profile.error,
    service_error: data.last_error,
    frame_size: data.frame_size,
    processing_fps: data.processing_fps,
    profile_path: profile.profile_path,
    profile_id: profile.profile_id,
    pose: data.pose,
  }, null, 2);
}

async function refresh() {
  try {
    const data = await api("/api/status");
    renderStatus(data);
    el("birdseye").src = `${base}/birdseye.jpg?t=${Date.now()}`;
  } catch (error) {
    el("diagnostics").textContent = error.message;
  }
}

function clickPixel(event) {
  const image = el("video");
  if (!image.naturalWidth || !lastStatus) return null;
  const bounds = image.getBoundingClientRect();
  return {
    x: (event.clientX - bounds.left) * image.naturalWidth / bounds.width,
    y: (event.clientY - bounds.top) * image.naturalHeight / bounds.height,
  };
}

el("video").addEventListener("click", async event => {
  const point = clickPixel(event);
  if (!point) return;
  const mode = el("click-mode").value;
  if (mode === "mount") {
    if (mountPoints.length < 4) mountPoints.push([point.x, point.y]);
    el("mount-points").textContent = JSON.stringify(mountPoints.map(p => p.map(v => Number(v.toFixed(2)))), null, 2);
    el("click-state").textContent = `安装标定点 ${mountPoints.length}/4`;
    return;
  }
  if (mode === "ground") {
    groundPoints.push([point.x, point.y]);
    el("ground-points").textContent = JSON.stringify(groundPoints.map(p => p.map(v => Number(v.toFixed(2)))), null, 2);
    el("click-state").textContent = `地面对应点 ${groundPoints.length} 个`;
    return;
  }
  try {
    const data = await api("/api/measure", {method: "POST", body: JSON.stringify({
      ...point,
      pixel_space: el("undistort").checked ? "pixel_rectified" : "pixel_raw",
    })});
    showMeasurement(data);
    await refresh();
  } catch (error) { el("diagnostics").textContent = error.message; }
});

el("start").onclick = async () => {
  try {
    await api("/api/start", {method: "POST", body: "{}"});
    el("video").src = `${base}/video_feed?t=${Date.now()}`;
    await refresh();
  } catch (error) { el("diagnostics").textContent = error.message; }
};
el("stop").onclick = async () => { try { await api("/api/stop", {method: "POST", body: "{}"}); await refresh(); } catch (error) { el("diagnostics").textContent = error.message; } };
el("reload").onclick = async () => { try { await api("/api/profile/reload", {method: "POST", body: "{}"}); await refresh(); } catch (error) { el("diagnostics").textContent = error.message; } };

async function applyToggles() {
  try {
    await api("/api/settings", {method: "POST", body: JSON.stringify({
      undistort_preview: el("undistort").checked,
      grid_enabled: el("grid").checked,
    })});
    await refresh();
  } catch (error) { el("diagnostics").textContent = error.message; }
}
el("undistort").onchange = applyToggles;
el("grid").onchange = applyToggles;

el("mount-clear").onclick = () => { mountPoints.length = 0; el("mount-points").textContent = "[]"; };
el("ground-clear").onclick = () => { groundPoints.length = 0; el("ground-points").textContent = "[]"; };
el("mount-calibrate").onclick = async () => {
  try {
    if (mountPoints.length !== 4) throw new Error("请按顺序采集四个安装标定点");
    await api("/api/calibrate/mount", {method: "POST", body: JSON.stringify({
      image_points: mountPoints,
      board_width_m: Number(el("board-width").value),
      board_height_m: Number(el("board-height").value),
      pixel_space: el("undistort").checked ? "pixel_rectified" : "pixel_raw",
    })});
    await refresh();
  } catch (error) { el("diagnostics").textContent = error.message; }
};
el("ground-calibrate").onclick = async () => {
  try {
    const coordinates = el("ground-coordinates").value.trim().split(/\n+/).filter(Boolean).map(line => line.split(",").map(Number));
    if (coordinates.length !== groundPoints.length || coordinates.some(p => p.length !== 2 || p.some(v => !Number.isFinite(v)))) {
      throw new Error("场地坐标数量必须与点击点一致，格式为每行 X,Y");
    }
    await api("/api/calibrate/ground", {method: "POST", body: JSON.stringify({
      image_points: groundPoints,
      plane_points_m: coordinates,
      pixel_space: el("undistort").checked ? "pixel_rectified" : "pixel_raw",
    })});
    await refresh();
  } catch (error) { el("diagnostics").textContent = error.message; }
};
el("range").onclick = async () => {
  try {
    const data = await api("/api/range", {method: "POST", body: JSON.stringify({
      bbox: ["bbox-x1", "bbox-y1", "bbox-x2", "bbox-y2"].map(id => Number(el(id).value)),
      physical_width_m: Number(el("physical-width").value) || null,
      physical_height_m: Number(el("physical-height").value) || null,
      pixel_space: "pixel_raw",
    })});
    showMeasurement(data);
    await refresh();
  } catch (error) { el("diagnostics").textContent = error.message; }
};

refresh();
setInterval(refresh, 1000);
