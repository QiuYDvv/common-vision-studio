(() => {
  const $ = (id) => document.getElementById(id);
  const video = $("video");
  const empty = $("video-empty");
  const form = $("settings-form");
  const baseUrl = document.body.dataset.base || "";
  let state = null;

  function pageUrl(path) {
    return `${baseUrl}${path}`;
  }

  async function api(path, options = {}) {
    const response = await fetch(pageUrl(path), {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || `请求失败 (${response.status})`);
    return data;
  }

  function message(id, text, error = false) {
    const node = $(id);
    node.textContent = text || "";
    node.style.color = error ? "#b54d4d" : "";
  }

  function updateSettings(settings) {
    Object.keys(settings).forEach((name) => {
      const field = form.elements[name];
      if (!field || document.activeElement === field) return;
      if (field.type === "checkbox") field.checked = Boolean(settings[name]);
      else field.value = settings[name];
    });
  }

  function renderCaptures(names) {
    const box = $("captures");
    box.replaceChildren();
    names.forEach((name) => {
      const item = document.createElement("div");
      item.className = "thumb";
      const image = document.createElement("img");
      image.src = pageUrl(`/captures/${encodeURIComponent(name)}`);
      image.alt = name;
      const text = document.createElement("span");
      text.textContent = name.replace("calibration_", "#").replace(".jpg", "");
      const remove = document.createElement("button");
      remove.type = "button";
      remove.textContent = "X";
      remove.title = `删除 ${name}`;
      remove.addEventListener("click", async () => {
        try {
          await api(`/api/captures/${encodeURIComponent(name)}`, { method: "DELETE" });
          message("capture-message", `已删除 ${name}`);
          refresh();
        } catch (error) {
          message("capture-message", error.message, true);
        }
      });
      item.append(image, text, remove);
      box.append(item);
    });
  }

  function renderResult(result) {
    const box = $("result");
    if (!result || !result.camera_matrix) {
      box.hidden = true;
      return;
    }
    box.hidden = false;
    $("rms").textContent = Number(result.rms_error).toFixed(4);
    $("mean").textContent = Number(result.mean_error).toFixed(4);
    $("max").textContent = Number(result.max_error).toFixed(4);
    const quality = result.quality || {};
    $("quality-grade").textContent = result.quality_grade || "unknown";
    $("quality-status").textContent = result.quality_pass ? "允许用于控制" : "未通过，禁止用于控制";
    $("quality-status").className = `tag ${result.quality_pass ? "good" : "bad"}`;
    const issues = Array.isArray(quality.issues) ? quality.issues : [];
    $("quality-issues").textContent = issues.length ? `需改进：${issues.join("；")}` : "采集覆盖和误差均通过质量门槛。";
    $("matrix").textContent = result.camera_matrix
      .map((row) => `[ ${row.map((value) => Number(value).toFixed(4)).join("  ")} ]`)
      .join("\n");
  }

  function renderComparison(result, names) {
    const box = $("comparison");
    const select = $("comparison-capture");
    if (!result || !result.camera_matrix || !names.length) {
      box.hidden = true;
      return;
    }

    const previous = select.value;
    select.replaceChildren();
    names.forEach((name) => {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name.replace("calibration_", "#").replace(".jpg", "");
      select.append(option);
    });
    select.value = names.includes(previous) ? previous : names[names.length - 1];
    box.hidden = false;

    const name = select.value;
    const cacheKey = encodeURIComponent(result.result_path || "calibration");
    $("comparison-original").src = `${pageUrl(`/captures/${encodeURIComponent(name)}`)}?v=${cacheKey}`;
    $("comparison-undistorted").src = `${pageUrl(`/undistorted/${encodeURIComponent(name)}`)}?v=${cacheKey}`;
    $("comparison-message").textContent = "校正图使用当前 calibration_result.npz 生成。";
  }

  function render(data) {
    state = data;
    $("connection").textContent = data.running
      ? (data.camera_available ? "相机在线" : "服务在线，未连接相机")
      : "相机已停止";
    $("camera-toggle").textContent = data.running ? "停止相机" : "启动相机";
    empty.hidden = data.frame_ready;
    $("camera-message").textContent = data.camera_error || "";
    $("count").textContent = data.capture_count;
    $("capture").disabled = !data.frame_ready || !data.corners_detected;
    $("undo").disabled = data.capture_count === 0;
    const enough = data.capture_count >= data.settings.min_images;
    $("calibrate").disabled = !enough || data.calibration.status === "running";
    const tag = $("detection");
    tag.textContent = data.frame_ready ? (data.corners_detected ? "棋盘格已识别" : "未识别棋盘格") : "等待画面";
    tag.className = `tag ${data.corners_detected ? "good" : "bad"}`;
    $("progress").textContent = `${data.capture_count} / ${data.settings.min_images}`;
    $("calibration-message").textContent = data.calibration.message || (enough ? "可以开始标定。" : "采集足够照片后开始。");
    updateSettings(data.settings);
    renderCaptures(data.captures || []);
    renderResult(data.result);
    renderComparison(data.result, data.captures || []);
  }

  async function refresh() {
    try {
      render(await api("/api/status"));
    } catch (error) {
      $("connection").textContent = "服务不可用";
      message("camera-message", error.message, true);
    }
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const data = Object.fromEntries(new FormData(form));
    ["pattern_cols", "pattern_rows", "min_images", "camera_index", "width", "height", "square_size",
      "max_rms_error_px", "max_mean_error_px", "max_view_error_px", "min_grid_coverage",
      "min_scale_span", "min_angle_span_deg"].forEach((name) => {
      data[name] = Number(data[name]);
    });
    data.reject_duplicate_views = form.elements.reject_duplicate_views.checked;
    try {
      await api("/api/settings", { method: "POST", body: JSON.stringify(data) });
      message("capture-message", "参数已应用");
      refresh();
    } catch (error) {
      message("capture-message", error.message, true);
    }
  });

  $("camera-toggle").addEventListener("click", async () => {
    try {
      await api(state && state.running ? "/api/camera/stop" : "/api/camera/start", { method: "POST", body: "{}" });
      refresh();
    } catch (error) {
      message("camera-message", error.message, true);
    }
  });

  $("capture").addEventListener("click", async () => {
    try {
      const result = await api("/api/capture", { method: "POST", body: JSON.stringify({ require_corners: true }) });
      message("capture-message", `已保存 ${result.name}`);
      refresh();
    } catch (error) {
      message("capture-message", error.message, true);
    }
  });

  $("undo").addEventListener("click", async () => {
    try {
      const result = await api("/api/captures/last", { method: "DELETE" });
      message("capture-message", `已撤销 ${result.deleted}`);
      refresh();
    } catch (error) {
      message("capture-message", error.message, true);
    }
  });

  $("clear").addEventListener("click", async () => {
    if (!window.confirm("确定清空所有标定照片吗？")) return;
    try {
      const result = await api("/api/captures/clear", { method: "POST" });
      message("capture-message", `已清空 ${result.deleted} 张照片`);
      refresh();
    } catch (error) {
      message("capture-message", error.message, true);
    }
  });

  $("calibrate").addEventListener("click", async () => {
    try {
      await api("/api/calibrate", { method: "POST", body: "{}" });
      refresh();
    } catch (error) {
      message("calibration-message", error.message, true);
    }
  });

  $("comparison-capture").addEventListener("change", () => {
    renderComparison(state && state.result, state ? state.captures || [] : []);
  });
  $("comparison-undistorted").addEventListener("error", () => {
    message("comparison-message", "无法生成校正图，请确认标定结果和照片尺寸一致。", true);
  });

  video.addEventListener("error", () => { empty.hidden = false; });
  refresh();
  window.setInterval(refresh, 1000);
})();
