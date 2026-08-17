const dashboard = document.querySelector("[data-status-url]");

function compactNumber(value) {
  return new Intl.NumberFormat("zh-CN", { notation: value >= 10000 ? "compact" : "standard", maximumFractionDigits: 1 }).format(value || 0);
}

function durationLabel(seconds) {
  const value = Math.max(0, Number(seconds) || 0);
  if (value < 60) return `${Math.floor(value)} 秒`;
  if (value < 3600) return `${Math.floor(value / 60)} 分`;
  if (value < 86400) return `${Math.floor(value / 3600)} 小时`;
  return `${Math.floor(value / 86400)} 天`;
}

function setPlatformState(ok, label) {
  const element = document.getElementById("platform-state");
  element.classList.toggle("good", ok);
  element.classList.toggle("bad", !ok);
  element.querySelector("span").textContent = label;
}

function render(data) {
  const modules = Array.isArray(data.modules) ? data.modules : [];
  const healthy = modules.filter((item) => item.ok).length;
  const running = modules.filter((item) => item.running).length;
  document.getElementById("modules-online").textContent = `${healthy}/${modules.length}`;
  document.getElementById("modules-running").textContent = String(running);
  document.getElementById("request-total").textContent = compactNumber(data.metrics?.requests_total);
  document.getElementById("uptime").textContent = durationLabel(data.metrics?.uptime_seconds);
  document.getElementById("server-time").textContent = new Date(data.server_time).toLocaleTimeString("zh-CN", { hour12: false });
  const blocked = modules.filter((item) => item.state === "blocked").length;
  document.getElementById("summary-message").textContent = data.ok
    ? "所有软件模块状态正常，硬件任务可按需启动。"
    : blocked > 0
      ? `有 ${blocked} 个模块等待配置任务资源，请查看对应模块提示。`
      : "部分模块报告异常，请进入对应页面查看诊断信息。";
  setPlatformState(Boolean(data.ok), data.ok ? "平台在线" : "需要检查");

  for (const module of modules) {
    const card = document.querySelector(`[data-module-key="${CSS.escape(module.key)}"]`);
    if (!card) continue;
    const status = card.querySelector("[data-module-status]");
    const label = status.querySelector("span");
    status.classList.toggle("good", module.ok);
    status.classList.toggle("bad", !module.ok);
    label.textContent = module.ok ? (module.running ? "运行中" : "待机") : module.state === "blocked" ? "待配置" : "异常";
    if (module.detail) card.title = module.detail;
  }
}

async function refresh() {
  if (!dashboard) return;
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 4500);
  try {
    const response = await fetch(dashboard.dataset.statusUrl, { cache: "no-store", signal: controller.signal });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    render(await response.json());
  } catch (error) {
    setPlatformState(false, "连接中断");
    document.getElementById("summary-message").textContent = `无法读取平台状态：${error.name === "AbortError" ? "请求超时" : error.message}`;
  } finally {
    window.clearTimeout(timeout);
  }
}

refresh();
window.setInterval(() => { if (!document.hidden) refresh(); }, 3000);
