const base = document.body.dataset.baseUrl;
const byId = id => document.getElementById(id);
let sessions = [];
let presets = [];
let replayModules = [];
let playbackInfo = null;
let recordingSessionId = null;
let playbackTimer = null;
let playbackRequest = 0;
let playbackObjectUrl = null;
const playbackState = { positionMs: 0, playing: false, loading: false };

function toast(message) {
  const target = byId('toast');
  target.textContent = message;
  target.classList.add('show');
  setTimeout(() => target.classList.remove('show'), 3500);
}

async function api(path, options = {}) {
  const response = await fetch(`${base}${path}`, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

const jsonPost = value => ({
  method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(value)
});

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>'"]/g, character => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;'
  })[character]);
}

function formatBytes(value) {
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let current = Number(value || 0), index = 0;
  while (current >= 1024 && index < units.length - 1) { current /= 1024; index += 1; }
  return `${current.toFixed(index < 2 ? 0 : 1)} ${units[index]}`;
}

function formatPlaybackTime(milliseconds) {
  const total = Math.max(0, Number(milliseconds || 0));
  const seconds = Math.floor(total / 1000);
  const minutes = Math.floor(seconds / 60);
  return `${minutes}:${String(seconds % 60).padStart(2, '0')}.${String(Math.floor(total % 1000)).padStart(3, '0')}`;
}

function selectedTrack() {
  return playbackInfo?.tracks?.find(track => track.id === byId('playback-track').value) || playbackInfo?.tracks?.[0] || null;
}

function renderPlaybackControls() {
  const select = byId('playback-track');
  const tracks = playbackInfo?.tracks || [];
  const current = select.value;
  select.innerHTML = tracks.map(track => `<option value="${escapeHtml(track.id)}">${escapeHtml(track.label)} · ${track.count} 帧</option>`).join('');
  if (tracks.some(track => track.id === current)) select.value = current;
  const duration = Number(playbackInfo?.duration_seconds || 0) * 1000;
  const seek = byId('playback-seek');
  seek.max = String(Math.max(0, Math.round(duration)));
  playbackState.positionMs = Math.min(playbackState.positionMs, duration);
  seek.value = String(Math.round(playbackState.positionMs));
  byId('playback-time').textContent = `${formatPlaybackTime(playbackState.positionMs)} / ${formatPlaybackTime(duration)}`;
  const disabled = !tracks.length;
  ['playback-first', 'playback-toggle', 'playback-last', 'playback-seek', 'playback-track', 'playback-speed'].forEach(id => { byId(id).disabled = disabled; });
  if (disabled) byId('playback-toggle').textContent = '开始';
}

function stopPlayback() {
  if (playbackTimer !== null) { clearInterval(playbackTimer); playbackTimer = null; }
  playbackState.playing = false;
  byId('playback-toggle').textContent = '开始';
}

function updatePlaybackPosition(value) {
  const duration = Number(playbackInfo?.duration_seconds || 0) * 1000;
  playbackState.positionMs = Math.max(0, Math.min(duration, Number(value || 0)));
  byId('playback-seek').value = String(Math.round(playbackState.positionMs));
  byId('playback-time').textContent = `${formatPlaybackTime(playbackState.positionMs)} / ${formatPlaybackTime(duration)}`;
}

async function loadPlaybackFrame({atNs = null, frameId = null, positionMs = null} = {}) {
  const track = selectedTrack();
  if (!track || !playbackInfo?.start_ns) return;
  const query = new URLSearchParams({track: track.id});
  if (frameId !== null && frameId !== undefined) query.set('frame_id', String(frameId));
  else query.set('at_ns', String(atNs ?? (playbackInfo.start_ns + Math.round((positionMs ?? playbackState.positionMs) * 1e6))));
  const requestId = ++playbackRequest;
  playbackState.loading = true;
  try {
    const response = await fetch(`${base}/api/sessions/${encodeURIComponent(byId('sessionSelect').value)}/frame?${query}`);
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new Error(data.error || `HTTP ${response.status}`);
    }
    const blob = await response.blob();
    if (requestId !== playbackRequest) return;
    const captureNs = Number(response.headers.get('X-Playback-Capture-Ns'));
    const position = Number.isFinite(captureNs) && playbackInfo.start_ns ? (captureNs - playbackInfo.start_ns) / 1e6 : positionMs;
    if (position !== null && position !== undefined) updatePlaybackPosition(position);
    if (playbackObjectUrl) URL.revokeObjectURL(playbackObjectUrl);
    playbackObjectUrl = URL.createObjectURL(blob);
    byId('playback').src = playbackObjectUrl;
    byId('playback').hidden = false;
  } catch (error) {
    if (requestId === playbackRequest) toast(error.message);
  } finally {
    if (requestId === playbackRequest) playbackState.loading = false;
  }
}

function playbackTick() {
  if (!playbackState.playing || playbackState.loading || !playbackInfo) return;
  const duration = Number(playbackInfo.duration_seconds || 0) * 1000;
  const speed = Number(byId('playback-speed').value || 1);
  const next = playbackState.positionMs + 100 * speed;
  if (next >= duration) {
    stopPlayback();
    loadPlaybackFrame({positionMs: duration});
    return;
  }
  loadPlaybackFrame({positionMs: next});
}

function startPlayback() {
  if (!playbackInfo?.tracks?.length) return;
  if (playbackState.positionMs >= Number(playbackInfo.duration_seconds || 0) * 1000) updatePlaybackPosition(0);
  stopPlayback();
  playbackState.playing = true;
  byId('playback-toggle').textContent = '暂停';
  playbackTimer = setInterval(playbackTick, 100);
}

function renderRecorder(recorder) {
  recordingSessionId = recorder.session_id || null;
  byId('recordState').textContent = recorder.running ? `录制中 ${recorder.session_id}` : '未录制';
  byId('diskState').textContent = `磁盘可用 ${formatBytes(recorder.disk?.free_bytes)}`;
  byId('recordMetrics').innerHTML = [
    ['源视频帧', recorder.frames_written], ['算法结果', recorder.results_written],
    ['串口事件', recorder.serial_events_written], ['录像丢帧', recorder.dropped_frames]
  ].map(([name, value]) => `<div class="metric">${name}<strong>${value || 0}</strong></div>`).join('');
  updateSessionActions(recorder.running);
}

function updateSessionActions(recording = false) {
  const id = byId('sessionSelect').value;
  byId('deleteSession').disabled = !id || (recording && id === recordingSessionId);
}

function renderReplay(job) {
  byId('replayState').textContent = job.state === 'running' ? `回放中 ${job.processed_frames || 0} 帧` : `回放 ${job.state || 'idle'}`;
}

async function refreshStatus() {
  try {
    const data = await api('/api/status');
    renderRecorder(data.recorder);
    renderReplay(data.replay);
    replayModules = data.replay_modules || [];
    if (!byId('moduleChecks').children.length) {
      byId('moduleChecks').innerHTML = replayModules.map(value => `<label><input type="checkbox" value="${value}" checked>${value}</label>`).join('');
      byId('replayModule').innerHTML = replayModules.map(value => `<option value="${value}">${value}</option>`).join('');
    }
    if (data.replay.state === 'complete' || data.replay.state === 'failed') refreshRuns();
  } catch (error) { toast(error.message); }
}

async function refreshSessions() {
  const data = await api('/api/sessions');
  sessions = data.sessions || [];
  const selectedSession = byId('sessionSelect').value;
  const selectedReplay = byId('replaySession').value;
  const options = sessions.map(item => `<option value="${item.session_id}">${escapeHtml(item.name || item.session_id)} · ${escapeHtml(item.state)}</option>`).join('');
  byId('sessionSelect').innerHTML = options;
  byId('replaySession').innerHTML = options;
  if (sessions.some(item => item.session_id === selectedSession)) byId('sessionSelect').value = selectedSession;
  else if (sessions.length) byId('sessionSelect').selectedIndex = 0;
  if (sessions.some(item => item.session_id === selectedReplay)) byId('replaySession').value = selectedReplay;
  else if (sessions.length) byId('replaySession').selectedIndex = 0;
  updateSessionActions();
  if (sessions.length) await selectSession();
  else {
    stopPlayback();
    playbackInfo = null;
    byId('sessionInfo').textContent = '暂无录制会话';
    byId('timeline').innerHTML = '<div class="event">暂无事件</div>';
    byId('playback').removeAttribute('src');
    byId('playback').hidden = true;
  }
}

async function refreshPlaybackInfo(id) {
  stopPlayback();
  byId('playback').hidden = true;
  playbackInfo = await api(`/api/sessions/${encodeURIComponent(id)}/playback`);
  playbackState.positionMs = 0;
  renderPlaybackControls();
  if (playbackInfo.tracks?.length) {
    await loadPlaybackFrame({positionMs: 0});
  } else {
    byId('playback').removeAttribute('src');
    byId('playback').hidden = true;
  }
}

async function selectSession() {
  const id = byId('sessionSelect').value;
  if (!id) return;
  updateSessionActions();
  const data = await api(`/api/sessions/${encodeURIComponent(id)}`);
  const manifest = data.manifest;
  await refreshPlaybackInfo(id);
  const trackText = (playbackInfo.tracks || []).map(track => `${track.label} ${track.count}帧`).join(' · ') || '没有可播放轨道';
  byId('sessionInfo').textContent = `${manifest.name} · ${manifest.counters?.frames_written || 0} 源帧 · ${formatBytes(sessions.find(row => row.session_id === id)?.size_bytes)} · ${trackText}`;
  const timeline = await api(`/api/sessions/${encodeURIComponent(id)}/timeline?limit=250`);
  byId('timeline').innerHTML = (timeline.events || []).map(item => {
    const label = item.type === 'result' ? `${item.module} frame=${item.frame_id} ${Number(item.processing_ms || 0).toFixed(1)}ms` : item.type === 'serial' ? `${item.direction} ${item.data_hex?.slice(0, 36) || ''}` : `${item.category}: ${item.message}`;
    const frame = item.frame_id === undefined ? '' : ` data-frame-id="${Number(item.frame_id)}"`;
    const module = item.module ? ` data-module="${escapeHtml(item.module)}"` : '';
    return `<div class="event" data-time-ns="${Number(item.monotonic_ns)}"${frame}${module}><b>${escapeHtml(item.type)}</b> ${escapeHtml(label)}</div>`;
  }).join('') || '<div class="event">没有事件</div>';
  byId('timeline').querySelectorAll('.event[data-time-ns]').forEach(event => event.onclick = async () => {
    byId('timeline').querySelectorAll('.event.selected').forEach(item => item.classList.remove('selected'));
    event.classList.add('selected');
    const module = event.dataset.module;
    const trackId = module ? `processed_${module}` : 'source';
    if (playbackInfo.tracks.some(track => track.id === trackId)) byId('playback-track').value = trackId;
    await loadPlaybackFrame({
      atNs: Number(event.dataset.timeNs),
      frameId: event.dataset.frameId ? Number(event.dataset.frameId) : null,
    });
  });
  byId('replaySession').value = id;
  refreshRuns();
}

async function refreshPresets() {
  const data = await api('/api/presets');
  presets = data.presets || [];
  byId('presetList').innerHTML = presets.map(item => `<div class="list-item"><div><b>${escapeHtml(item.name)}</b>${item.last_valid ? ' · 最近有效' : ''}${item.last_confirmed ? ' · 现场确认' : ''}<small>${item.preset_id} · ${escapeHtml(item.config_revision || '')} · ${Number(item.asset_count || 0)} 个资源</small></div><div class="item-actions"><button data-apply="${item.preset_id}">应用</button><button data-confirm="${item.preset_id}">确认成功</button><a href="${base}/api/presets/${item.preset_id}/export"><button>导出</button></a><button class="danger" data-delete-preset="${item.preset_id}">删除</button></div></div>`).join('') || '<div class="list-item">暂无预设</div>';
  byId('replayPreset').innerHTML = '<option value="">当前参数快照</option>' + presets.map(item => `<option value="${item.preset_id}">${escapeHtml(item.name)} · ${escapeHtml(item.revision)}</option>`).join('');
  document.querySelectorAll('[data-apply]').forEach(button => button.onclick = async () => { try { await api(`/api/presets/${button.dataset.apply}/apply`, {method:'POST'}); toast('预设已原子应用'); refreshPresets(); } catch (e) { toast(e.message); } });
  document.querySelectorAll('[data-confirm]').forEach(button => button.onclick = async () => { try { await api(`/api/presets/${button.dataset.confirm}/confirm`, {method:'POST'}); toast('已标记为现场确认参数'); refreshPresets(); } catch (e) { toast(e.message); } });
  document.querySelectorAll('[data-delete-preset]').forEach(button => button.onclick = async () => {
    const preset = presets.find(item => item.preset_id === button.dataset.deletePreset);
    if (!window.confirm(`确定删除参数预设“${preset?.name || button.dataset.deletePreset}”吗？`)) return;
    try {
      await api(`/api/presets/${button.dataset.deletePreset}`, {method: 'DELETE'});
      toast('参数预设已删除');
      await refreshPresets();
    } catch (e) { toast(e.message); }
  });
}

function numberValue(value, fallback = 0) {
  const number = Number(value);
  return Number.isFinite(number) ? number : fallback;
}

function formatNumber(value, digits = 3) {
  return numberValue(value).toFixed(digits);
}

function formatRatio(value) {
  return `${(numberValue(value) * 100).toFixed(1)}%`;
}

function summaryQuality(summary) {
  const details = summary?.details || {};
  const module = summary?.module;
  const candidates = {
    ball_tracking: ['检测率', details.detection_ratio],
    target_recognition: ['检测率', details.detection_ratio],
    vehicle_navigation: ['线路检测率', details.line_detection_ratio],
    aiming_target: ['目标检测率', details.target_detection_ratio],
  };
  const item = candidates[module];
  return item && Number.isFinite(Number(item[1])) ? {label: item[0], value: Number(item[1])} : null;
}

function reportMetricRow(spec) {
  const a = numberValue(spec.a);
  const b = numberValue(spec.b);
  const max = Math.max(Math.abs(a), Math.abs(b), 1e-9);
  const widthA = Math.min(100, Math.abs(a) / max * 100);
  const widthB = Math.min(100, Math.abs(b) / max * 100);
  const difference = b - a;
  const same = Math.abs(difference) < 0.000001;
  const better = same ? '' : ((spec.higherBetter ? difference > 0 : difference < 0) ? 'good' : 'bad');
  const sign = difference > 0 ? '+' : '';
  return `<tr><td class="metric-label">${escapeHtml(spec.label)}</td><td class="metric-value">${spec.format(a)}</td><td><div class="metric-bars"><div class="metric-bar"><span style="width:${widthA.toFixed(1)}%"></span></div><div class="metric-bar b"><span style="width:${widthB.toFixed(1)}%"></span></div></div></td><td class="metric-value">${spec.format(b)}</td><td class="metric-delta ${better}">${same ? '无变化' : `${sign}${spec.delta(difference)}`}</td></tr>`;
}

function timingRows(a, b) {
  const aTiming = a?.timing_ms || {};
  const bTiming = b?.timing_ms || {};
  const rows = [['平均', 'mean'], ['P50', 'p50'], ['P95', 'p95'], ['P99', 'p99']];
  const maximum = Math.max(...rows.flatMap(([, key]) => [numberValue(aTiming[key]), numberValue(bTiming[key])]), 0.001);
  return rows.map(([label, key]) => {
    const valueA = numberValue(aTiming[key]);
    const valueB = numberValue(bTiming[key]);
    return `<div class="timing-row"><span>${label}</span><div class="timing-track"><span style="width:${(valueA / maximum * 100).toFixed(1)}%"></span><span class="b" style="width:${(valueB / maximum * 100).toFixed(1)}%"></span></div><span class="timing-values">${valueA.toFixed(2)} / ${valueB.toFixed(2)} ms</span></div>`;
  }).join('');
}

function renderCompareReport(value) {
  const a = value?.a || {};
  const b = value?.b || {};
  const module = value?.module || a.module || b.module || '算法';
  const scoreA = numberValue(a.diagnostic_score);
  const scoreB = numberValue(b.diagnostic_score);
  const scoreDifference = scoreB - scoreA;
  const verdict = Math.abs(scoreDifference) < 0.001 ? '两次运行基本一致' : scoreDifference > 0 ? 'B 的诊断分更高' : 'A 的诊断分更高';
  const verdictClass = Math.abs(scoreDifference) < 0.001 ? 'compare-verdict neutral' : 'compare-verdict';
  const qualityA = summaryQuality(a);
  const qualityB = summaryQuality(b);
  const quality = qualityA || qualityB;
  const runName = (run, runId) => run?.run_id || runId || '未命名运行';
  const ratioDelta = difference => `${(difference * 100).toFixed(1)} 个百分点`;
  const millisecondDelta = difference => `${difference > 0 ? '+' : ''}${difference.toFixed(3)} ms`;
  const scoreDelta = difference => `${difference > 0 ? '+' : ''}${difference.toFixed(3)}`;
  const countDelta = difference => `${difference > 0 ? '+' : ''}${difference.toFixed(0)} 帧`;
  const rows = [
    {label: '诊断得分', a: scoreA, b: scoreB, format: value => value.toFixed(3), delta: scoreDelta, higherBetter: true},
    {label: '成功率', a: numberValue(a.success_ratio), b: numberValue(b.success_ratio), format: formatRatio, delta: ratioDelta, higherBetter: true},
  ];
  if (quality) rows.push({label: quality.label, a: numberValue(qualityA?.value), b: numberValue(qualityB?.value), format: formatRatio, delta: ratioDelta, higherBetter: true});
  rows.push(
    {label: '平均耗时', a: numberValue(a.timing_ms?.mean), b: numberValue(b.timing_ms?.mean), format: value => `${value.toFixed(3)} ms`, delta: millisecondDelta, higherBetter: false},
    {label: 'P95 耗时', a: numberValue(a.timing_ms?.p95), b: numberValue(b.timing_ms?.p95), format: value => `${value.toFixed(3)} ms`, delta: millisecondDelta, higherBetter: false},
    {label: '错误帧', a: numberValue(a.error_frames), b: numberValue(b.error_frames), format: value => `${value.toFixed(0)} 帧`, delta: countDelta, higherBetter: false},
  );
  byId('compareReport').innerHTML = `<div class="compare-heading"><h3>${escapeHtml(module)} · 对比结论</h3><span class="${verdictClass}">${verdict}</span></div><div class="compare-score-grid"><div class="score-card"><small>A · ${escapeHtml(runName(a, value.a_run_id))}</small><strong>${scoreA.toFixed(2)}</strong><div class="score-meta"><span>成功率 ${formatRatio(a.success_ratio)}</span><span>P95 ${formatNumber(a.timing_ms?.p95)} ms</span></div></div><div class="score-card b"><small>B · ${escapeHtml(runName(b, value.b_run_id))}</small><strong>${scoreB.toFixed(2)}</strong><div class="score-meta"><span>成功率 ${formatRatio(b.success_ratio)}</span><span>P95 ${formatNumber(b.timing_ms?.p95)} ms</span></div></div></div><div class="comparison-table-wrap"><table class="comparison-table"><thead><tr><th>指标</th><th>A</th><th>相对量</th><th>B</th><th>B - A</th></tr></thead><tbody>${rows.map(reportMetricRow).join('')}</tbody></table></div><div class="timing-chart"><h4>耗时分布（单位：ms）</h4>${timingRows(a, b)}<div class="report-legend"><span> A 运行</span><span class="legend-b"> B 运行</span><span>柱长按两次运行中的最大值归一化</span></div></div><details class="raw-report"><summary>查看原始 JSON</summary><pre id="compareRaw">${escapeHtml(JSON.stringify(value, null, 2))}</pre></details>`;
}

async function refreshRuns() {
  const id = byId('replaySession').value || byId('sessionSelect').value;
  if (!id) return;
  const data = await api(`/api/sessions/${encodeURIComponent(id)}/runs`);
  const runs = data.runs || [];
  byId('runList').innerHTML = runs.map(run => `<div class="list-item"><div><b>${escapeHtml(run.module)}</b><small>${run.run_id} · ${run.summary?.total_frames || 0} 帧 · 得分 ${run.summary?.diagnostic_score ?? '--'} · P95 ${run.summary?.timing_ms?.p95 ?? '--'} ms</small></div></div>`).join('') || '<div class="list-item">暂无离线运行</div>';
  const options = runs.map(run => `<option value="${run.run_id}">${run.module} · ${run.run_id}</option>`).join('');
  byId('runA').innerHTML = options; byId('runB').innerHTML = options;
  if (runs.length > 1) byId('runB').selectedIndex = 1;
}

byId('startRecord').onclick = async () => {
  try {
    const modules = [...byId('moduleChecks').querySelectorAll('input:checked')].map(item => item.value);
    await api('/api/recordings/start', jsonPost({
      name: byId('sessionName').value, notes: byId('sessionNotes').value, modules,
      record_source: byId('recordSource').checked, record_processed: byId('recordProcessed').checked,
      record_serial: byId('recordSerial').checked, source_fps: Number(byId('sourceFps').value),
      processed_fps: Number(byId('processedFps').value)
    }));
    toast('录制已开始；可以继续使用现有功能页面'); refreshStatus();
  } catch (error) { toast(error.message); }
};

byId('stopRecord').onclick = async () => { try { await api('/api/recordings/stop', {method:'POST'}); toast('会话已完成并生成校验文件'); await Promise.all([refreshStatus(), refreshSessions(), refreshPresets()]); } catch (e) { toast(e.message); } };
byId('refreshSessions').onclick = () => refreshSessions().catch(e => toast(e.message));
byId('sessionSelect').onchange = () => selectSession().catch(e => toast(e.message));
byId('replaySession').onchange = () => refreshRuns().catch(e => toast(e.message));
byId('deleteSession').onclick = async () => {
  const id = byId('sessionSelect').value;
  const session = sessions.find(item => item.session_id === id);
  if (!id || !session) return;
  const name = session.name || id;
  if (!window.confirm(`确定删除录制会话“${name}”吗？其中的视频、时间线和离线运行结果都会被删除。`)) return;
  try {
    stopPlayback();
    await api(`/api/sessions/${encodeURIComponent(id)}`, {method: 'DELETE'});
    toast('录制会话已删除');
    await refreshSessions();
  } catch (error) { toast(error.message); }
};

byId('savePreset').onclick = async () => { try { await api('/api/presets', jsonPost({name:byId('presetName').value, notes:byId('presetNotes').value, full:byId('fullBundle').checked})); toast('任务预设已保存'); refreshPresets(); } catch(e) { toast(e.message); } };
byId('importPreset').onchange = async event => { try { const form = new FormData(); form.append('file', event.target.files[0]); await api('/api/presets/import', {method:'POST', body:form}); toast('配置包导入成功，尚未自动应用'); refreshPresets(); } catch(e) { toast(e.message); } event.target.value=''; };

byId('startReplay').onclick = async () => { try { const max = byId('maxFrames').value; await api('/api/replays', jsonPost({session_id:byId('replaySession').value, module:byId('replayModule').value, preset_id:byId('replayPreset').value || null, max_frames:max ? Number(max) : null})); toast('离线任务已启动，硬件输出保持禁用'); refreshStatus(); } catch(e) { toast(e.message); } };
byId('compareRuns').onclick = async () => { try { const value = await api('/api/compare', jsonPost({session_id:byId('replaySession').value, run_a:byId('runA').value, run_b:byId('runB').value})); renderCompareReport(value); } catch(e) { toast(e.message); } };
byId('playback-first').onclick = () => { stopPlayback(); loadPlaybackFrame({positionMs: 0}); };
byId('playback-last').onclick = () => { stopPlayback(); loadPlaybackFrame({positionMs: Number(playbackInfo?.duration_seconds || 0) * 1000}); };
byId('playback-toggle').onclick = () => playbackState.playing ? stopPlayback() : startPlayback();
byId('playback-track').onchange = () => loadPlaybackFrame({positionMs: playbackState.positionMs});
byId('playback-seek').oninput = event => updatePlaybackPosition(event.target.value);
byId('playback-seek').onchange = event => loadPlaybackFrame({positionMs: Number(event.target.value)});

Promise.all([refreshStatus(), refreshSessions(), refreshPresets()]).catch(error => toast(error.message));
setInterval(refreshStatus, 1500);
