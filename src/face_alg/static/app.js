const logBox = document.getElementById("log-box");
const eventBox = document.getElementById("event-box");
const streamsBox = document.getElementById("streams");
const facesBox = document.getElementById("faces");
const metricsBox = document.getElementById("metrics");
const modelsBox = document.getElementById("models-box");
const readyBox = document.getElementById("ready-box");
const usbSelect = document.getElementById("usb-device");
const sourceInput = document.getElementById("stream-source");
const liveVideo = document.getElementById("live-video");
const latestKv = document.getElementById("latest-kv");

let ws = null;
let wsPingTimer = null;
let metricTimer = null;

function log(message) {
  const line = `[${new Date().toLocaleTimeString()}] ${message}`;
  logBox.textContent = `${line}\n${logBox.textContent}`;
}

async function api(path, options = {}) {
  const resp = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(`${resp.status} ${text}`);
  }
  const ct = resp.headers.get("content-type") || "";
  return ct.includes("application/json") ? resp.json() : resp.text();
}

function renderMetrics(metrics) {
  metricsBox.innerHTML = "";
  const items = [
    ["实时帧率 FPS", Number(metrics.fps || 0).toFixed(2)],
    ["丢帧数 dropped", metrics.dropped_frames ?? 0],
    ["重连次数 reconnect", metrics.reconnect_count ?? 0],
    ["人脸耗时 face(ms)", metrics.model_time_ms?.face ?? "-"],
    ["情绪耗时 emotion(ms)", metrics.model_time_ms?.emotion ?? "-"],
    ["生理耗时 vitals(ms)", metrics.model_time_ms?.vitals ?? "-"],
    ["动作耗时 actions(ms)", metrics.model_time_ms?.actions ?? "-"],
  ];
  for (const [k, v] of items) {
    const div = document.createElement("div");
    div.className = "metric";
    div.innerHTML = `<span>${k}</span><b>${v}</b>`;
    metricsBox.appendChild(div);
  }
}

function renderLatestEvent(ev) {
  const topk = (ev.emotion?.distribution || [])
    .slice(0, 3)
    .map((x) => `${x.label_cn || x.label}:${x.score}`)
    .join(", ");
  const items = [
    ["流ID / stream_id", ev.stream_id],
    ["轨迹ID / track_id", ev.track_id],
    ["身份ID / face_id", ev.face_id || "未识别"],
    ["情绪 / emotion", `${ev.emotion?.label_cn || ev.emotion?.label || "未知"} (${ev.emotion?.confidence ?? 0})`],
    ["风险 / risk", `${ev.risk_level?.level_cn || ev.risk_level?.level || "未知"} (${ev.risk_level?.confidence_text || ev.risk_level?.confidence || 0})`],
    ["心率 / heart rate", `${ev.vitals?.heart_rate_text || "无效"} (${ev.vitals?.heart_rate_bpm ?? "-"})`],
    ["呼吸 / resp rate", `${ev.vitals?.resp_rate_text || "无效"} (${ev.vitals?.resp_rate_bpm ?? "-"})`],
    ["视线 / gaze", `${ev.head_eye_actions?.gaze_off_text || (ev.head_eye_actions?.gaze_off ? "偏离" : "正常")} (${ev.head_eye_actions?.gaze_offset_ratio ?? "-"})`],
    ["眨眼 / blink", `${ev.head_eye_actions?.blink_rate_text || "-"} (${ev.head_eye_actions?.blink_rate ?? "-"})`],
    ["离岗 / away", ev.body_actions?.away_from_desk_text || (ev.body_actions?.away_from_desk ? "离岗" : "在岗")],
    ["情绪Top3 / emotion top3", topk || "无"],
  ];

  latestKv.innerHTML = "";
  for (const [k, v] of items) {
    const row = document.createElement("div");
    row.className = "kv";
    row.innerHTML = `<span class="k">${k}</span><span class="v">${v}</span>`;
    latestKv.appendChild(row);
  }
}

function activateStream(streamId) {
  const q = Number(document.getElementById("video-jpeg-quality").value || 90);
  const fs = Number(document.getElementById("video-font-scale").value || 0.7);
  document.getElementById("active-stream-id").value = streamId;
  liveVideo.src = `/streams/${streamId}/video?jpeg_quality=${encodeURIComponent(q)}&font_scale=${encodeURIComponent(fs)}&t=${Date.now()}`;
  log(`已切换到流: ${streamId}`);
}

async function refreshUSB() {
  const data = await api("/devices/usb-cameras");
  const devices = data.devices || [];
  usbSelect.innerHTML = "";
  if (!devices.length) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "未发现可用USB摄像头";
    usbSelect.appendChild(opt);
    return;
  }
  devices.forEach((d) => {
    const opt = document.createElement("option");
    opt.value = d.source;
    opt.textContent = `${d.name} (index=${d.id})`;
    usbSelect.appendChild(opt);
  });
  if (document.getElementById("stream-type").value === "usb") {
    sourceInput.value = usbSelect.value;
  }
}

async function refreshStreams() {
  const streams = await api("/streams");
  streamsBox.innerHTML = "";
  if (!streams.length) {
    streamsBox.textContent = "暂无视频源";
    return;
  }

  streams.forEach((item) => {
    const row = document.createElement("div");
    row.className = "item";
    row.innerHTML = `
      <div>
        <div><b>${item.stream_id}</b> (${item.stream_type})</div>
        <div class="meta">${item.name || "未命名"} | ${item.source} | ${item.width}x${item.height}@${item.target_fps} | ${item.status}</div>
      </div>
      <div>
        <button data-action="select" data-id="${item.stream_id}">查看</button>
        <button class="danger" data-action="stop" data-id="${item.stream_id}">停止</button>
      </div>
    `;
    streamsBox.appendChild(row);
  });
}

async function refreshFaces() {
  const faces = await api("/faces");
  facesBox.innerHTML = "";
  if (!faces.length) {
    facesBox.textContent = "人脸库为空";
    return;
  }

  faces.forEach((item) => {
    const row = document.createElement("div");
    row.className = "item";
    row.innerHTML = `
      <div>
        <div><b>${item.name}</b> (${item.person_id})</div>
        <div class="meta">${JSON.stringify(item.meta || {})}</div>
      </div>
      <button class="danger" data-face-del="${item.person_id}">删除</button>
    `;
    facesBox.appendChild(row);
  });
}

async function refreshModels() {
  const status = await api("/models/status");
  modelsBox.textContent = JSON.stringify(status, null, 2);
}

async function refreshReady() {
  const status = await api("/health/ready");
  readyBox.textContent = JSON.stringify(status, null, 2);
}

async function pullEvents() {
  const sid = document.getElementById("active-stream-id").value.trim();
  const query = sid ? `?stream_id=${encodeURIComponent(sid)}&limit=20` : "?limit=20";
  const data = await api(`/events${query}`);
  eventBox.textContent = JSON.stringify(data.events, null, 2);
  if (data.events && data.events.length > 0) {
    renderLatestEvent(data.events[data.events.length - 1]);
  }
}

function startMetricsPoll() {
  if (metricTimer) clearInterval(metricTimer);
  metricTimer = setInterval(async () => {
    const sid = document.getElementById("active-stream-id").value.trim();
    if (!sid) return;
    try {
      const data = await api(`/streams/${sid}/metrics`);
      renderMetrics(data);
    } catch (err) {
      log(`指标查询失败: ${err.message}`);
    }
  }, 1500);
}

function connectWs() {
  const sid = document.getElementById("active-stream-id").value.trim();
  if (!sid) {
    log("请先输入或选择 stream_id");
    return;
  }
  if (ws) ws.close();

  activateStream(sid);

  const scheme = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${scheme}://${location.host}/ws/streams/${sid}`);

  ws.onopen = () => {
    log(`WS已连接: ${sid}`);
    wsPingTimer = setInterval(() => {
      if (ws && ws.readyState === WebSocket.OPEN) ws.send("ping");
    }, 12000);
  };

  ws.onmessage = (event) => {
    eventBox.textContent = `${event.data}\n${eventBox.textContent}`;
    try {
      const parsed = JSON.parse(event.data);
      renderLatestEvent(parsed);
    } catch {
      // ignore parse errors
    }
  };

  ws.onerror = () => log("WS错误");
  ws.onclose = () => {
    if (ws && ws.readyState === WebSocket.CLOSED) {
      log("WS已断开（若后台提示 No supported WebSocket library，请执行: pip install -e '.[dev,vision]' 或 pip install websockets）");
    } else {
      log("WS已断开");
    }
    if (wsPingTimer) clearInterval(wsPingTimer);
  };
}

function disconnectWs() {
  if (ws) ws.close();
  ws = null;
  if (wsPingTimer) clearInterval(wsPingTimer);
}

document.getElementById("stream-type").addEventListener("change", (e) => {
  const typ = e.target.value;
  if (typ === "usb") {
    sourceInput.value = usbSelect.value || "0";
  } else {
    sourceInput.value = "";
  }
});

usbSelect.addEventListener("change", () => {
  if (document.getElementById("stream-type").value === "usb") {
    sourceInput.value = usbSelect.value;
  }
});

document.getElementById("stream-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const stream_type = document.getElementById("stream-type").value;
  const source = sourceInput.value.trim();
  const name = document.getElementById("stream-name").value.trim() || null;
  const width = Number(document.getElementById("stream-width").value || 1280);
  const height = Number(document.getElementById("stream-height").value || 720);
  const target_fps = Number(document.getElementById("stream-fps").value || 25);

  try {
    const out = await api("/streams", {
      method: "POST",
      body: JSON.stringify({ stream_type, source, name, width, height, target_fps }),
    });
    activateStream(out.stream_id);
    log(`已创建视频流: ${out.stream_id}`);
    await refreshStreams();
  } catch (err) {
    log(`创建视频流失败: ${err.message}`);
  }
});

document.getElementById("face-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const name = document.getElementById("face-name").value.trim();
  const imagesRaw = document.getElementById("face-images").value.trim();
  const metaRaw = document.getElementById("face-meta").value.trim();
  const images = imagesRaw ? imagesRaw.split(",").map((x) => x.trim()).filter(Boolean) : [];

  let meta = {};
  if (metaRaw) {
    try {
      meta = JSON.parse(metaRaw);
    } catch {
      log("meta 不是合法JSON，已使用空对象");
    }
  }

  try {
    const out = await api("/faces/enroll", {
      method: "POST",
      body: JSON.stringify({ name, images, meta }),
    });
    log(`人脸注册成功: ${out.person_id}`);
    await refreshFaces();
  } catch (err) {
    log(`人脸注册失败: ${err.message}`);
  }
});

document.getElementById("refresh-usb").addEventListener("click", () => refreshUSB().catch((e) => log(e.message)));
document.getElementById("refresh-streams").addEventListener("click", () => refreshStreams().catch((e) => log(e.message)));
document.getElementById("refresh-faces").addEventListener("click", () => refreshFaces().catch((e) => log(e.message)));
document.getElementById("refresh-models").addEventListener("click", () => refreshModels().catch((e) => log(e.message)));
document.getElementById("refresh-ready").addEventListener("click", () => refreshReady().catch((e) => log(e.message)));
document.getElementById("pull-events").addEventListener("click", () => pullEvents().catch((e) => log(e.message)));
document.getElementById("connect-ws").addEventListener("click", connectWs);
document.getElementById("disconnect-ws").addEventListener("click", disconnectWs);
document.getElementById("video-jpeg-quality").addEventListener("change", () => {
  const sid = document.getElementById("active-stream-id").value.trim();
  if (sid) activateStream(sid);
});
document.getElementById("video-font-scale").addEventListener("change", () => {
  const sid = document.getElementById("active-stream-id").value.trim();
  if (sid) activateStream(sid);
});

streamsBox.addEventListener("click", async (e) => {
  const btn = e.target.closest("button[data-action]");
  if (!btn) return;
  const streamId = btn.dataset.id;
  const action = btn.dataset.action;

  if (action === "select") {
    activateStream(streamId);
    return;
  }

  if (action === "stop") {
    try {
      await api(`/streams/${streamId}`, { method: "DELETE" });
      log(`已停止视频流: ${streamId}`);
      await refreshStreams();
      if (document.getElementById("active-stream-id").value.trim() === streamId) {
        liveVideo.removeAttribute("src");
      }
    } catch (err) {
      log(`停止视频流失败: ${err.message}`);
    }
  }
});

facesBox.addEventListener("click", async (e) => {
  const btn = e.target.closest("button[data-face-del]");
  if (!btn) return;
  const personId = btn.dataset.faceDel;
  try {
    await api(`/faces/${personId}`, { method: "DELETE" });
    log(`已删除人脸: ${personId}`);
    await refreshFaces();
  } catch (err) {
    log(`删除人脸失败: ${err.message}`);
  }
});

(async function boot() {
  startMetricsPoll();
  await refreshUSB();
  await refreshStreams();
  await refreshFaces();
  await refreshModels();
  await refreshReady();
  await pullEvents();
  log("控制台已就绪");
})();
