const PACKAGE_FILES = [
  "__init__.py",
  "dirp_radiance.py",
  "girp_radiance.py",
  "hirp_fixed_point.py",
  "hirp_rjpeg.py",
  "iirp_emissivity.py",
  "iirp_rjpeg.py",
  "iirp_transmission.py",
  "radiometry.py",
  "xts_radiance.py",
  "data/girp_tables.json",
  "data/hirp_tables.json",
  "data/iirp_tables.json",
];

const I18N = {
  zh: {
    pageTitle: "DJI 红外局部测温台",
    appTitle: "DJI 红外局部测温台",
    langToggle: "EN",
    openFile: "打开 R-JPEG",
    expandTitle: "以选框中心为基准向外扩展的倍率",
    expandLabel: "扩展倍率",
    expandUnit: "倍",
    zoomOutTitle: "缩小 (-)",
    zoomInTitle: "放大 (+)",
    zoomFit: "适应窗口",
    zoomFitTitle: "适应窗口 (0)",
    clearRoi: "清除选框",
    emptyTitle: "载入 DJI R-JPEG 热成像原图",
    emptyDesc: "所有测温计算在浏览器本地通过 Pyodide 完成，图像不上传至任何服务器。",
    selectFile: "选择本地 R-JPEG 文件",
    guideDraw: "左键拖拽画框",
    guidePan: "右键拖拽平移",
    guideZoom: "滚轮缩放",
    cursorDefault: "悬停图像查看实时温度",
    cursorOutside: "光标在图像外",
    roiSection: "选区测温",
    roiNone: "未选区",
    roiDone: (r) => `${r}× 已测量`,
    innerMaxLabel: "内窗口最高温",
    outerMinLabel: "外框最低温",
    coordNone: "坐标 --",
    deltaLabel: "局部温差",
    meansLabel: "内框 / 外框均值",
    innerBoxLabel: "内框矩阵范围",
    outerBoxLabel: "外框矩阵范围",
    imageSection: "整图参数",
    fileLabel: "文件",
    resolutionLabel: "可见光 / 红外",
    globalTempLabel: "高 / 低 / 均温",
    historySection: "测量记录",
    clearHistory: "清空",
    historyHint: "按住鼠标左键在图上画框即可记录",
    engineLoadingPyodide: "正在加载 Pyodide 运行时…",
    engineLoadingNumpy: "正在加载 NumPy…",
    engineLoadingPkg: "正在挂载测温模块…",
    engineReady: "本地测温引擎就绪",
    engineFailed: (msg) => `初始化失败: ${msg}`,
    engineNotReadyAlert: "本地测温引擎仍在初始化，请稍候几秒再试。",
    parsingFile: (name) => `正在解析 ${name}…`,
    decodeError: "无法解码 JPEG 图像",
    measureError: (msg) => `测温失败：${msg}\n请确认上传的是未重编码的原始 DJI R-JPEG 文件。`,
    missingModule: "未找到 thermal_measurement 模块目录",
    fetchFailed: (p, s) => `加载失败: ${p} (${s})`,
  },
  en: {
    pageTitle: "DJI Thermal ROI Workbench",
    appTitle: "DJI Thermal ROI Workbench",
    langToggle: "中文",
    openFile: "Open R-JPEG",
    expandTitle: "Expansion factor around the drawn window center",
    expandLabel: "Expand",
    expandUnit: "×",
    zoomOutTitle: "Zoom out (-)",
    zoomInTitle: "Zoom in (+)",
    zoomFit: "Fit",
    zoomFitTitle: "Fit to window (0)",
    clearRoi: "Clear ROI",
    emptyTitle: "Load a DJI R-JPEG Thermal Image",
    emptyDesc: "All radiometric calculations run locally in your browser via Pyodide. Images are never uploaded.",
    selectFile: "Select Local R-JPEG",
    guideDraw: "Left-drag to draw ROI",
    guidePan: "Right-drag to pan",
    guideZoom: "Scroll to zoom",
    cursorDefault: "Hover image to inspect pixel temperature",
    cursorOutside: "Cursor outside image",
    roiSection: "ROI Measurement",
    roiNone: "No ROI",
    roiDone: (r) => `${r}× Measured`,
    innerMaxLabel: "Inner Max",
    outerMinLabel: "Outer Min",
    coordNone: "Coord --",
    deltaLabel: "Delta (Max − Min)",
    meansLabel: "Inner / Outer Mean",
    innerBoxLabel: "Inner IR Bounds",
    outerBoxLabel: "Outer IR Bounds",
    imageSection: "Image Metadata",
    fileLabel: "File",
    resolutionLabel: "Visual / IR",
    globalTempLabel: "Max / Min / Mean",
    historySection: "History",
    clearHistory: "Clear",
    historyHint: "Left-drag on the image to record ROI stats",
    engineLoadingPyodide: "Loading Pyodide runtime…",
    engineLoadingNumpy: "Loading NumPy…",
    engineLoadingPkg: "Mounting thermal module…",
    engineReady: "Local engine ready",
    engineFailed: (msg) => `Init failed: ${msg}`,
    engineNotReadyAlert: "Local engine is still initializing. Please wait a moment.",
    parsingFile: (name) => `Parsing ${name}…`,
    decodeError: "Failed to decode JPEG image",
    measureError: (msg) => `Measurement failed: ${msg}\nPlease use an unmodified original DJI R-JPEG file.`,
    missingModule: "thermal_measurement package directory not found",
    fetchFailed: (p, s) => `Failed to fetch: ${p} (${s})`,
  },
};

const els = {
  engineStatus: document.getElementById("engine-status"),
  engineStatusText: document.getElementById("engine-status-text"),
  langZhBtn: document.getElementById("lang-zh-btn"),
  langEnBtn: document.getElementById("lang-en-btn"),
  fileInput: document.getElementById("file-input"),
  zoomOutBtn: document.getElementById("zoom-out-btn"),
  zoomInBtn: document.getElementById("zoom-in-btn"),
  zoomFitBtn: document.getElementById("zoom-fit-btn"),
  zoomLabel: document.getElementById("zoom-label"),
  expandRatio: document.getElementById("expand-ratio"),
  resetRoiBtn: document.getElementById("reset-roi-btn"),
  dropzone: document.getElementById("dropzone"),
  canvas: document.getElementById("roi-canvas"),
  emptyState: document.getElementById("empty-state"),
  busyOverlay: document.getElementById("busy-overlay"),
  busyText: document.getElementById("busy-text"),
  labelRatio: document.getElementById("label-ratio"),
  cursorReadout: document.getElementById("cursor-readout"),
  roiBadge: document.getElementById("roi-badge"),
  valInnerMax: document.getElementById("val-inner-max"),
  posInnerMax: document.getElementById("pos-inner-max"),
  valOuterMin: document.getElementById("val-outer-min"),
  posOuterMin: document.getElementById("pos-outer-min"),
  valDelta: document.getElementById("val-delta"),
  valMeans: document.getElementById("val-means"),
  boxInnerTemp: document.getElementById("box-inner-temp"),
  boxOuterTemp: document.getElementById("box-outer-temp"),
  metaFilename: document.getElementById("meta-filename"),
  metaResolution: document.getElementById("meta-resolution"),
  metaGlobalTemps: document.getElementById("meta-global-temps"),
  historyList: document.getElementById("history-list"),
  clearHistoryBtn: document.getElementById("clear-history-btn"),
};

const ctx = els.canvas.getContext("2d");

const state = {
  lang: localStorage.getItem("dji_roi_lang") === "en" ? "en" : "zh",
  enginePhase: { kind: "loading", key: "engineLoadingPyodide", arg: null },
  pyodide: null,
  ready: false,
  image: null,
  imgW: 0,
  imgH: 0,
  tempGrid: null,
  tempW: 0,
  tempH: 0,
  draggingRoi: false,
  panning: false,
  panStartScreen: null,
  panStartOffset: null,
  startImgPt: null,
  dragBox: null,
  lastInnerBox: null,
  stats: null,
  view: {
    scale: 1,
    fitScale: 1,
    offsetX: 0,
    offsetY: 0,
  },
};

function t(key, ...args) {
  const dict = I18N[state.lang] || I18N.zh;
  const entry = dict[key];
  return typeof entry === "function" ? entry(...args) : entry;
}

function applyLanguage() {
  document.documentElement.lang = state.lang === "en" ? "en" : "zh-CN";
  document.title = t("pageTitle");
  els.langZhBtn.classList.toggle("active", state.lang === "zh");
  els.langEnBtn.classList.toggle("active", state.lang === "en");

  document.querySelectorAll("[data-i18n]").forEach((node) => {
    const key = node.getAttribute("data-i18n");
    if (key) node.textContent = t(key);
  });

  document.querySelectorAll("[data-i18n-title]").forEach((node) => {
    const key = node.getAttribute("data-i18n-title");
    if (key) node.title = t(key);
  });

  setEngineStatus(state.enginePhase.kind, state.enginePhase.key, state.enginePhase.arg);
  updateStatsPanel(state.stats);
  if (!state.tempGrid) {
    els.cursorReadout.textContent = t("cursorDefault");
  }
}

function setEngineStatus(kind, key, arg = null) {
  state.enginePhase = { kind, key, arg };
  els.engineStatus.className = `engine-badge engine-${kind}`;
  els.engineStatusText.textContent = t(key, arg);
}

function setBusy(busy, text = "正在处理…") {
  els.busyText.textContent = text;
  els.busyOverlay.classList.toggle("hidden", !busy);
}

function getExpandRatio() {
  const val = parseFloat(els.expandRatio.value);
  return Number.isFinite(val) && val >= 1.0 ? val : 1.2;
}

function syncCanvasSize() {
  const rect = els.dropzone.getBoundingClientRect();
  const w = Math.max(1, Math.floor(rect.width));
  const h = Math.max(1, Math.floor(rect.height));
  if (els.canvas.width !== w || els.canvas.height !== h) {
    els.canvas.width = w;
    els.canvas.height = h;
  }
}

function updateZoomUi() {
  els.zoomLabel.textContent = `${Math.round(state.view.scale * 100)}%`;
  const hasImage = Boolean(state.image);
  els.zoomOutBtn.disabled = !hasImage;
  els.zoomInBtn.disabled = !hasImage;
  els.zoomFitBtn.disabled = !hasImage;
}

function fitToViewport() {
  if (!state.image) return;
  syncCanvasSize();
  const pad = 20;
  const availW = Math.max(1, els.canvas.width - pad * 2);
  const availH = Math.max(1, els.canvas.height - pad * 2);
  const fitScale = Math.min(availW / state.imgW, availH / state.imgH);
  state.view.fitScale = fitScale;
  state.view.scale = fitScale;
  state.view.offsetX = (els.canvas.width - state.imgW * fitScale) * 0.5;
  state.view.offsetY = (els.canvas.height - state.imgH * fitScale) * 0.5;
  updateZoomUi();
  renderCanvas();
}

function zoomAtScreenPoint(factor, sx, sy) {
  if (!state.image) return;
  const minScale = Math.min(0.1, state.view.fitScale * 0.4);
  const maxScale = 24;
  const nextScale = Math.max(minScale, Math.min(maxScale, state.view.scale * factor));
  if (nextScale === state.view.scale) return;

  const imgX = (sx - state.view.offsetX) / state.view.scale;
  const imgY = (sy - state.view.offsetY) / state.view.scale;

  state.view.scale = nextScale;
  state.view.offsetX = sx - imgX * nextScale;
  state.view.offsetY = sy - imgY * nextScale;
  updateZoomUi();
  renderCanvas();
}

function screenToImage(sx, sy, clamp = true) {
  let ix = (sx - state.view.offsetX) / state.view.scale;
  let iy = (sy - state.view.offsetY) / state.view.scale;
  if (clamp) {
    ix = Math.max(0, Math.min(state.imgW, ix));
    iy = Math.max(0, Math.min(state.imgH, iy));
  }
  return [ix, iy];
}

function imageToScreen(ix, iy) {
  return [
    ix * state.view.scale + state.view.offsetX,
    iy * state.view.scale + state.view.offsetY,
  ];
}

async function resolvePackageBaseUrl() {
  for (const candidate of ["./thermal_measurement", "../thermal_measurement"]) {
    const res = await fetch(`${candidate}/__init__.py`, { method: "HEAD" });
    if (res.ok) return candidate;
  }
  throw new Error(t("missingModule"));
}

async function initEngine() {
  try {
    setEngineStatus("loading", "engineLoadingPyodide");
    const pyodide = await loadPyodide();

    setEngineStatus("loading", "engineLoadingNumpy");
    await pyodide.loadPackage("numpy");

    setEngineStatus("loading", "engineLoadingPkg");
    const baseUrl = await resolvePackageBaseUrl();
    pyodide.FS.mkdirTree("/app/thermal_measurement/data");

    await Promise.all(
      PACKAGE_FILES.map(async (relPath) => {
        const res = await fetch(`${baseUrl}/${relPath}`);
        if (!res.ok) {
          throw new Error(t("fetchFailed", relPath, res.status));
        }
        const content = new Uint8Array(await res.arrayBuffer());
        pyodide.FS.writeFile(`/app/thermal_measurement/${relPath}`, content);
      })
    );

    await pyodide.runPythonAsync(`
import sys
if "/app" not in sys.path:
    sys.path.insert(0, "/app")
from thermal_measurement import measure_float32
    `);

    state.pyodide = pyodide;
    state.ready = true;
    setEngineStatus("ready", "engineReady");
  } catch (err) {
    console.error(err);
    setEngineStatus("error", "engineFailed", err.message);
  }
}

function clampBox(x1, y1, x2, y2, width, height) {
  const ix1 = Math.max(0, Math.min(width - 1, Math.floor(Math.min(x1, x2))));
  const iy1 = Math.max(0, Math.min(height - 1, Math.floor(Math.min(y1, y2))));
  const ix2 = Math.max(ix1 + 1, Math.min(width, Math.ceil(Math.max(x1, x2))));
  const iy2 = Math.max(iy1 + 1, Math.min(height, Math.ceil(Math.max(y1, y2))));
  return [ix1, iy1, ix2, iy2];
}

function expandBoxAroundCenter(box, scale, width, height) {
  const [x1, y1, x2, y2] = box;
  const cx = (x1 + x2) * 0.5;
  const cy = (y1 + y2) * 0.5;
  const halfW = Math.abs(x2 - x1) * 0.5 * scale;
  const halfH = Math.abs(y2 - y1) * 0.5 * scale;
  return clampBox(cx - halfW, cy - halfH, cx + halfW, cy + halfH, width, height);
}

function computeRoiStats(roiDisp) {
  const dispW = state.imgW;
  const dispH = state.imgH;
  const { tempGrid, tempW, tempH } = state;
  const expandRatio = getExpandRatio();

  const innerDisp = clampBox(roiDisp[0], roiDisp[1], roiDisp[2], roiDisp[3], dispW, dispH);
  const outerDisp = expandBoxAroundCenter(innerDisp, expandRatio, dispW, dispH);

  const scaleX = tempW / dispW;
  const scaleY = tempH / dispH;

  const innerTemp = clampBox(
    innerDisp[0] * scaleX,
    innerDisp[1] * scaleY,
    innerDisp[2] * scaleX,
    innerDisp[3] * scaleY,
    tempW,
    tempH
  );
  const outerTemp = clampBox(
    outerDisp[0] * scaleX,
    outerDisp[1] * scaleY,
    outerDisp[2] * scaleX,
    outerDisp[3] * scaleY,
    tempW,
    tempH
  );

  let maxTemp = -Infinity;
  let maxTx = innerTemp[0];
  let maxTy = innerTemp[1];
  let innerSum = 0;
  let innerCount = 0;

  for (let y = innerTemp[1]; y < innerTemp[3]; y++) {
    const rowOffset = y * tempW;
    for (let x = innerTemp[0]; x < innerTemp[2]; x++) {
      const t = tempGrid[rowOffset + x];
      innerSum += t;
      innerCount += 1;
      if (t > maxTemp) {
        maxTemp = t;
        maxTx = x;
        maxTy = y;
      }
    }
  }

  let minTemp = Infinity;
  let minTx = outerTemp[0];
  let minTy = outerTemp[1];
  let outerSum = 0;
  let outerCount = 0;

  for (let y = outerTemp[1]; y < outerTemp[3]; y++) {
    const rowOffset = y * tempW;
    for (let x = outerTemp[0]; x < outerTemp[2]; x++) {
      const t = tempGrid[rowOffset + x];
      outerSum += t;
      outerCount += 1;
      if (t < minTemp) {
        minTemp = t;
        minTx = x;
        minTy = y;
      }
    }
  }

  return {
    expandRatio,
    innerDisp,
    outerDisp,
    innerTemp,
    outerTemp,
    maxTemp,
    maxPtTemp: [maxTx, maxTy],
    maxPtDisp: [(maxTx + 0.5) / scaleX, (maxTy + 0.5) / scaleY],
    minTemp,
    minPtTemp: [minTx, minTy],
    minPtDisp: [(minTx + 0.5) / scaleX, (minTy + 0.5) / scaleY],
    innerMean: innerSum / innerCount,
    outerMean: outerSum / outerCount,
  };
}

function drawCross(sx, sy, color, tilted = false) {
  const size = 8;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  if (tilted) {
    ctx.moveTo(sx - size, sy - size);
    ctx.lineTo(sx + size, sy + size);
    ctx.moveTo(sx + size, sy - size);
    ctx.lineTo(sx - size, sy + size);
  } else {
    ctx.moveTo(sx - size, sy);
    ctx.lineTo(sx + size, sy);
    ctx.moveTo(sx, sy - size);
    ctx.lineTo(sx, sy + size);
  }
  ctx.stroke();
  ctx.restore();
}

function drawTag(text, sx, sy, color) {
  ctx.save();
  ctx.font = "600 12px Consolas, monospace";
  const padX = 7;
  const textW = ctx.measureText(text).width;
  const boxW = textW + padX * 2;
  const boxH = 22;
  const clampedX = Math.max(4, Math.min(els.canvas.width - boxW - 4, sx));
  const clampedY = Math.max(4, Math.min(els.canvas.height - boxH - 4, sy));

  ctx.fillStyle = "rgba(14, 16, 19, 0.88)";
  ctx.fillRect(clampedX, clampedY, boxW, boxH);
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.strokeRect(clampedX, clampedY, boxW, boxH);
  ctx.fillStyle = color;
  ctx.fillText(text, clampedX + padX, clampedY + 15);
  ctx.restore();
}

function drawBoxInScreen(imgBox, color, dashed = false) {
  const [sx1, sy1] = imageToScreen(imgBox[0], imgBox[1]);
  const [sx2, sy2] = imageToScreen(imgBox[2], imgBox[3]);
  ctx.save();
  if (dashed) ctx.setLineDash([7, 4]);
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.strokeRect(sx1, sy1, sx2 - sx1, sy2 - sy1);
  ctx.restore();
  return [sx1, sy1, sx2, sy2];
}

function renderCanvas() {
  if (!state.image) return;
  syncCanvasSize();
  const cw = els.canvas.width;
  const ch = els.canvas.height;
  ctx.clearRect(0, 0, cw, ch);

  ctx.save();
  ctx.imageSmoothingEnabled = state.view.scale < 3;
  ctx.drawImage(
    state.image,
    state.view.offsetX,
    state.view.offsetY,
    state.imgW * state.view.scale,
    state.imgH * state.view.scale
  );
  ctx.restore();

  if (state.dragBox) {
    const inner = clampBox(
      state.dragBox[0],
      state.dragBox[1],
      state.dragBox[2],
      state.dragBox[3],
      state.imgW,
      state.imgH
    );
    const outer = expandBoxAroundCenter(inner, getExpandRatio(), state.imgW, state.imgH);
    drawBoxInScreen(outer, "#4cc9f0", true);
    drawBoxInScreen(inner, "#ff5a36", false);
    return;
  }

  if (state.stats) {
    const s = state.stats;
    const [ix1, iy1] = drawBoxInScreen(s.innerDisp, "#ff5a36", false);
    const [ox1, , , oy2] = drawBoxInScreen(s.outerDisp, "#4cc9f0", true);

    const [maxSx, maxSy] = imageToScreen(s.maxPtDisp[0], s.maxPtDisp[1]);
    const [minSx, minSy] = imageToScreen(s.minPtDisp[0], s.minPtDisp[1]);
    drawCross(maxSx, maxSy, "#ff5a36", false);
    drawCross(minSx, minSy, "#4cc9f0", true);

    drawTag(`Max ${s.maxTemp.toFixed(2)}°C`, ix1, iy1 - 26, "#ff8566");
    drawTag(`${s.expandRatio.toFixed(1)}x Min ${s.minTemp.toFixed(2)}°C`, ox1, oy2 + 5, "#7ad7f5");
  }
}

function updateStatsPanel(stats) {
  if (!stats) {
    els.roiBadge.textContent = t("roiNone");
    els.valInnerMax.textContent = "--";
    els.posInnerMax.textContent = t("coordNone");
    els.valOuterMin.textContent = "--";
    els.posOuterMin.textContent = t("coordNone");
    els.valDelta.textContent = "--";
    els.valMeans.textContent = "--";
    els.boxInnerTemp.textContent = "--";
    els.boxOuterTemp.textContent = "--";
    return;
  }

  els.roiBadge.textContent = t("roiDone", stats.expandRatio.toFixed(1));
  els.valInnerMax.textContent = `${stats.maxTemp.toFixed(2)} °C`;
  els.posInnerMax.textContent = `IR (${stats.maxPtTemp[0]}, ${stats.maxPtTemp[1]})`;
  els.valOuterMin.textContent = `${stats.minTemp.toFixed(2)} °C`;
  els.posOuterMin.textContent = `IR (${stats.minPtTemp[0]}, ${stats.minPtTemp[1]})`;
  els.valDelta.textContent = `${(stats.maxTemp - stats.minTemp).toFixed(2)} °C`;
  els.valMeans.textContent = `${stats.innerMean.toFixed(2)} / ${stats.outerMean.toFixed(2)} °C`;
  els.boxInnerTemp.textContent = `[${stats.innerTemp.join(", ")}]`;
  els.boxOuterTemp.textContent = `[${stats.outerTemp.join(", ")}]`;
}

function appendHistory(stats) {
  if (els.historyList.querySelector(".empty-hint")) {
    els.historyList.innerHTML = "";
  }
  const item = document.createElement("div");
  item.className = "history-item";
  item.innerHTML = `
    <span>Max ${stats.maxTemp.toFixed(2)}°C / Min ${stats.minTemp.toFixed(2)}°C</span>
    <span>Δ ${(stats.maxTemp - stats.minTemp).toFixed(2)}°C</span>
  `;
  els.historyList.prepend(item);
}

async function handleFile(file) {
  if (!file) return;
  if (!state.ready) {
    alert(t("engineNotReadyAlert"));
    return;
  }

  setBusy(true, t("parsingFile", file.name));
  try {
    const buffer = await file.arrayBuffer();
    const bytes = new Uint8Array(buffer);

    const blobUrl = URL.createObjectURL(new Blob([bytes], { type: "image/jpeg" }));
    const img = await new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error(t("decodeError")));
      image.src = blobUrl;
    });
    URL.revokeObjectURL(blobUrl);

    state.pyodide.globals.set("raw_jpeg_bytes", bytes);
    const pyResult = await state.pyodide.runPythonAsync(`
temps, (th, tw) = measure_float32(bytes(raw_jpeg_bytes))
(temps.reshape(-1), int(th), int(tw), float(temps.min()), float(temps.max()), float(temps.mean()))
    `);

    const [tempsProxy, th, tw, tMin, tMax, tMean] = pyResult.toJs();
    const tempGrid = new Float32Array(tempsProxy);
    pyResult.destroy();
    state.pyodide.globals.delete("raw_jpeg_bytes");

    state.image = img;
    state.imgW = img.naturalWidth;
    state.imgH = img.naturalHeight;
    state.tempGrid = tempGrid;
    state.tempH = th;
    state.tempW = tw;
    state.dragBox = null;
    state.lastInnerBox = null;
    state.stats = null;

    els.canvas.classList.add("visible");
    els.emptyState.classList.add("hidden");
    els.resetRoiBtn.disabled = false;

    els.metaFilename.textContent = file.name;
    els.metaFilename.title = file.name;
    els.metaResolution.textContent = `${img.naturalWidth}×${img.naturalHeight} / ${tw}×${th}`;
    els.metaGlobalTemps.textContent = `${tMax.toFixed(2)} / ${tMin.toFixed(2)} / ${tMean.toFixed(2)} °C`;

    updateStatsPanel(null);
    fitToViewport();
  } catch (err) {
    console.error(err);
    alert(t("measureError", err.message));
  } finally {
    setBusy(false);
  }
}

function getScreenPoint(event) {
  const rect = els.canvas.getBoundingClientRect();
  return [event.clientX - rect.left, event.clientY - rect.top];
}

function updateCursorReadout(sx, sy) {
  if (!state.tempGrid) return;
  const [ix, iy] = screenToImage(sx, sy, false);
  if (ix < 0 || iy < 0 || ix >= state.imgW || iy >= state.imgH) {
    els.cursorReadout.textContent = t("cursorOutside");
    return;
  }
  const tx = Math.min(state.tempW - 1, Math.max(0, Math.floor((ix * state.tempW) / state.imgW)));
  const ty = Math.min(state.tempH - 1, Math.max(0, Math.floor((iy * state.tempH) / state.imgH)));
  const temp = state.tempGrid[ty * state.tempW + tx];
  els.cursorReadout.textContent = `IR(${tx}, ${ty})  ${temp.toFixed(2)} °C`;
}

els.canvas.addEventListener("contextmenu", (e) => e.preventDefault());

els.canvas.addEventListener("wheel", (e) => {
  if (!state.image) return;
  e.preventDefault();
  const [sx, sy] = getScreenPoint(e);
  const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
  zoomAtScreenPoint(factor, sx, sy);
}, { passive: false });

els.canvas.addEventListener("pointerdown", (e) => {
  if (!state.tempGrid) return;
  els.canvas.setPointerCapture(e.pointerId);
  const [sx, sy] = getScreenPoint(e);

  if (e.button === 2 || e.button === 1) {
    state.panning = true;
    state.panStartScreen = [sx, sy];
    state.panStartOffset = [state.view.offsetX, state.view.offsetY];
    els.canvas.classList.add("mode-panning");
    return;
  }

  if (e.button === 0) {
    const pt = screenToImage(sx, sy, true);
    state.draggingRoi = true;
    state.startImgPt = pt;
    state.dragBox = [pt[0], pt[1], pt[0] + 1, pt[1] + 1];
    renderCanvas();
  }
});

els.canvas.addEventListener("pointermove", (e) => {
  const [sx, sy] = getScreenPoint(e);
  updateCursorReadout(sx, sy);

  if (state.panning && state.panStartScreen && state.panStartOffset) {
    state.view.offsetX = state.panStartOffset[0] + (sx - state.panStartScreen[0]);
    state.view.offsetY = state.panStartOffset[1] + (sy - state.panStartScreen[1]);
    renderCanvas();
    return;
  }

  if (state.draggingRoi && state.startImgPt) {
    const pt = screenToImage(sx, sy, true);
    state.dragBox = [state.startImgPt[0], state.startImgPt[1], pt[0], pt[1]];
    renderCanvas();
  }
});

function finishPointer(e) {
  if (state.panning) {
    state.panning = false;
    state.panStartScreen = null;
    state.panStartOffset = null;
    els.canvas.classList.remove("mode-panning");
    return;
  }

  if (state.draggingRoi && state.startImgPt) {
    const [sx, sy] = getScreenPoint(e);
    const pt = screenToImage(sx, sy, true);
    state.draggingRoi = false;
    const box = [state.startImgPt[0], state.startImgPt[1], pt[0], pt[1]];
    state.dragBox = null;
    state.lastInnerBox = box;
    state.stats = computeRoiStats(box);
    updateStatsPanel(state.stats);
    appendHistory(state.stats);
    renderCanvas();
  }
}

els.canvas.addEventListener("pointerup", finishPointer);
els.canvas.addEventListener("pointercancel", () => {
  state.panning = false;
  state.draggingRoi = false;
  state.dragBox = null;
  els.canvas.classList.remove("mode-panning");
  renderCanvas();
});

window.addEventListener("keydown", (e) => {
  if ((e.key === "=" || e.key === "+") && state.image) {
    zoomAtScreenPoint(1.2, els.canvas.width * 0.5, els.canvas.height * 0.5);
  } else if (e.key === "-" && state.image) {
    zoomAtScreenPoint(1 / 1.2, els.canvas.width * 0.5, els.canvas.height * 0.5);
  } else if (e.key === "0" && state.image) {
    fitToViewport();
  }
});

const resizeObserver = new ResizeObserver(() => {
  if (state.image) renderCanvas();
});
resizeObserver.observe(els.dropzone);

els.zoomInBtn.addEventListener("click", () =>
  zoomAtScreenPoint(1.25, els.canvas.width * 0.5, els.canvas.height * 0.5)
);
els.zoomOutBtn.addEventListener("click", () =>
  zoomAtScreenPoint(1 / 1.25, els.canvas.width * 0.5, els.canvas.height * 0.5)
);
els.zoomFitBtn.addEventListener("click", fitToViewport);

els.expandRatio.addEventListener("input", () => {
  const ratio = getExpandRatio();
  els.labelRatio.textContent = ratio.toFixed(1);
  if (state.lastInnerBox && state.tempGrid) {
    state.stats = computeRoiStats(state.lastInnerBox);
    updateStatsPanel(state.stats);
    renderCanvas();
  }
});

els.resetRoiBtn.addEventListener("click", () => {
  state.dragBox = null;
  state.lastInnerBox = null;
  state.stats = null;
  updateStatsPanel(null);
  renderCanvas();
});

els.clearHistoryBtn.addEventListener("click", () => {
  els.historyList.innerHTML = `<p class="empty-hint" data-i18n="historyHint">${t("historyHint")}</p>`;
});

function setLanguage(lang) {
  state.lang = lang === "en" ? "en" : "zh";
  try {
    localStorage.setItem("dji_roi_lang", state.lang);
  } catch {
    // ignore storage errors
  }
  applyLanguage();
}

els.langZhBtn.addEventListener("click", () => setLanguage("zh"));
els.langEnBtn.addEventListener("click", () => setLanguage("en"));

els.fileInput.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (file) handleFile(file);
  e.target.value = "";
});

els.dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropzone.classList.add("drag-over");
});

els.dropzone.addEventListener("dragleave", () => {
  els.dropzone.classList.remove("drag-over");
});

els.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropzone.classList.remove("drag-over");
  const file = e.dataTransfer?.files?.[0];
  if (file) handleFile(file);
});

applyLanguage();
initEngine();
