document.addEventListener('DOMContentLoaded', () => {
  const root = document.getElementById('viz-root');
  if (!root) return;

  const heatmapCanvas = document.getElementById('heatmap-canvas');
  const colorbarCanvas = document.getElementById('heatmap-colorbar');
  const trajectoryCanvas = document.getElementById('trajectory-canvas');
  const legend = document.getElementById('heatmap-legend');
  const subject = document.getElementById('viz-subject');
  const relativeToggle = document.getElementById('heatmap-relative');
  const eventToggle = document.getElementById('traj-events');
  const smoothToggle = document.getElementById('traj-smoothed');
  const strideInput = document.getElementById('traj-stride');
  const heatmapStartInput = document.getElementById('heatmap-start-sec');
  const heatmapEndInput = document.getElementById('heatmap-end-sec');
  const heatmapStartRange = document.getElementById('heatmap-start-range');
  const heatmapEndRange = document.getElementById('heatmap-end-range');
  const heatmapRangeFill = document.getElementById('heatmap-range-fill');
  const trajStartInput = document.getElementById('traj-start-sec');
  const trajEndInput = document.getElementById('traj-end-sec');
  const trajStartRange = document.getElementById('traj-start-range');
  const trajEndRange = document.getElementById('traj-end-range');
  const trajRangeFill = document.getElementById('traj-range-fill');
  let payload = null;
  let zoom = 1;

  const EMPTY_CELL = '#cbd5e1';

  const heatColor = (t) => {
    const clamped = Math.max(0, Math.min(1, t));
    const stops = [
      [0, 30, 80, 220],
      [0.33, 20, 170, 70],
      [0.66, 240, 220, 30],
      [1, 220, 30, 30],
    ];
    let i = 0;
    while (i < stops.length - 2 && clamped > stops[i + 1][0]) i += 1;
    const a = stops[i];
    const b = stops[i + 1];
    const u = (clamped - a[0]) / Math.max(b[0] - a[0], 1e-6);
    const mix = (idx) => Math.round(a[idx] + (b[idx] - a[idx]) * u);
    return `rgb(${mix(1)}, ${mix(2)}, ${mix(3)})`;
  };

  const VIEW_SIZE = 480;
  const COLORBAR_WIDTH = 56;
  const PNG_SCALE = 4;

  const prepareCanvas = (canvas, cssW, cssH) => {
    if (!canvas) return null;
    const ctx = canvas.getContext('2d');
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;
    canvas.width = Math.round(cssW * PNG_SCALE);
    canvas.height = Math.round(cssH * PNG_SCALE);
    ctx.setTransform(PNG_SCALE, 0, 0, PNG_SCALE, 0, 0);
    return ctx;
  };

  const pngBase = () => {
    const raw = root.dataset.outputName || 'visualization';
    const safe = raw.replace(/[^\w\-]+/g, '_').replace(/^_+|_+$/g, '');
    return safe || 'visualization';
  };

  const downloadCanvas = (canvas, name) => {
    const link = document.createElement('a');
    link.download = name;
    link.href = canvas.toDataURL('image/png');
    link.click();
  };

  const blankCanvas = (canvas, cssW, cssH, fill) => {
    const ctx = prepareCanvas(canvas, cssW, cssH);
    if (!ctx) return;
    ctx.clearRect(0, 0, cssW, cssH);
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fillRect(0, 0, cssW, cssH);
    }
  };

  const readWindow = (startInput, endInput) => {
    const span = payload?.timeSpan || { startSec: 0, endSec: 0, frameRate: 30 };
    const start = Number(startInput?.value);
    const end = Number(endInput?.value);
    return {
      startSec: Number.isFinite(start) ? start : span.startSec,
      endSec: Number.isFinite(end) ? end : span.endSec,
      frameRate: span.frameRate || 30,
    };
  };

  const heatmapWindow = () => readWindow(heatmapStartInput, heatmapEndInput);
  const trajectoryWindow = () => readWindow(trajStartInput, trajEndInput);

  const frameBounds = (window) => {
    const startFrame = Math.floor(window.startSec * window.frameRate);
    const endFrame = Math.ceil(window.endSec * window.frameRate);
    return { startFrame, endFrame };
  };

  const aggregateHeatmap = () => {
    const heat = payload.heatmap;
    const rows = heat.rows;
    const cols = heat.cols;
    const frames = Array.from({ length: rows }, () => Array(cols).fill(0));
    const { startFrame, endFrame } = frameBounds(heatmapWindow());
    (payload.gridHits || []).forEach(([frame, row, col]) => {
      if (frame < startFrame || frame > endFrame) return;
      if (row < 0 || col < 0 || row >= rows || col >= cols) return;
      frames[row][col] += 1;
    });
    const frameRate = heatmapWindow().frameRate;
    const seconds = frames.map((row) => row.map((value) => value / frameRate));
    const peakFrames = Math.max(...frames.flat(), 0);
    const relative = frames.map((row) => row.map((value) => (peakFrames > 0 ? value / peakFrames : 0)));
    return {
      frames,
      seconds,
      relative,
      maxFrames: peakFrames,
      minFrames: Math.min(...frames.flat(), 0),
      maxSeconds: peakFrames / frameRate,
      minSeconds: Math.min(...seconds.flat(), 0),
    };
  };

  const drawColorbar = (maxValue, relative) => {
    const ctx = prepareCanvas(colorbarCanvas, COLORBAR_WIDTH, VIEW_SIZE);
    if (!ctx) return;
    const width = COLORBAR_WIDTH;
    const height = VIEW_SIZE;
    ctx.clearRect(0, 0, width, height);
    for (let y = 0; y < height; y += 1) {
      const t = 1 - y / Math.max(height - 1, 1);
      ctx.fillStyle = heatColor(t);
      ctx.fillRect(8, y, 18, 1);
    }
    ctx.fillStyle = '#334155';
    ctx.font = '11px sans-serif';
    ctx.fillText(relative ? '1' : String(Math.round(maxValue)), 30, 12);
    ctx.fillText(relative ? '0' : '0', 30, height - 4);
  };

  const drawHeatmap = () => {
    if (!payload || !heatmapCanvas) return;
    const heat = payload.heatmap;
    const tank = payload.tank;
    const aggregated = aggregateHeatmap();
    const ctx = prepareCanvas(heatmapCanvas, VIEW_SIZE, VIEW_SIZE);
    if (!ctx) return;
    const w = VIEW_SIZE;
    const h = VIEW_SIZE;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#f8fafc';
    ctx.fillRect(0, 0, w, h);
    const relative = Boolean(relativeToggle?.checked);
    const grid = relative ? aggregated.relative : aggregated.frames;
    const maxValue = relative ? 1 : aggregated.maxFrames || 1;

    if (heat.type === 'polar' && tank.shape === 'CIRCLE') {
      const cx = w / 2;
      const cy = h / 2;
      const radius = Math.min(w, h) * 0.42;
      const radial = heat.rows;
      const angular = heat.cols;
      for (let r = 0; r < radial; r += 1) {
        const inner = (r / radial) * radius;
        const outer = ((r + 1) / radial) * radius;
        for (let a = 0; a < angular; a += 1) {
          // Canvas Y is down, so negate angles: sector 0 starts at 3 o'clock
          // and IDs increase counterclockwise to match regionAngular.
          // Positive start/end with counterclockwise=true paints 315° of 8 slices.
          const start = -(a / angular) * Math.PI * 2;
          const end = -((a + 1) / angular) * Math.PI * 2;
          ctx.beginPath();
          ctx.arc(cx, cy, outer, start, end, true);
          ctx.arc(cx, cy, inner, end, start, false);
          ctx.closePath();
          const value = grid[r][a] || 0;
          ctx.fillStyle = value > 0 ? heatColor(value / maxValue) : EMPTY_CELL;
          ctx.fill();
        }
      }
      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, Math.PI * 2);
      ctx.strokeStyle = '#0f172a';
      ctx.stroke();
    } else {
      const pad = 24;
      const bounds = tankBounds(tank);
      const spanX = Math.max(bounds.maxX - bounds.minX, 1e-6);
      const spanY = Math.max(bounds.maxY - bounds.minY, 1e-6);
      const scale = Math.min((w - pad * 2) / spanX, (h - pad * 2) / spanY);
      const ox = w / 2 - ((bounds.minX + bounds.maxX) / 2) * scale;
      const oy = h / 2 + ((bounds.minY + bounds.maxY) / 2) * scale;
      const toCanvas = (x, y) => [ox + x * scale, oy - y * scale];
      const [tankX0, tankY0] = toCanvas(bounds.minX, bounds.maxY);
      ctx.save();
      ctx.beginPath();
      ctx.rect(tankX0, tankY0, spanX * scale, spanY * scale);
      ctx.clip();
      const xEdges = heat.xEdges;
      const yEdges = heat.yEdges;
      const hasEdges = Array.isArray(xEdges)
        && Array.isArray(yEdges)
        && xEdges.length === heat.cols + 1
        && yEdges.length === heat.rows + 1;
      for (let r = 0; r < heat.rows; r += 1) {
        for (let c = 0; c < heat.cols; c += 1) {
          const value = grid[r][c] || 0;
          ctx.fillStyle = value > 0 ? heatColor(value / maxValue) : EMPTY_CELL;
          if (hasEdges) {
            const [x0, y0] = toCanvas(xEdges[c], yEdges[r]);
            const [x1, y1] = toCanvas(xEdges[c + 1], yEdges[r + 1]);
            ctx.fillRect(
              Math.min(x0, x1),
              Math.min(y0, y1),
              Math.abs(x1 - x0),
              Math.abs(y1 - y0),
            );
          } else {
            const cellW = spanX * scale / heat.cols;
            const cellH = spanY * scale / heat.rows;
            ctx.fillRect(tankX0 + c * cellW, tankY0 + r * cellH, cellW, cellH);
          }
        }
      }
      ctx.restore();
      ctx.strokeStyle = '#0f172a';
      ctx.strokeRect(tankX0, tankY0, spanX * scale, spanY * scale);
    }
    drawColorbar(aggregated.maxFrames || 0, relative);
    if (legend) {
      const window = heatmapWindow();
      legend.textContent = `range ${window.startSec.toFixed(2)}–${window.endSec.toFixed(2)} s / `
        + `min ${aggregated.minFrames} frames / max ${aggregated.maxFrames} frames / `
        + `cells ${heat.rows}×${heat.cols}`;
    }
  };

  const tankBounds = (tank) => {
    if (tank.shape === 'CIRCLE') {
      const r = tank.radius || 1;
      return { minX: -r, maxX: r, minY: -r, maxY: r };
    }
    return {
      minX: Math.min(tank.left, tank.right),
      maxX: Math.max(tank.left, tank.right),
      minY: Math.min(tank.bottom, tank.top),
      maxY: Math.max(tank.bottom, tank.top),
    };
  };

  const drawTrajectory = () => {
    if (!payload || !trajectoryCanvas) return;
    const ctx = prepareCanvas(trajectoryCanvas, VIEW_SIZE, VIEW_SIZE);
    if (!ctx) return;
    const w = VIEW_SIZE;
    const h = VIEW_SIZE;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, w, h);
    const tank = payload.tank;
    const bounds = tankBounds(tank);
    const spanX = Math.max(bounds.maxX - bounds.minX, 1e-6);
    const spanY = Math.max(bounds.maxY - bounds.minY, 1e-6);
    const pad = 28;
    const scale = Math.min((w - pad * 2) / spanX, (h - pad * 2) / spanY) * zoom;
    const ox = w / 2 - ((bounds.minX + bounds.maxX) / 2) * scale;
    const oy = h / 2 + ((bounds.minY + bounds.maxY) / 2) * scale;
    const toCanvas = (x, y) => [ox + x * scale, oy - y * scale];

    ctx.strokeStyle = '#94a3b8';
    ctx.lineWidth = 1;
    if (tank.shape === 'CIRCLE') {
      const [cx, cy] = toCanvas(tank.centerX, tank.centerY);
      ctx.beginPath();
      ctx.arc(cx, cy, tank.radius * scale, 0, Math.PI * 2);
      ctx.stroke();
    } else {
      const [x0, y0] = toCanvas(bounds.minX, bounds.maxY);
      ctx.strokeRect(x0, y0, spanX * scale, spanY * scale);
    }

    const boundary = payload.eventBoundary;
    if (boundary && boundary.kind === 'hline' && tank.shape !== 'CIRCLE') {
      const [x0, y0] = toCanvas(bounds.minX, boundary.y);
      const [x1] = toCanvas(bounds.maxX, boundary.y);
      ctx.save();
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = '#0f766e';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y0);
      ctx.stroke();
      ctx.restore();
    } else if (boundary && boundary.kind === 'circle') {
      ctx.save();
      if (tank.shape !== 'CIRCLE') {
        const [x0, y0] = toCanvas(bounds.minX, bounds.maxY);
        ctx.beginPath();
        ctx.rect(x0, y0, spanX * scale, spanY * scale);
        ctx.clip();
      }
      const [cx, cy] = toCanvas(tank.centerX || 0, tank.centerY || 0);
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = '#0f766e';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(cx, cy, boundary.radius * scale, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    const useSmooth = Boolean(smoothToggle?.checked);
    const showEvents = Boolean(eventToggle?.checked);
    const stride = Math.max(1, Number(strideInput?.value) || 1);
    const window = trajectoryWindow();
    const windowed = payload.trajectory.points.filter((p) => (
      p.t != null && p.t >= window.startSec && p.t <= window.endSec
    ));
    // Event Marks only paint dots. Do not inject event frames into the thinned polyline.
    const pathPoints = windowed.filter((p, idx, arr) => {
      if (idx === 0 || idx === arr.length - 1 || (p.i % stride) === 0) return true;
      const prev = arr[idx - 1];
      const next = arr[idx + 1];
      if (p.seg != null && prev && prev.seg !== p.seg) return true;
      if (p.seg != null && next && next.seg !== p.seg) return true;
      return false;
    });

    ctx.beginPath();
    let started = false;
    let currentSeg = null;
    pathPoints.forEach((point) => {
      const x = useSmooth ? point.x : point.xRaw;
      const y = useSmooth ? point.y : point.yRaw;
      if (x == null || y == null) {
        started = false;
        currentSeg = null;
        return;
      }
      if (point.seg != null && point.seg !== currentSeg) {
        started = false;
        currentSeg = point.seg;
      }
      const [cx, cy] = toCanvas(x, y);
      if (!started) {
        ctx.moveTo(cx, cy);
        started = true;
      } else {
        ctx.lineTo(cx, cy);
      }
    });
    ctx.strokeStyle = '#1d4ed8';
    ctx.lineWidth = 1.4;
    ctx.stroke();

    const pointXY = (point) => {
      const x = useSmooth ? point.x : point.xRaw;
      const y = useSmooth ? point.y : point.yRaw;
      if (x == null || y == null) return null;
      return toCanvas(x, y);
    };
    const markCircle = (point, color, size) => {
      const canvasPoint = pointXY(point);
      if (!canvasPoint) return;
      const [cx, cy] = canvasPoint;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(cx, cy, size, 0, Math.PI * 2);
      ctx.fill();
    };
    const markTriangle = (point, color, size) => {
      const canvasPoint = pointXY(point);
      if (!canvasPoint) return;
      const [cx, cy] = canvasPoint;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.moveTo(cx, cy - size);
      ctx.lineTo(cx + size * 0.9, cy + size * 0.75);
      ctx.lineTo(cx - size * 0.9, cy + size * 0.75);
      ctx.closePath();
      ctx.fill();
    };
    const visibleStart = windowed[0];
    const visibleEnd = windowed[windowed.length - 1];
    if (visibleStart) markTriangle(visibleStart, '#16a34a', 7);
    if (visibleEnd) markTriangle(visibleEnd, '#dc2626', 7);
    if (showEvents) {
      windowed.forEach((point) => {
        if (point.event > 0) markCircle(point, '#f59e0b', 4);
        if (point.event < 0) markCircle(point, '#7c3aed', 4);
      });
    }
  };

  const redraw = () => {
    drawHeatmap();
    drawTrajectory();
  };

  const roundSec = (value) => Math.round(Number(value) * 100) / 100;

  const updateRangeFill = (fillEl, min, max, start, end) => {
    if (!fillEl) return;
    const span = Math.max(max - min, 1e-6);
    fillEl.style.left = `${((start - min) / span) * 100}%`;
    fillEl.style.width = `${((end - start) / span) * 100}%`;
  };

  const bindTimeRange = ({ startInput, endInput, startSlider, endSlider, fillEl, onChange }) => {
    const state = { min: 0, max: 0, start: 0, end: 0, lastMoved: 'end' };

    const render = (emit) => {
      if (startInput) startInput.value = String(roundSec(state.start));
      if (endInput) endInput.value = String(roundSec(state.end));
      if (startSlider) startSlider.value = String(state.start);
      if (endSlider) endSlider.value = String(state.end);
      if (startSlider) startSlider.style.zIndex = state.lastMoved === 'start' ? '2' : '1';
      if (endSlider) endSlider.style.zIndex = state.lastMoved === 'end' ? '2' : '1';
      updateRangeFill(fillEl, state.min, state.max, state.start, state.end);
      if (emit) onChange();
    };

    const clamp = (which) => {
      if (!Number.isFinite(state.start)) state.start = state.min;
      if (!Number.isFinite(state.end)) state.end = state.max;
      if (which === 'start' && state.start > state.end) state.start = state.end;
      if (which === 'end' && state.end < state.start) state.end = state.start;
      state.start = Math.min(Math.max(state.start, state.min), state.max);
      state.end = Math.min(Math.max(state.end, state.min), state.max);
    };

    const setFromSliders = (which) => {
      state.lastMoved = which;
      state.start = Number(startSlider?.value);
      state.end = Number(endSlider?.value);
      clamp(which);
      render(true);
    };

    const setFromInputs = (which) => {
      state.lastMoved = which;
      state.start = Number(startInput?.value);
      state.end = Number(endInput?.value);
      clamp(which);
      render(true);
    };

    startSlider?.addEventListener('input', () => setFromSliders('start'));
    endSlider?.addEventListener('input', () => setFromSliders('end'));
    startInput?.addEventListener('change', () => setFromInputs('start'));
    endInput?.addEventListener('change', () => setFromInputs('end'));

    return {
      reset(span) {
        state.min = Number(span?.startSec) || 0;
        state.max = Math.max(Number(span?.endSec) || 0, state.min);
        state.start = state.min;
        state.end = state.max;
        state.lastMoved = 'end';
        [startInput, endInput, startSlider, endSlider].forEach((el) => {
          if (!el) return;
          el.min = String(state.min);
          el.max = String(state.max);
          el.step = '0.01';
        });
        render(false);
      },
    };
  };

  const heatmapRange = bindTimeRange({
    startInput: heatmapStartInput,
    endInput: heatmapEndInput,
    startSlider: heatmapStartRange,
    endSlider: heatmapEndRange,
    fillEl: heatmapRangeFill,
    onChange: drawHeatmap,
  });
  const trajectoryRange = bindTimeRange({
    startInput: trajStartInput,
    endInput: trajEndInput,
    startSlider: trajStartRange,
    endSlider: trajEndRange,
    fillEl: trajRangeFill,
    onChange: drawTrajectory,
  });

  const clearPlots = () => {
    blankCanvas(heatmapCanvas, VIEW_SIZE, VIEW_SIZE, '#f8fafc');
    blankCanvas(colorbarCanvas, COLORBAR_WIDTH, VIEW_SIZE, '#ffffff');
    blankCanvas(trajectoryCanvas, VIEW_SIZE, VIEW_SIZE, '#ffffff');
    if (legend) legend.textContent = '';
  };

  const markActive = (url) => {
    document.querySelectorAll('.history-view').forEach((button) => {
      button.classList.toggle('is-active', button.dataset.vizUrl === url);
    });
  };

  let loadSeq = 0;
  const loadViz = (url, name, { scroll = false } = {}) => {
    if (!url) return;
    const seq = ++loadSeq;
    payload = null;
    clearPlots();
    if (subject) subject.textContent = 'Loading...';
    if (scroll) {
      const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      root.scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth', block: 'start' });
    }
    fetch(url)
      .then((response) => {
        if (!response.ok) throw new Error('viz missing');
        return response.json();
      })
      .then((data) => {
        if (seq !== loadSeq) return;
        payload = data;
        zoom = 1;
        root.dataset.vizUrl = url;
        if (name) root.dataset.outputName = name;
        markActive(url);
        if (subject) subject.textContent = name ? `Showing: ${name}` : 'Showing saved result';
        if (smoothToggle) {
          const enabled = Boolean(data.smoothingEnabled);
          smoothToggle.disabled = !enabled;
          smoothToggle.checked = enabled;
        }
        heatmapRange.reset(data.timeSpan);
        trajectoryRange.reset(data.timeSpan);
        redraw();
      })
      .catch(() => {
        if (seq !== loadSeq) return;
        payload = null;
        clearPlots();
        if (subject) subject.textContent = 'Visualization payload was not found.';
      });
  };

  relativeToggle?.addEventListener('change', drawHeatmap);
  eventToggle?.addEventListener('change', drawTrajectory);
  smoothToggle?.addEventListener('change', drawTrajectory);
  strideInput?.addEventListener('change', drawTrajectory);
  document.getElementById('traj-zoom-in')?.addEventListener('click', () => {
    zoom = Math.min(zoom * 1.25, 8);
    drawTrajectory();
  });
  document.getElementById('traj-zoom-out')?.addEventListener('click', () => {
    zoom = Math.max(zoom / 1.25, 0.4);
    drawTrajectory();
  });
  document.getElementById('traj-reset')?.addEventListener('click', () => {
    zoom = 1;
    drawTrajectory();
  });
  document.getElementById('heatmap-png')?.addEventListener('click', () => {
    if (heatmapCanvas && payload) downloadCanvas(heatmapCanvas, `${pngBase()}_heatmap.png`);
  });
  document.getElementById('traj-png')?.addEventListener('click', () => {
    if (trajectoryCanvas && payload) downloadCanvas(trajectoryCanvas, `${pngBase()}_trajectory.png`);
  });

  document.querySelectorAll('.history-view').forEach((button) => {
    button.addEventListener('click', () => {
      loadViz(button.dataset.vizUrl, button.dataset.outputName || '', { scroll: true });
    });
  });

  if (root.dataset.vizUrl) {
    loadViz(root.dataset.vizUrl, root.dataset.outputName || '');
  }
});
