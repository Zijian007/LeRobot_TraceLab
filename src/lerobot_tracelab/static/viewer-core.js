function poseSeriesKeys(data) {
    const keys = ['left', 'right'];
    if (Array.isArray(data.left_action) && Array.isArray(data.right_action)) keys.push('left_action', 'right_action');
    return keys;
}

const LOCAL_FRAME_LENGTH_M = 0.05;
const MIN_AXIS_SPAN_M = 0.3;
const MIN_BOX_ASPECT_RATIO = 0.5;

function localFrameSegments(point, axes) {
    if (!axes) return Array.from({ length: 3 }, () => ({ x: [], y: [], z: [] }));
    return axes.map(vector => Object.fromEntries(['x', 'y', 'z'].map((name, i) =>
        [name, [point[i], point[i] + LOCAL_FRAME_LENGTH_M * vector[i]]])));
}

// 轴/场景范围：包含原点与全部轨迹点，供坐标轴与相机取景共用。
function axisExtents(data) {
    const max = [0.1, 0.1, 0.1], min = [0, 0, 0];
    for (const key of poseSeriesKeys(data)) {
        for (const point of data[key] || []) {
            for (let axis = 0; axis < 3; axis++) {
                const value = point[axis];
                if (!Number.isFinite(value)) continue;
                max[axis] = Math.max(max[axis], value);
                min[axis] = Math.min(min[axis], value);
            }
        }
    }
    return {
        x0: Math.min(0, min[0]) * 1.05, x1: Math.max(0.1, max[0]) * 1.05,
        y0: Math.min(0, min[1]) * 1.05, y1: Math.max(0.1, max[1]) * 1.05,
        z0: Math.min(0, min[2]) * 1.05, z1: Math.max(0.1, max[2]) * 1.05,
    };
}

function hasLocalFrames(data) {
    return poseSeriesKeys(data).some(key => data[`${key}_axes`]?.some(Boolean));
}

function sceneBounds(data) {
    const e = axisExtents(data);
    const pad = hasLocalFrames(data) ? LOCAL_FRAME_LENGTH_M : 0;
    const ranges = {
        x: [e.x0 - pad, e.x1 + pad],
        y: [e.y0 - pad, e.y1 + pad],
        z: [e.z0 - pad, e.z1 + pad],
    };
    const spans = ['x', 'y', 'z'].map(axis => ranges[axis][1] - ranges[axis][0]);
    const minSpan = Math.max(MIN_AXIS_SPAN_M, Math.max(...spans) * MIN_BOX_ASPECT_RATIO);
    for (const axis of ['x', 'y', 'z']) {
        const [lo, hi] = ranges[axis];
        const span = hi - lo;
        if (span < minSpan) {
            const center = (lo + hi) / 2;
            ranges[axis] = [center - minSpan / 2, center + minSpan / 2];
        }
    }
    return ranges;
}

function trajectoryCentroid(data) {
    let n = 0, sum = [0, 0, 0];
    for (const key of poseSeriesKeys(data)) {
        const arm = key.startsWith('right') ? 'right' : 'left';
        if (data.single_arm && arm === 'right') continue;
        for (const point of data[key] || []) {
            if (!point.every(Number.isFinite)) continue;
            sum[0] += point[0]; sum[1] += point[1]; sum[2] += point[2];
            n += 1;
        }
    }
    return n ? sum.map(value => value / n) : [0, 0, 0];
}

// Plotly 相机坐标是包围盒归一化域：盒子中心为 (0,0,0)，与数据原点无关。
function dataToCameraCenter(point, bounds) {
    const center = {};
    for (const axis of ['x', 'y', 'z']) {
        const lo = bounds[axis][0], hi = bounds[axis][1], span = Math.max(1e-6, hi - lo);
        const index = axis === 'x' ? 0 : axis === 'y' ? 1 : 2;
        center[axis] = 2 * (point[index] - (lo + hi) / 2) / span;
    }
    return center;
}

function hasArmMotion(points) {
    const first = points?.find(point => point.every(Number.isFinite));
    if (!first) return false;
    return points.some(point => point.every(Number.isFinite)
        && Math.hypot(point[0] - first[0], point[1] - first[1], point[2] - first[2]) > 1e-4);
}

function leftRightDelta(data) {
    if (data.single_arm || !data.left.length || data.left.length !== data.right.length) return null;
    if (!hasArmMotion(data.left) || !hasArmMotion(data.right)) return null;
    const delta = [0, 0, 0];
    let widest = [0, 0, 0], widestLength = 0;
    for (let i = 0; i < data.left.length; i++) {
        const difference = data.right[i].map((v, axis) => v - data.left[i][axis]);
        for (let axis = 0; axis < 3; axis++) delta[axis] += difference[axis] / data.left.length;
        const length = Math.hypot(difference[0], difference[1]);
        if (length > widestLength) { widestLength = length; widest = difference; }
    }
    const epsilon = Math.max(1e-9, widestLength * 1e-6);
    let horizontal = Math.hypot(delta[0], delta[1]);
    if (horizontal <= epsilon && widestLength > epsilon) {
        delta.splice(0, 3, ...widest);
        horizontal = widestLength;
    }
    return horizontal <= epsilon ? null : { delta, horizontal };
}

// 相机绕轨迹中心转，略拉远以便同时看到原点轴；保持 Z-up。
function trajectoryInitialCamera(data, bounds = sceneBounds(data)) {
    const center = dataToCameraCenter(trajectoryCentroid(data), bounds);
    const lr = leftRightDelta(data);
    const distance = 2.2;
    if (!lr) {
        return { eye: { x: center.x + distance * .72, y: center.y + distance * .72, z: center.z + distance * .55 }, up: { x: 0, y: 0, z: 1 }, center };
    }
    return {
        eye: {
            x: center.x + distance * lr.delta[1] / lr.horizontal,
            y: center.y - distance * lr.delta[0] / lr.horizontal,
            z: center.z + distance * .42,
        },
        up: { x: 0, y: 0, z: 1 },
        center,
    };
}

function presetCamera(name, data, bounds = sceneBounds(data)) {
    const center = dataToCameraCenter(trajectoryCentroid(data), bounds);
    const dist = 2.35;
    if (name === 'top') return { eye: { x: center.x, y: center.y, z: center.z + dist }, up: { x: 0, y: 1, z: 0 }, center };
    if (name === 'front') return { eye: { x: center.x, y: center.y - dist, z: center.z + .35 }, up: { x: 0, y: 0, z: 1 }, center };
    if (name === 'side') return { eye: { x: center.x + dist, y: center.y, z: center.z + .35 }, up: { x: 0, y: 0, z: 1 }, center };
    return trajectoryInitialCamera(data, bounds);
}

// 服务器版与公开版共用的显示与交互；数据读取由各自入口提供。
window.createTrajectoryViewer = function () {
const $ = id => document.getElementById(id);
const video = $('video'), scrub = $('scrub');
const videoGrid = $('video-grid'), videoSecondary = $('video-secondary'), videoLabelPrimary = $('video-label-primary');
const playBtn = $('play-toggle'), prevBtn = $('prev-frame'), nextBtn = $('next-frame'), loopBtn = $('loop-toggle'), fullscreenBtn = $('video-fullscreen');
// base：主轨迹 traces 下标；actionBase：Both 叠画时 action 轨迹下标（右 6–8，左 9–11）。
const ARMS = {
    right: { name: '右臂', color: '#91b7f4', dimColor: '#4c658a', light: '#c8defd', base: 0, actionBase: 6, actionColor: '#5eead4', actionDimColor: '#2d7269' },
    left: { name: '左臂', color: '#f0a673', dimColor: '#865b3f', light: '#ffd2ad', base: 3, actionBase: 9, actionColor: '#5eead4', actionDimColor: '#2d7269' },
};
const PLOT_CONFIG = {
    responsive: true, displaylogo: false, displayModeBar: false, scrollZoom: true,
};
let d = null, cache = {}, ready = false, generation = 0, controller = null;
let work = Promise.resolve(), pendingFrame = null, rendering = false, lastFrame = -1, clock = null, armView = 'both';
let rotating = false; // 拖动相机时暂停轨迹 restyle，避免抢 WebGL。
let homeCamera = null, bounds = null, dragMode = 'turntable';
let localFrames = [], showLocalFrames = true;
let secondaryVideos = []; // 副相机 <video>，跟随主视频时间。
let loopEnabled = false, pendingSeekTime = null, frameClockId = null, frameClockLastMs = 0, virtualTime = 0;

let mediaRelease = null, hasVideo = false;
// 仅使用大于 0 的有限速度；首帧和全静止序列没有有效统计值。
function speedStats(values) {
    const a = values.filter(v => Number.isFinite(v) && v > 0).sort((x, y) => x - y);
    const mid = Math.floor(a.length / 2);
    return a.length ? { mean: a.reduce((s, v) => s + v, 0) / a.length, median: a.length % 2 ? a[mid] : (a[mid - 1] + a[mid]) / 2 } : { mean: null, median: null };
}

// 统一消息出口，保留原页面的单行状态位置。
function message(text, error = false) {
    $('status').textContent = text;
    $('status').title = text;
    $('status').className = error ? 'error' : '';
}

function isPlaying() {
    return hasVideo ? (!video.paused && !video.ended) : frameClockId !== null;
}

function syncPlayUi() {
    if (!playBtn) return;
    const playing = ready && isPlaying();
    playBtn.textContent = playing ? '❚❚' : '▶';
    playBtn.setAttribute('aria-label', playing ? '暂停' : '播放');
    playBtn.classList.toggle('active', playing);
}

function stopFrameClock() {
    if (frameClockId === null) return;
    if (typeof cancelAnimationFrame === 'function') cancelAnimationFrame(frameClockId);
    frameClockId = null;
    syncPlayUi();
}

function startFrameClock() {
    if (!ready || !d || hasVideo || d.frames <= 1) return;
    stopFrameClock();
    const id = generation;
    const maxTime = (d.frames - 1) / d.fps;
    if (virtualTime >= maxTime - 1e-4) virtualTime = 0;
    frameClockLastMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const step = now => {
        if (!ready || id !== generation || frameClockId === null) return;
        const t = typeof now === 'number' ? now : Date.now();
        const dt = Math.min(0.1, Math.max(0, (t - frameClockLastMs) / 1000));
        frameClockLastMs = t;
        const rate = Number($('rateSelect')?.value) || 1;
        virtualTime += dt * rate;
        if (virtualTime >= maxTime) {
            if (loopEnabled) {
                virtualTime = virtualTime % Math.max(maxTime, 1e-3);
            } else {
                virtualTime = maxTime;
                render(d.frames - 1);
                stopFrameClock();
                return;
            }
        }
        render(currentFrame(virtualTime));
        frameClockId = requestAnimationFrame(step);
    };
    if (typeof requestAnimationFrame === 'function') {
        frameClockId = requestAnimationFrame(step);
        syncPlayUi();
    }
}

// 只在图表和视频都准备好时开放控制。
function enable(value) {
    ready = value;
    video.controls = false;
    for (const el of [scrub, $('rateSelect'), $('local-frames'), playBtn, prevBtn, nextBtn, loopBtn, fullscreenBtn, ...document.querySelectorAll('[data-arm], [data-camera], [data-dragmode]')]) {
        if (!el) continue;
        const blocked = (el.id === 'local-frames' && !localFrames.length)
            || (el === fullscreenBtn && !hasVideo);
        el.disabled = !value || blocked;
    }
    syncPlayUi();
}

// Plotly 更新串行执行，换数据后旧任务自动失效。
function schedule(task, id = generation) {
    const result = work.then(() => id === generation ? task() : undefined);
    work = result.catch(error => { if (id === generation) { enable(false); video.pause(); message(error.message, true); } });
    return result;
}

// 等待任意 video 元素的 metadata，切换文件会取消旧等待。
function loadVideoElement(el, url, signal, label = '视频') {
    return new Promise((resolve, reject) => {
        const finish = error => {
            clearTimeout(timer);
            el.removeEventListener('loadedmetadata', loaded);
            el.removeEventListener('error', failed);
            signal.removeEventListener('abort', aborted);
            error ? reject(error) : resolve();
        };
        const loaded = () => finish();
        const failed = () => finish(new Error(`${label}无法加载或编码不受支持`));
        const aborted = () => finish(new DOMException('加载已取消', 'AbortError'));
        const timer = setTimeout(() => finish(new Error(`${label}加载超时`)), 30000);
        el.addEventListener('loadedmetadata', loaded);
        el.addEventListener('error', failed);
        signal.addEventListener('abort', aborted, { once: true });
        if (signal.aborted) { aborted(); return; }
        el.src = url;
        el.load();
    });
}

function clearSecondaryVideos(resetPrimary = true) {
    for (const el of secondaryVideos) {
        el.pause();
        el.removeAttribute('src');
        el.load();
    }
    secondaryVideos = [];
    if (videoSecondary) videoSecondary.replaceChildren();
    if (videoGrid) videoGrid.dataset.count = '1';
    if (resetPrimary && videoLabelPrimary) videoLabelPrimary.textContent = 'camera';
}

function syncSecondaryVideos(time = video.currentTime, force = false) {
    if (!secondaryVideos.length || !Number.isFinite(time)) return;
    const baseRate = Number($('rateSelect')?.value) || video.playbackRate || 1;
    const slack = d ? Math.max(1 / d.fps, 0.04) : 0.04;
    const activePlay = !force && ready && hasVideo && !video.paused && !video.ended;
    for (const el of secondaryVideos) {
        if (!Number.isFinite(el.duration) || el.seeking) continue;
        const drift = time - el.currentTime;
        const absDrift = Math.abs(drift);
        if (!activePlay) {
            if (Math.abs((el.playbackRate || 1) - baseRate) > 0.005) el.playbackRate = baseRate;
            if (absDrift > slack) {
                try { el.currentTime = Math.min(Math.max(0, time), Math.max(0, el.duration - 1e-3)); } catch {}
            }
            continue;
        }
        if (absDrift > 0.45) {
            if (Math.abs((el.playbackRate || 1) - baseRate) > 0.005) el.playbackRate = baseRate;
            try { el.currentTime = Math.min(Math.max(0, time), Math.max(0, el.duration - 1e-3)); } catch {}
        } else if (absDrift > 0.06) {
            const targetRate = baseRate * (drift > 0 ? 1.08 : 0.92);
            if (Math.abs((el.playbackRate || 1) - targetRate) > 0.005) el.playbackRate = targetRate;
        } else if (Math.abs((el.playbackRate || 1) - baseRate) > 0.005) {
            el.playbackRate = baseRate;
        }
        if (el.paused && !el.ended) el.play?.().catch?.(() => {});
    }
}

async function playSecondaryVideos() {
    for (const el of secondaryVideos) {
        try { el.muted = true; await el.play(); } catch {}
    }
}

function pauseSecondaryVideos() {
    for (const el of secondaryVideos) el.pause();
}

async function mountVideos(candidate, signal) {
    const list = Array.isArray(candidate.videos) && candidate.videos.length
        ? candidate.videos
        : candidate.video_url ? [{ key: 'video', label: 'camera', url: candidate.video_url }] : [];
    hasVideo = Boolean(list.length);
    video.hidden = !hasVideo;
    if (videoLabelPrimary && !hasVideo) videoLabelPrimary.textContent = '本集无相机视频';
    if (!hasVideo) {
        if (videoGrid) videoGrid.dataset.count = '1';
        return;
    }
    const primary = list[0];
    if (videoLabelPrimary) videoLabelPrimary.textContent = primary.label || primary.key || 'camera';
    await loadVideoElement(video, primary.url, signal, primary.label || '主相机');
    if (signal.aborted) throw new DOMException('加载已取消', 'AbortError');
    if (!Number.isFinite(video.duration) || Math.abs(video.duration - candidate.duration) > Math.max(.02, .5 / candidate.fps)) {
        throw new Error('主相机时长与轨迹不一致，无法同步播放');
    }
    const warnings = Array.isArray(candidate.warnings) ? candidate.warnings : (candidate.warnings = []);
    clearSecondaryVideos(false);
    const secondaries = list.slice(1);
    if (videoGrid) videoGrid.dataset.count = String(1 + secondaries.length);
    for (const item of secondaries) {
        const cell = document.createElement('div');
        cell.className = 'video-cell';
        const label = document.createElement('span');
        label.className = 'video-label';
        label.textContent = item.label || item.key || 'camera';
        const el = document.createElement('video');
        el.preload = 'metadata';
        el.muted = true;
        el.loop = loopEnabled;
        el.playsInline = true;
        el.setAttribute('playsinline', '');
        el.addEventListener('click', () => { if (ready && hasVideo) togglePlay(); });
        cell.append(label, el);
        videoSecondary.append(cell);
        try {
            await loadVideoElement(el, item.url, signal, label.textContent);
            if (signal.aborted) throw new DOMException('加载已取消', 'AbortError');
            if (!Number.isFinite(el.duration) || Math.abs(el.duration - candidate.duration) > Math.max(.02, .5 / candidate.fps)) {
                warnings.push(`${label.textContent} 时长与轨迹不一致，已跳过`);
                cell.remove();
                continue;
            }
            secondaryVideos.push(el);
        } catch (error) {
            if (error.name === 'AbortError') throw error;
            warnings.push(`${label.textContent} 加载失败，已跳过`);
            cell.remove();
        }
    }
    if (videoGrid) videoGrid.dataset.count = String(1 + secondaryVideos.length);
}

// 两种数据源进入同一加载流程；取消旧加载并统一释放本地视频 URL。
async function load(provider) {
    const id = ++generation, rate = Number($('rateSelect').value);
    controller?.abort();
    const request = controller = new AbortController();
    enable(false); video.pause(); pauseSecondaryVideos(); stopClock(); stopFrameClock(); pendingFrame = null; pendingSeekTime = null;
    video.removeAttribute('src'); video.load();
    clearSecondaryVideos();
    if (mediaRelease) { mediaRelease(); mediaRelease = null; }
    message('加载中…');
    const timer = setTimeout(() => request.abort(), 60000);
    let candidate;
    try {
        candidate = await provider(request.signal);
        if (id !== generation || request.signal.aborted) throw new DOMException('加载已取消', 'AbortError');
        mediaRelease = candidate.release || null;
        await mountVideos(candidate, request.signal);
        if (id !== generation) return;
        await schedule(async () => { d = candidate; prepare(); await draw(); }, id);
        if (id !== generation) return;
        lastFrame = -1; virtualTime = 0; scrub.max = Math.max(0, d.frames - 1); scrub.value = 0;
        video.playbackRate = rate;
        video.loop = loopEnabled;
        for (const el of secondaryVideos) {
            el.playbackRate = rate;
            el.loop = loopEnabled;
        }
        $('rateSelect').value = String(rate);
        if ($('plot-empty')) $('plot-empty').hidden = true;
        if ($('total-time')) $('total-time').textContent = `${(Math.max(0, d.frames - 1) / d.fps).toFixed(3)} s`;
        enable(true);
        $('fps').textContent = `${d.fps} Hz`;
        syncSecondaryVideos(0, true);
        render(0);
        const camHint = secondaryVideos.length ? ` · ${1 + secondaryVideos.length} 路相机` : '';
        const taskHint = d.task ? ` · ${d.task}` : '';
        message(`episode ${d.episode} 已加载${camHint}${taskHint}${d.warnings.length ? ' · ' + d.warnings.join('；') : ''}`);
    } catch (error) {
        if (id === generation) {
            enable(false);
            showTaskPrompt('');
            if ($('plot-empty')) $('plot-empty').hidden = false;
            video.removeAttribute('src'); video.load();
            clearSecondaryVideos();
            if (mediaRelease) { mediaRelease(); mediaRelease = null; }
            message(error.name === 'AbortError' ? '加载超时，请重试' : error.message, true);
        } else candidate?.release?.();
    } finally { clearTimeout(timer); }
}
function showTaskPrompt(task) {
    const bar = $('task-bar'), prompt = $('task-prompt');
    if (!bar || !prompt) return;
    const text = typeof task === 'string' ? task.trim() : '';
    prompt.textContent = text;
    bar.hidden = !text;
}

function axisTraces(data, bounds = sceneBounds(data)) {
    const e = axisExtents(data);
    const pad = hasLocalFrames(data) ? LOCAL_FRAME_LENGTH_M : 0;
    const maxSpan = Math.max(...['x', 'y', 'z'].map(axis => bounds[axis][1] - bounds[axis][0]));
    const minPositive = Math.max(0.15, maxSpan * 0.25);
    const positiveEnd = (axis, rawMax) => Math.max(rawMax, Math.min(bounds[axis][1] - pad, minPositive));
    const line = (x, y, z, color, label) => ({
        type: 'scatter3d', mode: 'lines+text', x, y, z,
        text: x.map((_, i) => i === x.length - 1 ? label : ''),
        textposition: 'top center',
        textfont: { size: 16, color, family: 'system-ui,sans-serif' },
        line: { color, width: 10 }, hoverinfo: 'skip', showlegend: false,
    });
    return [
        line([e.x0, 0, positiveEnd('x', e.x1)], [0, 0, 0], [0, 0, 0], '#f26d6d', 'X'),
        line([0, 0, 0], [e.y0, 0, positiveEnd('y', e.y1)], [0, 0, 0], '#52d68a', 'Y'),
        line([0, 0, 0], [0, 0, 0], [e.z0, 0, positiveEnd('z', e.z1)], '#5aa9f5', 'Z'),
        {
            type: 'scatter3d', mode: 'markers+text', x: [0], y: [0], z: [0],
            text: ['O'], textposition: 'bottom center',
            textfont: { size: 14, color: '#cfe0dc' },
            marker: { color: '#e1e9e8', size: 6, line: { color: '#101719', width: 1.5 } },
            hovertemplate: 'origin (0, 0, 0)<extra></extra>', showlegend: false,
        },
    ];
}

function axisLayout(bounds) {
    const axis = (title, range) => ({
        title: { text: title, font: { color: '#9cb5b0', size: 11 } },
        tickfont: { color: '#7a938f', size: 10 },
        range: range.slice(), autorange: false,
        zeroline: true, zerolinewidth: 2, zerolinecolor: '#4c666b',
        gridcolor: '#253539', showbackground: true, backgroundcolor: '#172326',
        showspikes: false,
    });
    return {
        xaxis: axis('X (m)', bounds.x),
        yaxis: axis('Y (m)', bounds.y),
        zaxis: axis('Z (m)', bounds.z),
    };
}

function armSeriesCache(points, speeds, grips) {
    return {
        x: points.map(p => p[0]), y: points.map(p => p[1]), z: points.map(p => p[2]),
        speeds, grips, stats: speedStats(speeds),
        frames: Array.from({ length: d.frames }, (_, i) => i),
        custom: speeds.map((v, i) => [i, d.source_frames?.[i] ?? i, i / d.fps, v == null ? '—' : v.toFixed(4)]),
        gripCustom: grips
            ? grips.map((v, i) => [i, d.source_frames?.[i] ?? i, i / d.fps, Number.isFinite(v) ? v.toFixed(4) : '—'])
            : null,
    };
}

function hasActionOverlay() {
    return Array.isArray(d?.left_action) && Array.isArray(d?.right_action)
        && d.left_action.length === d.frames && d.right_action.length === d.frames;
}

// 完整坐标和 hover 信息只计算一次，播放时复用。
function prepare() {
    cache = {};
    bounds = sceneBounds(d);
    homeCamera = trajectoryInitialCamera(d, bounds);
    showTaskPrompt(d.task);
    document.querySelector('.plot-toolbar > b').textContent = d.point_label || 'EE';
    const frameLabel = d.frame_label || '局部';
    if ($('local-frames')) {
        $('local-frames').textContent = `${frameLabel}坐标轴`;
        $('local-frames').title = `当前帧${frameLabel === '局部' ? '末端' : frameLabel}坐标轴：X 红、Y 绿、Z 蓝，各长 5 cm`;
    }
    const single = Boolean(d.single_arm);
    if (single && armView === 'right') armView = 'left';
    for (const id of ['right-x','right-y','right-z','right-v']) $(id).style.display = single ? 'none' : '';
    if ($('right-readout')) $('right-readout').hidden = single;
    if ($('legend-right')) $('legend-right').hidden = single;
    if ($('timeline-legend-right')) $('timeline-legend-right').hidden = single;
    if ($('timeline-legend-both')) $('timeline-legend-both').hidden = single;
    if ($('pose-readout-bar')) $('pose-readout-bar').classList.toggle('single-arm', single);
    document.querySelectorAll('[data-arm="right"]').forEach(el => el.style.display = single ? 'none' : '');
    const overlay = hasActionOverlay();
    if ($('legend-action')) $('legend-action').hidden = !overlay;
    const primarySourceLabel = overlay ? 'State' : (d.pose_source === 'action' ? 'Action' : d.pose_source === 'state' ? 'State' : '');
    if ($('legend-left-label')) $('legend-left-label').textContent = primarySourceLabel ? `左臂 ${primarySourceLabel}` : '左臂';
    if ($('legend-right-label')) $('legend-right-label').textContent = primarySourceLabel ? `右臂 ${primarySourceLabel}` : '右臂';
    for (const arm of Object.keys(ARMS)) {
        const grips = Array.isArray(d[`${arm}_grip`]) ? d[`${arm}_grip`] : null;
        cache[arm] = armSeriesCache(d[arm], d[`${arm}_speed`], grips);
        if (overlay) {
            const actionGrips = Array.isArray(d[`${arm}_action_grip`]) ? d[`${arm}_action_grip`] : null;
            cache[arm].action = armSeriesCache(d[`${arm}_action`], d[`${arm}_action_speed`], actionGrips);
        }
    }
    const colors = cache.left.frames.map(i => {
        const l = cache.left.speeds[i] > Math.max((cache.left.stats.median || 0) * .35, 1e-4);
        const r = !single && cache.right.speeds[i] > Math.max((cache.right.stats.median || 0) * .35, 1e-4);
        return l && r ? '#b689c7' : l ? '#e39a6c' : r ? '#7caee8' : '#243337';
    });
    const stops = []; let start = 0;
    for (let i = 1; i <= colors.length; i++) if (i === colors.length || colors[i] !== colors[start]) {
        stops.push(`${colors[start]} ${100 * start / colors.length}% ${100 * i / colors.length}%`); start = i;
    }
    $('timeline-track').style.background = `linear-gradient(90deg, ${stops.join(',')})`;
}

// 完整路径只用线，减少拖动时 hover 抢事件；当前点保留 marker 便于点选。
function traces(arm) {
    const a = ARMS[arm], c = cache[arm];
    const hovertemplate = `frame %{customdata[0]} · source %{customdata[1]}<br>t=%{customdata[2]:.3f} s<br>x=%{x:.4f} m · y=%{y:.4f} m · z=%{z:.4f} m<br>v=%{customdata[3]} m/s<extra>${a.name}</extra>`;
    return [
        { type: 'scatter3d', mode: 'lines', hoverinfo: 'skip', showlegend: false, x: c.x, y: c.y, z: c.z, name: `${a.name}完整`, opacity: .3, line: { color: a.color, width: 4 } },
        { type: 'scatter3d', mode: 'lines', hovertemplate, showlegend: false, x: c.x.slice(0, 1), y: c.y.slice(0, 1), z: c.z.slice(0, 1), customdata: c.custom.slice(0, 1), name: `${a.name}已播放`, line: { color: a.color, width: 7 } },
        { type: 'scatter3d', mode: 'markers', hovertemplate, showlegend: false, x: [c.x[0]], y: [c.y[0]], z: [c.z[0]], customdata: [c.custom[0]], name: `${a.name}当前`, marker: { color: a.light, size: 8, line: { color: '#fff', width: 1 } } },
    ];
}

function actionTraces(arm) {
    const a = ARMS[arm], c = cache[arm].action;
    if (!c) return [];
    const hovertemplate = `frame %{customdata[0]} · source %{customdata[1]}<br>t=%{customdata[2]:.3f} s<br>x=%{x:.4f} m · y=%{y:.4f} m · z=%{z:.4f} m<br>v=%{customdata[3]} m/s<extra>${a.name} action</extra>`;
    return [
        { type: 'scatter3d', mode: 'lines', hoverinfo: 'skip', showlegend: false, x: c.x, y: c.y, z: c.z, name: `${a.name} action`, opacity: .45, line: { color: a.actionColor, width: 3, dash: 'dash' } },
        { type: 'scatter3d', mode: 'lines', hovertemplate, showlegend: false, x: c.x.slice(0, 1), y: c.y.slice(0, 1), z: c.z.slice(0, 1), customdata: c.custom.slice(0, 1), name: `${a.name} action已播放`, line: { color: a.actionColor, width: 5, dash: 'dash' } },
        { type: 'scatter3d', mode: 'markers', hovertemplate, showlegend: false, x: [c.x[0]], y: [c.y[0]], z: [c.z[0]], customdata: [c.custom[0]], name: `${a.name} action当前`, marker: { color: a.actionColor, size: 6, symbol: 'diamond', line: { color: '#fff', width: 1 } } },
    ];
}

function localFrameTraces(startIndex) {
    localFrames = [];
    const result = [];
    const frameLabel = d.frame_label || '局部';
    for (const arm of Object.keys(ARMS)) {
        for (const action of [false, true]) {
            if (action && !hasActionOverlay()) continue;
            const key = action ? `${arm}_action` : arm;
            const axes = d[`${key}_axes`];
            if (!Array.isArray(axes) || !axes.some(Boolean)) continue;
            const index = startIndex + result.length;
            localFrames.push({ arm, points: d[key], axes, indices: [index, index + 1, index + 2] });
            const label = `${ARMS[arm].name} ${action ? 'action' : d.pose_source === 'action' ? 'action' : 'state'}`;
            const segments = localFrameSegments(d[key][0], axes[0]);
            for (const [axis, color] of ['#f26d6d', '#52d68a', '#5aa9f5'].entries()) {
                result.push({
                    type: 'scatter3d', mode: 'lines+text', ...segments[axis],
                    text: ['', 'XYZ'[axis]], textposition: 'top center',
                    textfont: { color, size: 11 },
                    name: `${label} ${frameLabel} ${'XYZ'[axis]}`, showlegend: false,
                    line: { color, width: 5, dash: action ? 'dash' : 'solid' },
                    hovertemplate: `${label} ${frameLabel} ${'XYZ'[axis]} · 5 cm<extra></extra>`,
                });
            }
        }
    }
    return result;
}

// 鼠标操作只更新了 WebGL 相机时，将事件快照同步给下一次 restyle 使用的布局。
function rememberCamera(event) {
    const camera = event['scene.camera'];
    if (camera && $('plot').layout?.scene) $('plot').layout.scene.camera = structuredClone(camera);
}

async function setCamera(camera) {
    const plot = $('plot');
    if (!plot?.layout?.scene) return;
    plot.layout.scene.camera = structuredClone(camera);
    await Plotly.relayout(plot, { 'scene.camera': camera });
}

function setCameraPresetButtons(name) {
    for (const button of document.querySelectorAll('[data-camera]')) {
        button.classList.toggle('active', button.dataset.camera === name);
    }
}

async function applyCameraPreset(name) {
    if (!ready || !d) return;
    const camera = name === 'home' ? (homeCamera || trajectoryInitialCamera(d, bounds)) : presetCamera(name, d, bounds || sceneBounds(d));
    homeCamera = homeCamera || trajectoryInitialCamera(d, bounds || sceneBounds(d));
    setCameraPresetButtons(name);
    await setCamera(camera);
}

async function setDragMode(mode) {
    dragMode = mode === 'orbit' ? 'orbit' : 'turntable';
    for (const button of document.querySelectorAll('[data-dragmode]')) button.classList.toggle('active', button.dataset.dragmode === dragMode);
    if ($('plot')?.layout?.scene) await Plotly.relayout('plot', { 'scene.dragmode': dragMode });
}

// 数据加载时初始化，重载只绑定一份相机和点选监听器。
async function draw() {
    const plot = $('plot');
    bounds = bounds || sceneBounds(d);
    homeCamera = trajectoryInitialCamera(d, bounds);
    const camera = homeCamera;
    plot.removeAllListeners?.('plotly_click');
    plot.removeAllListeners?.('plotly_doubleclick');
    plot.removeListener?.('plotly_relayouting', rememberCamera);
    plot.removeListener?.('plotly_relayout', rememberCamera);
    const plotTraces = [...Object.keys(ARMS).flatMap(traces)];
    if (hasActionOverlay()) plotTraces.push(...Object.keys(ARMS).flatMap(actionTraces));
    plotTraces.push(...axisTraces(d, bounds));
    plotTraces.push(...localFrameTraces(plotTraces.length));
    await Plotly.react(plot, plotTraces, {
        uirevision: `ee-trajectory-${generation}`, paper_bgcolor: '#131e21', font: { color: '#cfe0dc' },
        margin: { l: 0, r: 0, t: 0, b: 0 }, hovermode: 'closest',
        scene: {
            aspectmode: 'data', dragmode: dragMode, camera,
            ...axisLayout(bounds),
        },
    }, PLOT_CONFIG);
    plot.on('plotly_click', clicked);
    plot.on('plotly_doubleclick', () => { if (homeCamera) { setCameraPresetButtons('home'); setCamera(homeCamera); } });
    // 拖动过程中也同步，播放与旋转同时发生时不会使用上一次松手的视角。
    plot.on('plotly_relayouting', rememberCamera);
    plot.on('plotly_relayout', rememberCamera);
    setCameraPresetButtons('home');
    for (const button of document.querySelectorAll('[data-dragmode]')) button.classList.toggle('active', button.dataset.dragmode === dragMode);
    const sideChartLayout = (titleText, yaxis, uirevision) => ({
        margin: { l: 38, r: 8, t: 10, b: 20 }, autosize: true, paper_bgcolor: '#141e21', plot_bgcolor: '#141e21',
        font: { color: '#869e9a', size: 9 },
        legend: {
            orientation: 'h', x: 0, y: 1.02, xanchor: 'left', yanchor: 'bottom', font: { size: 9, color: '#9cb5b0' },
            title: { text: `${titleText}  `, side: 'left', font: { size: 11, color: '#c4d8d2' } },
        },
        xaxis: { range: [0, Math.max(1, d.frames - 1)], gridcolor: '#223034', zerolinecolor: '#314549' },
        yaxis,
        uirevision,
    });
    for (const arm of Object.keys(ARMS)) {
        const a = ARMS[arm], c = cache[arm], chart = $(`speed-chart-${arm}`), gripChart = $(`grip-chart-${arm}`);
        const primaryLabel = c.action ? 'State' : (d.pose_source === 'action' ? 'Action' : 'State');
        const primaryDimColor = c.action ? a.dimColor : '#4b6064';
        const series = [
            { x: c.frames, y: c.speeds, customdata: c.custom, mode: 'lines', name: primaryLabel, line: { color: primaryDimColor, width: 1.4 } },
            { x: [0], y: [null], customdata: [c.custom[0]], mode: 'lines', name: `${primaryLabel}已播放`, line: { color: a.color, width: 2.2 } },
        ];
        if (c.action) {
            series.push(
                { x: c.action.frames, y: c.action.speeds, customdata: c.action.custom, mode: 'lines', name: 'Action', line: { color: a.actionDimColor, width: 1.4, dash: 'dot' } },
                { x: [0], y: [null], customdata: [c.action.custom[0]], mode: 'lines', name: 'Action已播放', line: { color: a.actionColor, width: 2.2, dash: 'dash' } },
            );
        }
        for (const [key, label, dash] of [['median', '中位数', 'dash'], ['mean', '平均数', 'dot']]) if (c.stats[key] !== null) {
            series.push({ x: [0, Math.max(1, d.frames - 1)], y: [c.stats[key], c.stats[key]], mode: 'lines', name: label, line: { color: a.light, width: 1.4, dash }, hovertemplate: `${label}（非零）%{y:.4f} m/s<extra></extra>` });
        }
        chart.removeAllListeners?.('plotly_click');
        await Plotly.react(chart, series, sideChartLayout(
            `${a.name}速度`,
            { title: { text: 'm/s' }, gridcolor: '#223034', zerolinecolor: '#314549' },
            `${generation}-${arm}`,
        ), { responsive: true, displaylogo: false, displayModeBar: false });
        chart.on('plotly_click', clicked);
        gripChart.removeAllListeners?.('plotly_click');
        if (c.grips && c.gripCustom) {
            gripChart.hidden = false;
            const gripHover = `frame %{customdata[0]} · source %{customdata[1]}<br>t=%{customdata[2]:.3f} s<br>close_01=%{customdata[3]}<extra>${a.name} ${primaryLabel} 夹爪</extra>`;
            const gripSeries = [
                { x: c.frames, y: c.grips, customdata: c.gripCustom, mode: 'lines', name: primaryLabel, line: { color: primaryDimColor, width: 1.4 }, hovertemplate: gripHover },
                { x: [0], y: [c.grips[0]], customdata: [c.gripCustom[0]], mode: 'lines', name: `${primaryLabel}已播放`, line: { color: a.color, width: 2.2 }, hovertemplate: gripHover },
            ];
            if (c.action?.grips && c.action.gripCustom) {
                const actionHover = `frame %{customdata[0]} · source %{customdata[1]}<br>t=%{customdata[2]:.3f} s<br>close_01=%{customdata[3]}<extra>${a.name} Action 夹爪</extra>`;
                gripSeries.push(
                    { x: c.action.frames, y: c.action.grips, customdata: c.action.gripCustom, mode: 'lines', name: 'Action', line: { color: a.actionDimColor, width: 1.4, dash: 'dot' }, hovertemplate: actionHover },
                    { x: [0], y: [c.action.grips[0]], customdata: [c.action.gripCustom[0]], mode: 'lines', name: 'Action已播放', line: { color: a.actionColor, width: 2.2, dash: 'dash' }, hovertemplate: actionHover },
                );
            }
            await Plotly.react(gripChart, gripSeries, sideChartLayout(
                `${a.name}夹爪`,
                { title: { text: 'close_01' }, range: [-0.05, 1.05], gridcolor: '#223034', zerolinecolor: '#314549' },
                `${generation}-${arm}-grip`,
            ), { responsive: true, displaylogo: false, displayModeBar: false });
            gripChart.on('plotly_click', clicked);
        } else {
            gripChart.hidden = true;
            if (gripChart.data) await Plotly.purge(gripChart);
        }
    }
    await applyArmView();
}

// 点选只接受真正带有采样帧号的轨迹点。
function clicked(event) {
    if (rotating) return;
    const frame = event.points?.[0]?.customdata?.[0];
    if (Number.isInteger(frame)) seek(frame);
}

// 同一帧不重复渲染；绘图积压时仅保留最新目标帧。
function render(frame) {
    if (!ready || !Number.isInteger(frame) || frame === lastFrame) return;
    pendingFrame = frame;
    if (rendering || rotating) return;
    rendering = true;
    schedule(async () => {
        if (!ready || rotating || pendingFrame === null) return;
        const f = pendingFrame; pendingFrame = null;
        // 只更新轨迹数据，保留用户最新相机，不写回异步绘图前的旧视角。
        const update = { x: [], y: [], z: [], customdata: [] }, indices = [], charts = [];
        for (const arm of Object.keys(ARMS)) {
            const c = cache[arm], a = ARMS[arm];
            for (const axis of ['x', 'y', 'z']) update[axis].push(c[axis].slice(0, f + 1), [c[axis][f]]);
            update.customdata.push(c.custom.slice(0, f + 1), [c.custom[f]]); indices.push(a.base + 1, a.base + 2);
            if (c.action) {
                for (const axis of ['x', 'y', 'z']) update[axis].push(c.action[axis].slice(0, f + 1), [c.action[axis][f]]);
                update.customdata.push(c.action.custom.slice(0, f + 1), [c.action.custom[f]]); indices.push(a.actionBase + 1, a.actionBase + 2);
            }
            const speedUpdate = { x: [c.frames.slice(0, f + 1)], y: [c.speeds.slice(0, f + 1)], customdata: [c.custom.slice(0, f + 1)] };
            const speedIndices = [1];
            if (c.action) {
                speedUpdate.x.push(c.action.frames.slice(0, f + 1));
                speedUpdate.y.push(c.action.speeds.slice(0, f + 1));
                speedUpdate.customdata.push(c.action.custom.slice(0, f + 1));
                speedIndices.push(3);
            }
            charts.push(Plotly.restyle(`speed-chart-${arm}`, speedUpdate, speedIndices));
            if (c.grips && c.gripCustom) {
                const gripUpdate = { x: [c.frames.slice(0, f + 1)], y: [c.grips.slice(0, f + 1)], customdata: [c.gripCustom.slice(0, f + 1)] };
                const gripIndices = [1];
                if (c.action?.grips && c.action.gripCustom) {
                    gripUpdate.x.push(c.action.frames.slice(0, f + 1));
                    gripUpdate.y.push(c.action.grips.slice(0, f + 1));
                    gripUpdate.customdata.push(c.action.gripCustom.slice(0, f + 1));
                    gripIndices.push(3);
                }
                charts.push(Plotly.restyle(`grip-chart-${arm}`, gripUpdate, gripIndices));
            }
            for (const axis of ['x', 'y', 'z']) $(`${arm}-${axis}`).textContent = c[axis][f].toFixed(4);
            $(`${arm}-v`).textContent = c.speeds[f] == null ? '—' : c.speeds[f].toFixed(4);
        }
        for (const local of localFrames) {
            for (const segment of localFrameSegments(local.points[f], local.axes[f])) {
                for (const axis of ['x', 'y', 'z']) update[axis].push(segment[axis]);
                update.customdata.push([]);
            }
            indices.push(...local.indices);
        }
        await Promise.all([Plotly.restyle('plot', update, indices), ...charts]);
        lastFrame = f; scrub.value = f;
        $('frame').textContent = d.source_frames ? `输出帧 ${f}/${d.frames - 1} · 原始帧 ${d.source_frames[f]}` : `frame ${f}/${d.frames - 1}`;
        $('time').textContent = `${(f / d.fps).toFixed(3)} s`;
    }).catch(() => {}).finally(() => { rendering = false; if (ready && !rotating && pendingFrame !== null) render(pendingFrame); });
}

// 仅在真正拖动时冻结 restyle；单击选点仍即时更新。
{
    const plot = $('plot');
    let pointerId = null, originX = 0, originY = 0;
    plot.addEventListener('pointerdown', e => {
        if (e.button !== 0 && e.button !== 2) return;
        pointerId = e.pointerId; originX = e.clientX; originY = e.clientY; rotating = false;
    }, { capture: true });
    plot.addEventListener('pointermove', e => {
        if (pointerId !== e.pointerId) return;
        if (Math.hypot(e.clientX - originX, e.clientY - originY) > 3) rotating = true;
    }, { capture: true });
    for (const name of ['pointerup', 'pointercancel', 'blur']) window.addEventListener(name, () => {
        pointerId = null;
        const was = rotating;
        rotating = false;
        if (was && ready && pendingFrame !== null) render(pendingFrame);
    });
}

// 坐标轴和相机保持原样，仅切换图层可见性。
async function applyArmView() {
    for (const button of document.querySelectorAll('[data-arm]')) {
        button.classList.toggle('active', button.dataset.arm === armView);
    }
    for (const [arm, a] of Object.entries(ARMS)) {
        const visible = !d.single_arm || arm !== 'right' ? (armView === 'both' || armView === arm) : false;
        const indices = [a.base, a.base + 1, a.base + 2];
        if (cache[arm]?.action) indices.push(a.actionBase, a.actionBase + 1, a.actionBase + 2);
        await Plotly.restyle('plot', { visible }, indices);
        const localIndices = localFrames.filter(local => local.arm === arm).flatMap(local => local.indices);
        if (localIndices.length) await Plotly.restyle('plot', { visible: visible && showLocalFrames }, localIndices);
    }
}
function setArmView(mode) {
    if (ready) { armView = mode; schedule(applyArmView).catch(() => {}); }
}
function setRate(rate) {
    if (!ready) return;
    if (hasVideo) {
        video.playbackRate = rate;
        for (const el of secondaryVideos) el.playbackRate = rate;
    }
}

// 按视频帧区间取整；微小容差抵消 MP4 时间戳舍入。
function currentFrame(time = video.currentTime) { return Math.max(0, Math.min(d.frames - 1, Math.floor(time * d.fps + 1e-4))); }
function applyVideoSeek(time) {
    if (video.seeking) {
        pendingSeekTime = time;
        return;
    }
    pendingSeekTime = null;
    video.currentTime = time;
    syncSecondaryVideos(time, true);
}
function seek(frame) {
    if (!ready || !d) return;
    const index = Math.max(0, Math.min(d.frames - 1, frame));
    virtualTime = index / d.fps;
    if (!hasVideo) {
        render(index);
        return;
    }
    const time = (index + .001) / d.fps;
    applyVideoSeek(time);
}
async function togglePlay() {
    if (!ready || !d) return;
    if (!hasVideo) {
        if (frameClockId !== null) stopFrameClock();
        else startFrameClock();
        return;
    }
    try {
        if (video.paused || video.ended) {
            if (video.ended || lastFrame >= d.frames - 1) {
                pendingSeekTime = null;
                video.currentTime = 0;
                syncSecondaryVideos(0, true);
            }
            await video.play();
        } else {
            video.pause();
        }
    } catch {
        message('无法播放视频，请重试', true);
    }
}
function stepFrame(delta) {
    if (!ready || !d) return;
    if (hasVideo && !video.paused) video.pause();
    if (!hasVideo && frameClockId !== null) stopFrameClock();
    const base = lastFrame >= 0 ? lastFrame : Number(scrub.value) || 0;
    seek(base + delta);
}
function toggleLoop() {
    loopEnabled = !loopEnabled;
    video.loop = loopEnabled;
    for (const el of secondaryVideos) el.loop = loopEnabled;
    if (loopBtn) {
        loopBtn.setAttribute('aria-pressed', String(loopEnabled));
        loopBtn.classList.toggle('active', loopEnabled);
    }
}
function stopClock() {
    if (clock === null) return;
    video.cancelVideoFrameCallback ? video.cancelVideoFrameCallback(clock) : cancelAnimationFrame(clock);
    clock = null;
}

// 优先用实际呈现帧驱动轨迹，旧浏览器回退到动画回调。
function startClock() {
    stopClock(); const id = generation;
    const tick = (_now, metadata) => {
        clock = null;
        if (!ready || id !== generation) return;
        if (!video.seeking) {
            const time = metadata?.mediaTime ?? video.currentTime;
            syncSecondaryVideos(time);
            render(currentFrame(time));
        }
        if (!video.paused && !video.ended) next();
    };
    const next = () => { clock = video.requestVideoFrameCallback ? video.requestVideoFrameCallback(tick) : requestAnimationFrame(tick); };
    if (ready && !video.paused) next();
}

// 两个分隔条共用拖动逻辑，保留原来的横向/纵向布局调整。
function resizer(id, parent, axis, initial, min, max, update) {
    const handle = $(id); let ratio = initial, pointer = null, origin = 0, start = initial;
    const set = value => { ratio = Math.max(min, Math.min(max, value)); update(ratio); handle.setAttribute('aria-valuenow', Math.round(ratio * 100)); };
    handle.addEventListener('pointerdown', e => {
        if (e.button !== 0) return;
        pointer = e.pointerId; origin = axis === 'x' ? e.clientX : e.clientY; start = ratio;
        handle.classList.toggle('dragging', true);
        handle.setPointerCapture(pointer); e.preventDefault();
    });
    handle.addEventListener('pointermove', e => {
        if (pointer === e.pointerId) set(start + ((axis === 'x' ? e.clientX : e.clientY) - origin) / Math.max(1, axis === 'x' ? parent.clientWidth : parent.clientHeight));
    });
    for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) handle.addEventListener(name, () => {
        pointer = null;
        handle.classList.toggle('dragging', false);
    });
    handle.addEventListener('dblclick', () => set(initial));
    handle.addEventListener('keydown', e => {
        const minus = axis === 'x' ? 'ArrowLeft' : 'ArrowUp', plus = axis === 'x' ? 'ArrowRight' : 'ArrowDown';
        if ([minus, plus, 'Home'].includes(e.key)) { e.preventDefault(); set(e.key === 'Home' ? initial : ratio + (e.key === plus ? .05 : -.05)); }
    });
}


enable(false);
    video.addEventListener('play', () => { playSecondaryVideos(); startClock(); syncPlayUi(); });
    for (const name of ['pause', 'ended']) video.addEventListener(name, () => {
        pauseSecondaryVideos();
        stopClock();
        syncPlayUi();
        if (ready && !video.seeking) { syncSecondaryVideos(video.currentTime, true); render(currentFrame()); }
    });
    video.addEventListener('seeked', () => {
        if (!ready) return;
        if (pendingSeekTime !== null) {
            const next = pendingSeekTime;
            pendingSeekTime = null;
            applyVideoSeek(next);
            return;
        }
        syncSecondaryVideos(video.currentTime, true);
        render(currentFrame());
        startClock();
    });
    video.addEventListener('timeupdate', () => {
        if (!ready || video.seeking) return;
        if (video.paused || !video.requestVideoFrameCallback) {
            syncSecondaryVideos(video.currentTime, video.paused);
            render(currentFrame());
        }
    });
    video.addEventListener('click', () => { if (ready && hasVideo) togglePlay(); });
    video.addEventListener('error', () => { if (ready) { enable(false); video.pause(); pauseSecondaryVideos(); stopClock(); stopFrameClock(); message('视频播放失败，请重新加载 episode', true); } });
    video.addEventListener('ratechange', () => {
        if (!ready) return;
        $('rateSelect').value = String(video.playbackRate);
        for (const el of secondaryVideos) el.playbackRate = video.playbackRate;
    });
    scrub.addEventListener('input', () => seek(Number(scrub.value)));
    playBtn?.addEventListener('click', () => togglePlay());
    prevBtn?.addEventListener('click', () => stepFrame(-1));
    nextBtn?.addEventListener('click', () => stepFrame(1));
    loopBtn?.addEventListener('click', () => toggleLoop());
    fullscreenBtn?.addEventListener('click', () => {
        if (!ready || !hasVideo) return;
        const target = video.closest?.('.video-cell-primary') || video;
        if (document.fullscreenElement) document.exitFullscreen?.().catch?.(() => {});
        else target.requestFullscreen?.().catch?.(() => {});
    });
    document.addEventListener('fullscreenchange', () => {
        if (fullscreenBtn) fullscreenBtn.textContent = document.fullscreenElement ? '退出' : '全屏';
    });
    document.addEventListener('keydown', async e => {
        if (document.querySelector('dialog[open]') || !ready || e.target.closest('input, select, textarea, [contenteditable="true"], [role="separator"]')) return;
        const onButton = Boolean(e.target.closest('button'));
        if (e.code === 'Space') {
            if (onButton || e.repeat) return;
            e.preventDefault();
            await togglePlay();
            return;
        }
        if (e.key === 'ArrowLeft') { e.preventDefault(); stepFrame(e.shiftKey ? -10 : -1); return; }
        if (e.key === 'ArrowRight') { e.preventDefault(); stepFrame(e.shiftKey ? 10 : 1); return; }
        if (e.repeat) return;
        if (e.key === 'r' || e.key === 'R') { e.preventDefault(); schedule(() => applyCameraPreset('home')).catch(() => {}); }
        if (e.key === '1') { e.preventDefault(); schedule(() => applyCameraPreset('home')).catch(() => {}); }
        if (e.key === '2') { e.preventDefault(); schedule(() => applyCameraPreset('top')).catch(() => {}); }
        if (e.key === '3') { e.preventDefault(); schedule(() => applyCameraPreset('front')).catch(() => {}); }
        if (e.key === '4') { e.preventDefault(); schedule(() => applyCameraPreset('side')).catch(() => {}); }
    });
    const layout = document.querySelector('.layout'), panel = document.querySelector('.video-panel');
    resizer('column-resizer', layout, 'x', .62, .3, .7, r => layout.style.gridTemplateColumns = `minmax(0, ${r}fr) 8px minmax(0, ${1-r}fr)`);
    resizer('row-resizer', panel, 'y', .5, .2, .8, r => { panel.style.setProperty('--video-share', `${r}fr`); panel.style.setProperty('--charts-share', `${1-r}fr`); });
    let timer;
    const observer = new ResizeObserver(() => {
        clearTimeout(timer); timer = setTimeout(() => {
            if (ready) schedule(() => Promise.all(
                ['plot', 'speed-chart-left', 'speed-chart-right', 'grip-chart-left', 'grip-chart-right']
                    .filter(id => $(id) && !$(id).hidden)
                    .map(id => Plotly.Plots.resize(id))
            )).catch(() => {});
        }, 100);
    });
    for (const id of ['plot', 'speed-chart-left', 'speed-chart-right', 'grip-chart-left', 'grip-chart-right']) observer.observe($(id));
    window.addEventListener('pagehide', () => { if (mediaRelease) mediaRelease(); controller?.abort(); stopClock(); stopFrameClock(); observer.disconnect(); clearTimeout(timer); });

for (const button of document.querySelectorAll('[data-arm]')) button.addEventListener('click', () => setArmView(button.dataset.arm));
for (const button of document.querySelectorAll('[data-camera]')) button.addEventListener('click', () => schedule(() => applyCameraPreset(button.dataset.camera)).catch(() => {}));
for (const button of document.querySelectorAll('[data-dragmode]')) button.addEventListener('click', () => schedule(() => setDragMode(button.dataset.dragmode)).catch(() => {}));
$('local-frames')?.addEventListener('click', () => {
    if (!ready) return;
    showLocalFrames = !showLocalFrames;
    $('local-frames').classList.toggle('active', showLocalFrames);
    $('local-frames').setAttribute('aria-pressed', String(showLocalFrames));
    schedule(applyArmView).catch(() => {});
});
$('rateSelect').addEventListener('change', () => setRate(Number($('rateSelect').value)));
return { load, message };
};
