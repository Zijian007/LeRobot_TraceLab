const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const listeners = new WeakMap();
const createdVideos = [];
function element(id = '', dataset = {}) {
    const events = new Map();
    const el = {
        id, dataset, style: { setProperty() {} }, value: id === 'rateSelect' ? '1' : '0',
        classList: { toggle() {} }, paused: true, currentTime: 0, duration: 0.1,
        setAttribute(name, value) { this[name] = value; }, removeAttribute(name) { delete this[name]; },
        pause() { this.paused = true; },
        load() { if (this.src) setImmediate(() => events.get('loadedmetadata')?.()); },
        replaceChildren() {}, append() {}, remove() {},
        addEventListener(name, fn) { events.set(name, fn); },
        removeEventListener(name, fn) { if (events.get(name) === fn) events.delete(name); },
        on(name, fn) { events.set(name, fn); },
        removeAllListeners() {}, removeListener() {},
        getBoundingClientRect() { return { width: 500, height: 300 }; },
    };
    listeners.set(el, events);
    return el;
}
const elements = new Map();
const get = id => {
    if (!elements.has(id)) elements.set(id, element(id));
    return elements.get(id);
};
const armButtons = ['left', 'right', 'both'].map(arm => element('', { arm }));
const cameraButtons = ['home', 'top', 'front', 'side'].map(camera => element('', { camera }));
const root = path.join(__dirname, '../src/lerobot_tracelab/static');
const context = vm.createContext({
    window: { addEventListener() {} },
    document: {
        getElementById: get,
        querySelector: selector => selector === 'dialog[open]' ? null : get(selector),
        querySelectorAll: selector => {
            if (selector.includes('data-arm') && !selector.includes('data-camera')) {
                return armButtons.filter(button => !selector.includes('="right"') || button.dataset.arm === 'right');
            }
            if (selector.includes('data-camera') && !selector.includes('data-arm')) {
                return cameraButtons;
            }
            if (selector.includes('data-arm') && selector.includes('data-camera')) {
                return [...armButtons, ...cameraButtons];
            }
            return [];
        },
        addEventListener() {},
        createElement(tag) {
            const el = element();
            el.tagName = tag.toUpperCase();
            if (tag === 'video') createdVideos.push(el);
            return el;
        },
    },
    Plotly: {
        async react(el, traces, layout) { el.data = traces; el.layout = layout; },
        async restyle(id, update, indices) {
            const el = typeof id === 'string' ? get(id) : id;
            for (const [key, value] of Object.entries(update)) {
                indices.forEach((index, offset) => { el.data[index][key] = Array.isArray(value) ? value[offset] : value; });
            }
        },
        async relayout(el, update) { if (update['scene.camera']) el.layout.scene.camera = update['scene.camera']; },
        purge(el) { el.data = null; }, Plots: { resize() {} },
    },
    AbortController, DOMException, structuredClone, setTimeout, clearTimeout,
    ResizeObserver: class { observe() {} disconnect() {} },
});
vm.runInContext(fs.readFileSync(path.join(root, 'viewer-core.js'), 'utf8'), context);
const viewer = context.window.createTrajectoryViewer();
const identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const rotated = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]];
const data = {
    frames: 3, fps: 30, duration: 0.1, episode: 0, warnings: [], videos: [], pose_source: 'both',
    profile: 'g2', frame_label: '法兰', point_label: '法兰 · state+action',
};
for (const arm of ['left', 'right']) {
    for (const source of ['', '_action']) {
        const key = arm + source;
        data[key] = [[0, 0, 0], [1, 2, 3], [2, 3, 4]];
        data[key + '_speed'] = [null, 1, 1];
        data[key + '_axes'] = [identity, rotated, null];
    }
}
async function flush() { for (let i = 0; i < 8; i++) await new Promise(setImmediate); }
async function seek(frame) {
    get('scrub').value = frame;
    listeners.get(get('scrub')).get('input')();
    await flush();
}
const local = () => get('plot').data.filter(trace => / (法兰|局部) [XYZ]$/.test(trace.name || ''));
const trace = (arm, source, axis) => local().find(trace => trace.name === `${arm} ${source} 法兰 ${axis}`);

(async () => {
    await viewer.load(async () => structuredClone(data));
    await flush();
    assert.equal(get('status').className, '');
    assert.equal(local().length, 12);
    assert.equal(get('.plot-toolbar > b').textContent, '法兰 · state+action');
    assert.equal(get('local-frames').textContent, '法兰坐标轴');
    assert.equal(get('local-frames').disabled, false);
    assert.equal(get('speed-chart-right').layout.legend.yanchor, 'bottom');
    assert.equal(get('speed-chart-right').layout.legend.y, 1.02);
    assert.match(get('speed-chart-right').layout.legend.title.text, /^右臂速度/);
    assert.deepEqual(
        Array.from(get('speed-chart-right').data.slice(0, 4), item => item.name),
        ['State', 'State已播放', 'Action', 'Action已播放'],
    );
    assert.equal(get('speed-chart-right').data[1].line.color, '#91b7f4');
    assert.equal(get('speed-chart-right').data[3].line.color, '#5eead4');
    assert.notEqual(get('speed-chart-right').data[0].line.color, get('speed-chart-right').data[2].line.color);
    assert.equal(get('legend-left-label').textContent, '左臂 State');
    assert.equal(get('legend-right-label').textContent, '右臂 State');
    assert.equal(get('legend-action').hidden, false);
    assert.equal(trace('左臂', 'state', 'X').x[1], 0.05);
    assert.equal(trace('左臂', 'state', 'X').line.dash, 'solid');
    assert.equal(trace('左臂', 'action', 'X').line.dash, 'dash');
    const camera = get('plot').layout.scene.camera;
    await seek(1);
    assert.deepEqual(Array.from(trace('左臂', 'state', 'X').x), [1, 1]);
    assert.deepEqual(Array.from(trace('左臂', 'state', 'X').y), [2, 2.05]);
    assert.deepEqual(Array.from(trace('左臂', 'action', 'Y').x), [1, 0.95]);
    await seek(2);
    assert.equal(trace('左臂', 'state', 'X').x.length, 0);
    await seek(1);
    assert.equal(trace('左臂', 'state', 'X').x.length, 2);
    listeners.get(get('local-frames')).get('click')();
    await flush();
    assert.ok(local().every(trace => trace.visible === false));
    listeners.get(armButtons[0]).get('click')();
    listeners.get(get('local-frames')).get('click')();
    await flush();
    assert.equal(trace('左臂', 'state', 'X').visible, true);
    assert.equal(trace('右臂', 'action', 'X').visible, false);
    assert.equal(get('plot').layout.scene.camera, camera);

    const positionOnly = structuredClone(data);
    for (const key of Object.keys(positionOnly)) if (key.endsWith('_axes')) delete positionOnly[key];
    await viewer.load(async () => positionOnly);
    await flush();
    assert.equal(local().length, 0);
    assert.equal(get('local-frames').disabled, true);

    const actionOnly = structuredClone(data);
    actionOnly.pose_source = 'action'; actionOnly.single_arm = true;
    for (const key of Object.keys(actionOnly)) if (key.includes('_action')) delete actionOnly[key];
    await viewer.load(async () => actionOnly);
    await flush();
    assert.equal(trace('左臂', 'action', 'X').visible, true);
    assert.equal(trace('右臂', 'action', 'X').visible, false);
    const custom = structuredClone(actionOnly);
    custom.profile = '__custom__'; custom.frame_label = '局部'; custom.point_label = 'EE';
    await viewer.load(async () => custom);
    await flush();
    assert.equal(get('local-frames').textContent, '局部坐标轴');
    assert.equal(get('.plot-toolbar > b').textContent, 'EE');

    // 近平面单臂轨迹：窄轴 Y 至少保持最大跨度的 50%，绿轴伸展清晰且不超界，静止占位左臂不把初始视角拉成纯侧视。
    const planar = {
        frames: 3, fps: 30, duration: 0.1, episode: 1, warnings: [], videos: [], pose_source: 'state',
        profile: 'g2', frame_label: '法兰', point_label: '法兰 · state', single_arm: false,
        left: [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        left_speed: [null, 0, 0],
        left_axes: [identity, identity, identity],
        right: [[0.5, -0.02, -0.3], [0.7, 0.01, -0.6], [0.9, 0.02, -0.9]],
        right_speed: [null, 1, 1],
        right_axes: [identity, identity, identity],
    };
    await viewer.load(async () => structuredClone(planar));
    await flush();
    const scene = get('plot').layout.scene;
    const span = axis => scene[`${axis}axis`].range[1] - scene[`${axis}axis`].range[0];
    const maxSpan = Math.max(span('x'), span('y'), span('z'));
    assert.ok(span('y') >= maxSpan * 0.5 - 1e-9, `expected Y span >= 0.5*maxSpan, got ${span('y')} vs ${maxSpan}`);
    const worldY = get('plot').data.find(t => Array.isArray(t.text) && t.text[t.text.length - 1] === 'Y' && t.line?.width === 10);
    assert.ok(worldY.y[2] > 0.2 && worldY.y[2] <= scene.yaxis.range[1] - 0.05 + 1e-9);
    assert.ok(scene.camera.eye.x > scene.camera.center.x && scene.camera.eye.y > scene.camera.center.y);

    // Dark workbench skin, 3D overlay state, and unified playback controls.
    assert.equal(get('plot').layout.paper_bgcolor, '#131e21');
    assert.equal(get('speed-chart-right').layout.paper_bgcolor, '#141e21');
    assert.equal(get('plot-empty').hidden, true);
    assert.equal(get('total-time').textContent, '0.067 s');
    assert.equal(get('prev-frame').disabled, false);
    assert.equal(get('next-frame').disabled, false);
    assert.equal(get('play-toggle').disabled, false);
    assert.equal(get('loop-toggle').disabled, false);
    listeners.get(get('next-frame')).get('click')();
    await flush();
    assert.equal(Number(get('scrub').value), 1);
    listeners.get(get('prev-frame')).get('click')();
    await flush();
    assert.equal(Number(get('scrub').value), 0);
    listeners.get(get('loop-toggle')).get('click')();
    assert.equal(get('video').loop, true);
    assert.equal(get('loop-toggle')['aria-pressed'], 'true');
    listeners.get(cameraButtons[1]).get('click')();
    await flush();
    assert.ok(get('plot').layout.scene.camera.eye.z > get('plot').layout.scene.camera.center.z + 2);

    // Multi-camera mount preserves primary camera label and propagates loop to secondary videos.
    createdVideos.length = 0;
    const multiCam = structuredClone(planar);
    multiCam.videos = [
        { key: 'observation.images.hand_left_color', label: '左手腕', url: '/api/video/left' },
        { key: 'observation.images.hand_right_color', label: '右手腕', url: '/api/video/right' },
    ];
    await viewer.load(async () => multiCam);
    await flush();
    assert.equal(get('video-label-primary').textContent, '左手腕');
    assert.equal(createdVideos.length, 1);
    assert.equal(createdVideos[0].loop, true);
    listeners.get(get('loop-toggle')).get('click')();
    assert.equal(get('video').loop, false);
    assert.equal(createdVideos[0].loop, false);

    // Switching from right-arm-only view to a single-arm episode restores visible left arm.
    listeners.get(armButtons[1]).get('click')();
    await flush();
    const singleAgain = structuredClone(actionOnly);
    await viewer.load(async () => singleAgain);
    await flush();
    assert.equal(get('plot').data[3].visible, true);
    console.log('local frames: rotation, seeking, missing poses, overlays, visibility, bounds and reload passed');
})().catch(error => { console.error(error); process.exitCode = 1; });
