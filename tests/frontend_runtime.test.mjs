// 前端关键运行时行为的无依赖测试：用 Node 内置 vm + 极简 DOM 替身执行 index.html 的内联脚本。
// 运行：node --test tests/frontend_runtime.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const HTML_PATH = fileURLToPath(new URL('../index.html', import.meta.url));
const html = fs.readFileSync(HTML_PATH, 'utf8');
const scripts = [...html.matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/g)];
const moduleScript = scripts.find(m => m[1].includes('module'))[2];
const classicScript = scripts.find(m => !m[1].includes('module'))[2];

function deferred() {
  let resolve, reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

function createRuntime() {
  let now = 10000;
  let nextTimerId = 1;
  const timers = new Map();
  function fakeSetTimeout(fn, delay, ...args) {
    const id = nextTimerId++;
    timers.set(id, { fn: () => fn(...args), at: now + Math.max(0, Number(delay) || 0) });
    return id;
  }
  function advance(ms) {
    now += ms;
    for (let guard = 0; guard < 10000; guard++) {
      let foundId = null;
      let found = null;
      for (const [id, timer] of timers) {
        if (timer.at <= now && (!found || timer.at < found.at || (timer.at === found.at && id < foundId))) {
          found = timer;
          foundId = id;
        }
      }
      if (!found) return;
      timers.delete(foundId);
      found.fn();
    }
    throw new Error('timer loop did not settle');
  }

  const elements = new Map();
  const storage = new Map();
  const ctxCalls = { clearRect: 0, beginPath: 0, stroke: 0, fill: 0, moveTo: 0, lineTo: 0, arc: 0 };
  const ctx = {};
  for (const name of Object.keys(ctxCalls)) ctx[name] = (...args) => { ctxCalls[name]++; void args; };
  let canvasWidth = 0, canvasHeight = 0, widthSets = 0, heightSets = 0;

  function makeElement(id) {
    const el = {
      id, innerHTML: '', textContent: '', value: '', disabled: false, style: {}, src: '',
      options: [], scrollTop: 0, scrollHeight: 0,
      classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
      addEventListener() {}, appendChild() {}, contains() { return false; },
      querySelector() { return null; }, querySelectorAll() { return []; },
    };
    if (id === 'pose-canvas') {
      Object.defineProperty(el, 'width', { get: () => canvasWidth, set: v => { canvasWidth = v; widthSets++; } });
      Object.defineProperty(el, 'height', { get: () => canvasHeight, set: v => { canvasHeight = v; heightSets++; } });
      el.getContext = () => ctx;
    }
    if (id === 'video-stream') {
      el.videoWidth = 640; el.videoHeight = 480; el.readyState = 4; el.srcObject = null;
      el.play = async () => {};
    }
    if (id === 'action-name') el.value = '测试动作';
    return el;
  }
  function getEl(id) {
    if (!elements.has(id)) elements.set(id, makeElement(id));
    return elements.get(id);
  }

  const sandbox = {
    console, Math, JSON, Date, String, Number, Object, Array, Promise, Error, RegExp,
    parseInt, parseFloat, isNaN, Uint8Array, Blob, FormData, Event: class { constructor(type) { this.type = type; } },
    performance: { now: () => now },
    setTimeout: fakeSetTimeout, clearTimeout(id) { timers.delete(id); },
    setInterval() { return 1; }, clearInterval() {}, requestAnimationFrame() { return 1; }, cancelAnimationFrame() {},
    localStorage: {
      getItem: k => (storage.has(k) ? storage.get(k) : null),
      setItem: (k, v) => storage.set(k, String(v)),
      removeItem: k => storage.delete(k),
    },
    navigator: { mediaDevices: {} },
    speechSynthesis: { cancel() {}, speak() {} },
    SpeechSynthesisUtterance: class { constructor(text) { this.text = text; } },
    alert() {}, confirm() { return true; },
    document: {
      hidden: false,
      getElementById: getEl,
      querySelectorAll() { return []; },
      addEventListener() {},
      createElement(tag) { return makeElement('created-' + tag); },
      dispatchEvent() {},
      body: { classList: { add() {}, remove() {}, toggle() {} }, appendChild() {} },
    },
    fetch() { throw new Error('unexpected fetch'); },
  };
  sandbox.window = sandbox;
  sandbox.crypto = globalThis.crypto;
  sandbox.addEventListener = () => {};
  sandbox.location = { href: '' };
  vm.createContext(sandbox);
  vm.runInContext(classicScript, sandbox, { filename: 'index-inline.js' });

  // 计数包装：不改变原函数行为，只记录调用次数。
  vm.runInContext(`
    globalThis.__renders = 0; globalThis.__speeches = 0; globalThis.__evalApplies = 0;
    const __realRender = renderEvaluateResult;
    renderEvaluateResult = function(r) { globalThis.__renders++; return __realRender(r); };
    const __realSpeak = speakFeedback;
    speakFeedback = function(t) { globalThis.__speeches++; return __realSpeak(t); };
    const __realApply = applyEvalResult;
    applyEvalResult = function(v) { globalThis.__evalApplies++; return __realApply(v); };
  `, sandbox);

  return {
    sandbox, getEl, advance, ctxCalls,
    metrics: () => ({ widthSets, heightSets, canvasWidth, canvasHeight }),
    run: code => vm.runInContext(code, sandbox),
  };
}

function makeEval(score, standard) {
  return {
    action_name: '测试动作', side_used: '右侧', overall_standard: standard,
    score, score_frame: score, temporal_similarity: 0.5,
    feedback: standard ? '动作达标，继续保持！' : '动作不标准，请按提示调整',
    recommendation: { times_per_set: 10, sets: 3, rhythm: '慢', breath: '均匀' },
    joint_evaluate: [{ joint: 'elbow_flexion', current_angle: 88.8, standard_range: '30-150度',
      is_standard: true, error_tip: '动作标准✅' }],
  };
}

test('评估结果合并重绘、内容去重、语音只在状态切换时播报', () => {
  const rt = createRuntime();
  rt.sandbox.localStorage.setItem('rehab_a11y_speech', '1');

  rt.sandbox.__eval = makeEval(80, false);
  rt.run('applyEvalResult(__eval)');
  assert.equal(rt.run('latestEvaluateResult.score'), 80);   // 最新结果立即保存，不等渲染
  assert.equal(rt.run('__renders'), 0);
  rt.advance(0);
  assert.equal(rt.run('__renders'), 1);
  assert.equal(rt.run('__speeches'), 1);
  assert.match(rt.getEl('evaluate-result').innerHTML, /80分/);

  // 同一轮事件循环内连续来 5 帧不同分数 → 只渲染一次，且显示最后一帧。
  for (const score of [81, 82, 83, 84, 85]) {
    rt.sandbox.__eval = makeEval(score, false);
    rt.run('applyEvalResult(__eval)');
  }
  assert.equal(rt.run('__renders'), 1);
  rt.advance(199);
  assert.equal(rt.run('__renders'), 1);
  rt.advance(1);
  assert.equal(rt.run('__renders'), 2);
  assert.match(rt.getEl('evaluate-result').innerHTML, /85分/);
  assert.equal(rt.run('__speeches'), 1);                    // 分数变化但达标状态没变，不重复播报

  // 内容完全相同的下一帧不重绘 DOM。
  rt.advance(300);
  rt.sandbox.__eval = makeEval(85, false);
  rt.run('applyEvalResult(__eval)');
  rt.advance(200);
  assert.equal(rt.run('__renders'), 2);
  assert.equal(rt.run('__speeches'), 1);

  // 达标状态切换（且已过语音冷却）→ 播报一次。
  rt.advance(2000);
  rt.sandbox.__eval = makeEval(86, true);
  rt.run('applyEvalResult(__eval)');
  rt.advance(200);
  assert.equal(rt.run('__renders'), 3);
  assert.equal(rt.run('__speeches'), 2);

  // 还没渲染的旧结果不能盖住“未检测到人体姿态”的提示；随后同一有效结果要能恢复渲染。
  const before = rt.run('__renders');
  rt.advance(300);
  rt.sandbox.__eval = makeEval(87, true);
  rt.run('applyEvalResult(__eval)');
  rt.run("showEvalNotice('未检测到人体姿态')");
  rt.advance(300);
  assert.equal(rt.run('__renders'), before);
  assert.match(rt.getEl('evaluate-result').innerHTML, /未检测到人体姿态/);
  rt.sandbox.__eval = makeEval(87, true);
  rt.run('applyEvalResult(__eval)');
  rt.advance(300);
  assert.equal(rt.run('__renders'), before + 1);
  assert.match(rt.getEl('evaluate-result').innerHTML, /87分/);

  rt.run('applyEvalResult(null)');
  rt.advance(300);
  assert.match(rt.getEl('evaluate-result').innerHTML, /未找到该动作的评估标准/);
  assert.equal(rt.run('latestEvaluateResult'), null);
});

test('骨架只在有新结果时重绘，canvas 尺寸不反复重置，路径批量绘制', () => {
  const rt = createRuntime();
  const landmarks = Array.from({ length: 33 }, (_, i) => [0.1 + i * 0.01, 0.2, 0.0]);
  rt.sandbox.__lm = landmarks;
  rt.run('drawSkeleton(__lm)');
  assert.deepEqual(rt.metrics(), { widthSets: 1, heightSets: 1, canvasWidth: 640, canvasHeight: 480 });
  assert.equal(rt.ctxCalls.clearRect, 1);
  assert.equal(rt.ctxCalls.beginPath, 2);     // 连线一条 path + 圆点一条 path
  assert.equal(rt.ctxCalls.stroke, 1);        // 旧实现为 16 条线分别 stroke
  assert.equal(rt.ctxCalls.fill, 1);
  assert.equal(rt.ctxCalls.lineTo, 16);
  assert.equal(rt.ctxCalls.arc, 33);

  rt.run('drawSkeleton(__lm)');
  assert.equal(rt.metrics().widthSets, 1);    // 尺寸未变，不再赋值重置画布
  assert.equal(rt.ctxCalls.stroke, 2);
  assert.equal(rt.ctxCalls.fill, 2);
  rt.run('drawSkeleton(null)');
  assert.equal(rt.ctxCalls.clearRect, 3);
  assert.equal(rt.ctxCalls.stroke, 2);
});

test('本地检测带在途保护：检测+判定未完成前不再压入下一帧；停止后丢弃旧回包', async () => {
  const rt = createRuntime();
  rt.run('cameraStream = { getTracks: function(){ return []; } }; cameraRunId = 1;');
  let detectCalls = 0;
  let resolveDetect = null;
  rt.sandbox.__mpPoseLandmarker = {
    detectForVideo() {
      detectCalls++;
      const d = deferred();
      resolveDetect = d.resolve;
      return d.promise;
    },
  };
  rt.run(`globalThis.__fetchCalls = 0;
    fetchWithAuth = function(){
      globalThis.__fetchCalls++;
      return new Promise(function(resolve){ globalThis.__resolveFetch = resolve; });
    };`);
  const landmarks = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0.0 }));
  rt.sandbox.__video = rt.getEl('video-stream');
  const flush = () => new Promise(resolve => setImmediate(resolve));

  const first = rt.run('detectLocally(__video)');
  assert.equal(detectCalls, 1);
  const again = rt.run('detectLocally(__video)');
  await again;
  assert.equal(detectCalls, 1);               // 上一帧还在检测 → 直接返回

  resolveDetect({ landmarks: [landmarks] });
  await flush(); await flush();
  assert.equal(rt.run('__fetchCalls'), 1);
  assert.equal(rt.run('detecting'), true);    // 网络判定仍在途，detecting 保持 true
  const whileFetch = rt.run('detectLocally(__video)');
  await whileFetch;
  assert.equal(detectCalls, 1);               // 请求在途期间也不开新检测

  rt.run('__resolveFetch({ json: async function(){ return { code: 200, data: { eval: null } }; } })');
  await first;
  assert.equal(rt.run('detecting'), false);
  assert.equal(rt.run('__evalApplies'), 1);

  // 停止摄像头后，已经在途的回包不能落到页面上。
  const pending = rt.run('detectLocally(__video)');
  assert.equal(detectCalls, 2);
  resolveDetect({ landmarks: [landmarks] });
  await flush(); await flush();
  assert.equal(rt.run('__fetchCalls'), 2);
  rt.run('stopCamera()');
  rt.run('__resolveFetch({ json: async function(){ return { code: 200, data: { eval: null } }; } })');
  await pending;
  assert.equal(rt.run('__evalApplies'), 1);   // 旧回包被 cameraRunId 变化丢弃
});

test('姿态模型按需加载：执行模块脚本本身不下载资产，ensurePoseReady 只初始化一次', async () => {
  let importCalls = 0;
  const lazyScript = moduleScript.replace(
    "await import('/mediapipe/vision_bundle.mjs')",
    "await __importModule('/mediapipe/vision_bundle.mjs')",
  );
  const sandbox = {
    console, Event: class { constructor(type) { this.type = type; } },
    document: { dispatchEvent() {} },
    __importModule: async () => {
      importCalls++;
      return {
        FilesetResolver: { forVisionTasks: async base => ({ base }) },
        PoseLandmarker: { createFromOptions: async (vision, options) => ({ vision, options }) },
      };
    },
  };
  sandbox.window = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(lazyScript, sandbox, { filename: 'index-module.js' });
  assert.equal(importCalls, 0);               // 页面加载时不触发 15MB 下载
  assert.equal(typeof sandbox.ensurePoseReady, 'function');
  assert.equal(await sandbox.ensurePoseReady(), true);
  assert.equal(importCalls, 1);
  assert.equal(await sandbox.ensurePoseReady(), true);
  assert.equal(importCalls, 1);               // 重复进入实时评估不会重复初始化
  assert.equal(sandbox.__mpPoseReady, true);
  assert.equal(typeof sandbox.__mpPoseLandmarker, 'object');
});

test('图片页有独立可见的侧别选择器，analyzeImage 发送图片页所选 side', async () => {
  const start = html.indexOf('id="image-tab"');
  const end = html.indexOf('id="more-tab"', start);
  const imageTab = html.slice(start, end);
  assert.match(imageTab, /id="image-side-select"/);
  assert.match(imageTab, /<option value="left">/);
  assert.match(imageTab, /<option value="right">/);

  const rt = createRuntime();
  rt.run("currentUser = 'alice'; currentToken = 'test-token';");
  rt.getEl('side-select').value = 'right';              // 实时页的选择不应影响图片页
  rt.getEl('image-side-select').value = 'left';
  rt.getEl('image-action-select').value = '手臂上举';
  rt.getEl('action-image').files = [new Blob(['fixture'], { type: 'image/jpeg' })];
  rt.sandbox.__imgData = { action_name: '手臂上举', side_used: '左侧' };
  rt.run(`
    globalThis.__fetchCalls = [];
    renderImageEvalResult = function(d){ globalThis.__renderedImage = d; };
    fetchWithAuth = function(url, options){
      globalThis.__fetchCalls.push({url, options});
      return Promise.resolve({json: function(){ return Promise.resolve({code: 200, data: globalThis.__imgData}); }});
    };
  `);
  assert.equal(rt.run('getSelectedSide()'), 'right');
  assert.equal(rt.run("getSelectedSide('image-side-select')"), 'left');

  await rt.run('analyzeImage()');
  assert.equal(rt.run('__fetchCalls.length'), 1);
  assert.equal(rt.run('__fetchCalls[0].url'), '/api/pose/analyze_with_eval');
  assert.equal(rt.run('__fetchCalls[0].options.body.get("action_name")'), '手臂上举');
  assert.equal(rt.run('__fetchCalls[0].options.body.get("side")'), 'left');
  const firstImageSession = rt.run('__fetchCalls[0].options.body.get("session_id")');
  assert.ok(firstImageSession && firstImageSession.length >= 16);
  assert.equal(rt.run('__renderedImage.side_used'), '左侧');

  // 自动模式不发送 side，让后端按动作名/默认右侧处理。
  rt.getEl('image-side-select').value = '';
  rt.run('__fetchCalls.length = 0');
  await rt.run('analyzeImage()');
  assert.equal(rt.run('__fetchCalls.length'), 1);
  assert.equal(rt.run('__fetchCalls[0].options.body.has("side")'), false);
  const secondImageSession = rt.run('__fetchCalls[0].options.body.get("session_id")');
  assert.ok(secondImageSession && secondImageSession !== firstImageSession);   // 每张图片用一次性窗口
});

test('评估结果明确显示侧别、判定依据和区间来源', () => {
  const rt = createRuntime();
  const d = makeEval(88, true);
  d.side_used = '左侧';
  d.side_source = 'user';
  d.joint_evaluate = [{ joint: 'shoulder_flexion', current_angle: 48.5, standard_range: '30-60度',
    range_source: 'left', is_standard: true, error_tip: '动作标准✅' }];
  rt.sandbox.__eval = d;
  rt.run('renderEvaluateResult({data: __eval})');
  const realtimeHtml = rt.getEl('evaluate-result').innerHTML;
  assert.match(realtimeHtml, /评估侧别：左侧（手动选择）/);
  assert.match(realtimeHtml, /30-60度 · 左侧专属区间/);

  rt.sandbox.__imgEval = d;
  rt.run('renderImageEvalResult(__imgEval)');
  const imageHtml = rt.getEl('image-analyze-result').innerHTML;
  assert.match(imageHtml, /评估侧别：<\/strong>左侧（手动选择）/);
  assert.match(imageHtml, /30-60度 · 左侧专属区间/);

  assert.equal(rt.run("sideSourceLabel('action_name')"), '按动作名称');
  assert.equal(rt.run("sideSourceLabel('default')"), '未指定，默认右侧');
  assert.equal(rt.run("rangeSourceLabel('default')"), ' · 通用区间');
});
