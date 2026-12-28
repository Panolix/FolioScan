// Exercise the shipped review modal script against a tiny fake DOM so the
// per-page edit preview cannot silently regress to showing unedited images.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {test} = require('node:test');
const vm = require('node:vm');

const scriptSource = fs.readFileSync(
  path.join(__dirname, '../src/textbook_scanner/static/app.js'), 'utf8'
);

function fakeClassList() {
  const names = new Set();
  return {
    add(...values) { values.forEach(value => value && names.add(value)); },
    remove(...values) { values.forEach(value => names.delete(value)); },
    toggle(value, force) {
      if (force === undefined) {
        if (names.has(value)) { names.delete(value); return false; }
        names.add(value); return true;
      }
      if (force) { names.add(value); return true; }
      names.delete(value); return false;
    },
    contains(value) { return names.has(value); },
  };
}

function fakeElement(tag = 'div') {
  const listeners = {};
  const element = {
    tagName: tag.toUpperCase(),
    style: {},
    dataset: {},
    classList: fakeClassList(),
    className: '',
    children: [],
    open: false,
    value: '',
    textContent: '',
    title: '',
    alt: '',
    src: '',
    disabled: false,
    isConnected: true,
    addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
    removeEventListener(type, fn) { listeners[type] = (listeners[type] || []).filter(f => f !== fn); },
    emit(type, event = {}) { (listeners[type] || []).forEach(fn => fn(event)); },
    setPointerCapture() {},
    replaceChildren(...nodes) { element.children = [...nodes]; },
    appendChild(node) { element.children.push(node); return node; },
    append(...nodes) { element.children.push(...nodes); },
    prepend(node) { element.children.unshift(node); },
    insertBefore() {},
    setAttribute() {},
    closest() { return null; },
    querySelector() { return null; },
    querySelectorAll() { return []; },
    focus() {},
    showModal() { element.open = true; },
    close() { element.open = false; },
    getBoundingClientRect() { return {left: 0, top: 0, width: 100, height: 100}; },
  };
  return element;
}

function makePageState() {
  return {
    page_no: 5,
    name: 'DSCF4473.JPG',
    status: 'preprocessed',
    project_status: 'needs_pdf',
    flags: ['split_spread', 'neural_dewarped'],
    excluded: false,
    reference: false,
    approved: true,
    rotation: 0,
    crop: [0, 0, 1, 1],
    quad: null,
    quad_auto: [[0, 0], [1, 0], [1, 1], [0, 1]],
    split: null,
    expected_phrases: [],
    curl: 'inherit',
    work_hash: 'hash0',
    ocr_engine: 'auto',
    ocr_check: {},
    manual_ocr: null,
    ocr_text: 'Example text',
    side: 'right',
    dewarp: null,
    images: {
      original: '/p/5/original',
      source: '/projects/1/page/5/source?v=src',
      work: '/projects/1/page/5/work?v=hash0',
      thumb: '/projects/1/page/5/thumb?v=hash0',
      camera: '/projects/1/page/5/camera',
      before: '/projects/1/page/5/before?v=hash0',
    },
  };
}

function bootReviewModal() {
  const elements = new Map();
  const get = id => {
    if (!elements.has(id)) elements.set(id, fakeElement());
    return elements.get(id);
  };
  const modal = get('preview-modal');
  const stage = get('preview-stage');
  const sourceSelect = get('preview-source');
  sourceSelect.value = 'work';
  sourceSelect.selectedOptions = [{textContent: 'Processed'}];
  const options = {
    before: Object.assign(fakeElement('option'), {disabled: false}),
    camera: Object.assign(fakeElement('option'), {disabled: false}),
    work: fakeElement('option'),
  };
  sourceSelect.querySelector = selector => {
    const match = /\[value="([^"]+)"\]/.exec(selector);
    return match ? options[match[1]] || null : null;
  };
  const cropDetails = get('crop-details');
  cropDetails.open = true; // default markup ships this <details open>
  get('preview-zoom').value = '100';
  const feedback = get('review-feedback');
  const badge = get('rotation-badge');
  const zoom = get('preview-zoom');

  const thumb = fakeElement('img');
  const meta = fakeElement('div');
  const card = fakeElement('article');
  card.dataset = {
    projectId: '1', pageNo: '5', title: 'Page 5 · DSCF4473.JPG',
    full: '/projects/1/page/5/work?v=hash0', attention: 'false', excluded: 'false',
  };
  card.querySelector = selector => selector === 'img' ? thumb : selector === '.page-meta' ? meta : null;

  const documentListeners = {};
  const document = {
    documentElement: fakeElement('html'),
    activeElement: fakeElement('button'),
    getElementById: get,
    createElement: tag => fakeElement(tag),
    querySelector: selector => {
      if (selector === '[data-review-edit="exclude"]') return get('exclude-button');
      return null;
    },
    querySelectorAll: selector => {
      if (selector === '.page-card') return [card];
      return [];
    },
    addEventListener(type, fn) { (documentListeners[type] ||= []).push(fn); },
  };

  let nextTimer = 1;
  const timers = new Map();
  const window = {
    setTimeout(fn, ms) { const id = nextTimer++; timers.set(id, {fn, ms}); return id; },
    clearTimeout(id) { timers.delete(id); },
    matchMedia: () => ({matches: true}),
    confirm: () => true,
    addEventListener() {},
    location: {reload() {}, search: '', href: 'http://localhost/'},
    history: {replaceState() {}},
  };

  const state = makePageState();
  const requests = [];
  const jsonResponse = data => ({
    ok: true, status: 200, statusText: 'OK',
    headers: {get: () => 'application/json'},
    json: async () => data,
  });
  const fetch = async (url, options = {}) => {
    requests.push({url, method: options.method || 'GET', body: options.body ? JSON.parse(options.body) : null});
    if (url === '/api/projects/1/pages/5' && (options.method || 'GET') === 'GET') {
      return jsonResponse({...state});
    }
    if (url === '/api/projects/1/pages/5' && options.method === 'POST') {
      const payload = JSON.parse(options.body);
      if ('rotation' in payload) {
        state.rotation = payload.rotation;
        state.status = 'imported';
        state.flags = [...state.flags.filter(flag => !flag.startsWith('manual_rotation:') && flag !== 'manual_pending'), 'manual_pending'];
      }
      return jsonResponse({...state});
    }
    if (url === '/api/projects/1/pages/5/reprocess' && options.method === 'POST') {
      return jsonResponse({job_id: 'job-1', page_no: 5});
    }
    if (url === '/api/jobs/job-1') {
      return jsonResponse({
        id: 'job-1', status: 'done', progress: 100, message: 'Done',
        cancel_requested: false, started_at: null, finished_at: null,
      });
    }
    throw new Error(`Unexpected request ${options.method || 'GET'} ${url}`);
  };

  // Resolve the reprocess job state change after POST /reprocess: the real
  // backend writes the rotated work image and refreshes work_hash.
  const reprocess = fetch;
  const wrappedFetch = async (url, options = {}) => {
    const response = await reprocess(url, options);
    if (url === '/api/projects/1/pages/5/reprocess' && options.method === 'POST') {
      const rotation = state.rotation;
      state.status = 'preprocessed';
      state.flags = [...state.flags.filter(flag => !flag.startsWith('manual_rotation:') && flag !== 'manual_pending'), `manual_rotation:${rotation}`];
      state.work_hash = `hash${rotation}`;
      state.images = {
        ...state.images,
        work: `/projects/1/page/5/work?v=hash${rotation}`,
        thumb: `/projects/1/page/5/thumb?v=hash${rotation}`,
        before: `/projects/1/page/5/before?v=hash${rotation}`,
      };
    }
    if (url === '/api/projects/1/pages/5' && (options.method || 'GET') === 'GET') {
      return {
        ok: true, status: 200, statusText: 'OK',
        headers: {get: () => 'application/json'},
        json: async () => ({...state, images: {...state.images}}),
      };
    }
    return response;
  };

  vm.runInNewContext(scriptSource, {
    document, window, fetch: wrappedFetch,
    FormData: class { constructor(form) { this.form = form; } },
    DOMParser: class {},
    navigator: {},
  });

  const flush = async () => {
    for (let i = 0; i < 12; i++) await new Promise(resolve => setImmediate(resolve));
  };
  const click = async target => {
    (documentListeners.click || []).forEach(fn => fn({target, preventDefault() {}}));
    await flush();
  };
  const clickCard = () => click({closest: selector => selector === '.page-card' ? card : null});
  const clickAction = action => {
    const button = {dataset: {reviewEdit: action}};
    return click({closest: selector => {
      if (selector === '[data-review-edit]') return button;
      if (selector === '.page-card') return null;
      return null;
    }});
  };
  const runDebounceTimer = async () => {
    const entry = [...timers.entries()].find(([, item]) => item.ms === 450);
    assert.ok(entry, 'rotation debounce timer should be queued');
    timers.delete(entry[0]);
    entry[1].fn();
    await flush();
  };
  return {state, card, modal, stage, sourceSelect, options, cropDetails, feedback, badge, zoom, requests, clickCard, clickAction, runDebounceTimer, flush, timers};
}

test('review modal opens on the processed image and shows rotations on the work preview', async () => {
  const ui = bootReviewModal();
  await ui.clickCard();

  assert.equal(ui.modal.open, true);
  // Even though <details id="crop-details" open> ships open by default, the
  // preview must start on the processed image, not the unedited source.
  assert.equal(ui.cropDetails.open, false);
  assert.equal(ui.sourceSelect.value, 'work');
  assert.match(ui.stage.children[0].src, /\/work\?v=hash0/);

  // Left 90 twice => 180. The preview rotates immediately on the work image.
  await ui.clickAction('rotate-ccw');
  assert.equal(ui.badge.textContent, '90° ↺ (updating…)');
  assert.equal(ui.sourceSelect.value, 'work');
  assert.equal(ui.stage.children[0].style.transform, 'rotate(270deg)');

  await ui.clickAction('rotate-ccw');
  assert.equal(ui.badge.textContent, '180° (updating…)');
  assert.equal(ui.stage.children[0].style.transform, 'rotate(180deg)');

  // Right 90 after 180 => 270 clockwise, shown as 90° left rather than a
  // confusing raw 270°.
  await ui.clickAction('rotate');
  assert.equal(ui.state.rotation, 270);
  assert.equal(ui.badge.textContent, '90° ↺ (updating…)');
  assert.equal(ui.stage.children[0].style.transform, 'rotate(270deg)');

  await ui.runDebounceTimer();
  assert.equal(ui.state.status, 'preprocessed');
  assert.equal(ui.badge.textContent, '90° ↺');
  assert.equal(ui.stage.children[0].style.transform, '');
  assert.equal(ui.sourceSelect.value, 'work');
  assert.match(ui.stage.children[0].src, /\/work\?v=hash270/);

  // Reopening the page still shows the processed (rotated) work image.
  ui.modal.close();
  ui.modal.open = true; // simulate dialog still available for the next click
  ui.cropDetails.open = true; // stale <details open> state must not win
  await ui.clickCard();
  assert.equal(ui.sourceSelect.value, 'work');
  assert.equal(ui.badge.textContent, '90° ↺');
  assert.match(ui.stage.children[0].src, /\/work\?v=hash270/);
});
