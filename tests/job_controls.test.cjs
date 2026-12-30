// Execute the shipped script and exercise the same delegated clicks as the UI.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {test} = require('node:test');
const vm = require('node:vm');
const script = new vm.Script(fs.readFileSync(
  path.join(__dirname, '../src/folioscan/static/app.js'), 'utf8'
), {filename: 'app.js'});

for (const kind of ['process', 'compare']) {
  test(`${kind} saves dirty options and calibration before submitting`, async () => {
    const handlers = {};
    const requests = [];
    const options = {addEventListener(event, fn) { handlers[event] = fn; }};
    const calibration = {action: '/calibration', querySelector: () => ({files: ['photo']})};
    const document = {
      getElementById: id => id === 'comparison-pages' ? {value: '2, 4', setCustomValidity() {}} : null,
      querySelector: selector => ({'.settings-form': options, '.calibration-upload': calibration})[selector],
      querySelectorAll: () => [],
      addEventListener(event, fn) { handlers[event] = fn; },
    };
    script.runInNewContext({
      document, window: {addEventListener() {}, setTimeout() {}},
      FormData: class { constructor(form) { this.form = form; } },
      async fetch(url, request) {
        requests.push([url, request.body]);
        return {ok: true, url, headers: {get: () => 'application/json'},
          json: async () => ({job_id: 'job', status: 'done'})};
      },
    });
    handlers.input();
    const button = {dataset: {jobKind: kind, projectId: '7'}};
    handlers.click({target: {closest: s => s === '[data-job-kind]' ? button : null}});
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(requests.map(([url]) => url), [
      '/projects/7/settings?ajax=1', '/calibration',
      kind === 'compare' ? '/api/projects/7/compare' : '/projects/7/jobs/process',
      '/api/jobs/job',
    ]);
    assert.equal(requests[0][1].form, options);
    assert.equal(requests[1][1].form, calibration);
    if (kind === 'compare') assert.deepEqual(JSON.parse(requests[2][1]), {pages: [2, 4]});
  });
}

test('title input highlights forbidden PDF filename characters and Windows reserved names', () => {
  const classes = new Set();
  const attrs = {};
  const msgClasses = new Set(['hidden']);
  const msgAttrs = {};
  const msg = {
    id: '',
    textContent: '',
    classList: {
      add: c => msgClasses.add(c),
      remove: c => msgClasses.delete(c),
    },
    setAttribute: (k, v) => { msgAttrs[k] = v; },
  };
  const field = {appendChild() {}};
  const listeners = {};
  const titleInput = {
    id: 'new-title',
    value: 'Entdecken und Verstehen 9/10',
    closest: s => s === '.field' ? field : null,
    classList: {
      add: c => classes.add(c),
      remove: c => classes.delete(c),
    },
    setAttribute: (k, v) => { attrs[k] = v; },
    getAttribute: k => attrs[k],
    removeAttribute: k => { delete attrs[k]; },
    addEventListener: (e, fn) => { listeners[e] = fn; },
  };
  const document = {
    getElementById: () => null,
    querySelector: () => null,
    querySelectorAll: s => s === 'input[name="title"]' ? [titleInput] : [],
    createElement: () => msg,
    addEventListener() {},
  };
  script.runInNewContext({
    document,
    window: {addEventListener() {}, setTimeout() {}},
  });

  // Initial invalid value is flagged on load.
  assert.ok(classes.has('is-invalid'));
  assert.equal(attrs['aria-invalid'], 'true');
  assert.equal(msgClasses.has('hidden'), false);
  assert.match(msg.textContent, /\//);
  assert.match(msg.textContent, /Entdecken und Verstehen 9 10\.pdf/);

  // Clean value clears the warning.
  titleInput.value = 'Entdecken und Verstehen 9 10';
  listeners.input();
  assert.equal(classes.has('is-invalid'), false);
  assert.equal(attrs['aria-invalid'], undefined);
  assert.ok(msgClasses.has('hidden'));

  // Reserved Windows name is flagged.
  titleInput.value = 'CON.txt';
  listeners.input();
  assert.ok(classes.has('is-invalid'));
  assert.match(msg.textContent, /reserved on Windows/);
  assert.match(msg.textContent, /book\.pdf/);

  // Multiple forbidden URL/filename symbols are listed together.
  titleInput.value = 'C# Guide 100%';
  listeners.input();
  assert.ok(classes.has('is-invalid'));
  assert.match(msg.textContent, /# %/);
  assert.match(msg.textContent, /C Guide 100\.pdf/);
});
