// specnu web page: talks to /api, keeps the form, tables and plot in step with the session.
// Text from the server or from files only ever reaches the page through textContent.
import { Plot, clamp, freqDecimals, ticks } from './plot.js';
import { Chart, FortratDiagram, LevelDiagram, LoomisWood, branchColor } from './views.js';

const $ = id => document.getElementById(id);
const UNIT = { 'cm-1': 'cm⁻¹', MHz: 'MHz', GHz: 'GHz' };
const PER_WAVENUMBER = { 'cm-1': 1, MHz: 29979.2458, GHz: 29.9792458 };
const OVERSCAN = 0.25;                    // fraction of the view fetched beyond each edge
const NEAR_PX = 5, SNAP_PX = 6;
const READ_AS = { 'cm-1': 'cm⁻¹', MHz: 'MHz', GHz: 'GHz', nm: 'nm (vacuum wavelength)' };

/** Make an element: el('td', {className: 'num'}, 'text', child, ...). */
function el(tag, props = {}, ...children) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...children);
  return e;
}

const minus = s => s.replace(/-/g, '−');
const fixed = (v, d) => minus(v.toFixed(d));
const signed = (v, d) => (v > 0 ? '+' : '') + fixed(v, d);

// ---- server ---------------------------------------------------------------------------

let token = null;
function readToken() {
  const m = /[#&]token=([^&]+)/.exec(location.hash);
  if (m) {
    token = decodeURIComponent(m[1]);
    sessionStorage.setItem('specnu-token', token);
    history.replaceState(null, '', location.pathname + location.search);
  } else token = sessionStorage.getItem('specnu-token');
  return !!m;
}

class ApiError extends Error {
  constructor(message, kind, field = null) { super(message); this.kind = kind; this.field = field; }
}

/** One request. Throws ApiError with kind 'network', 'auth' or 'rejected'. */
async function request(method, path, { json, body, query } = {}) {
  const url = new URL(`api/${path}`, document.baseURI);
  for (const [k, v] of Object.entries(query ?? {})) url.searchParams.set(k, v);
  const headers = { 'X-Specnu-Token': token ?? '' };
  if (json !== undefined) { body = JSON.stringify(json); headers['Content-Type'] = 'application/json'; }
  else if (body) headers['Content-Type'] = 'application/octet-stream';
  let r;
  try {
    r = await fetch(url, { method, headers, body, cache: 'no-store' });
  } catch {
    connection('network');
    throw new ApiError('Not sent: specnu is not responding.', 'network');
  }
  if (r.status === 401 || r.status === 403) {
    connection('auth');
    throw new ApiError('Not sent: this page is not authorised.', 'auth');
  }
  connection(null);
  if (r.ok) return r;
  const e = (await r.json().catch(() => null))?.error;
  throw new ApiError(e?.message || `The server reported an error (${r.status}).`, 'rejected', e?.field ?? null);
}
const call = async (...a) => {
  const r = await request(...a);
  try { return await r.json(); } catch { throw new ApiError('The server sent an incomplete reply.', 'rejected'); }
};

let broken = null, retryTimer = 0;
function connection(problem) {
  if (problem === broken) return;
  broken = problem;
  clearTimeout(retryTimer);
  $('connection').hidden = !problem;
  if (!problem) return;
  $('connection').firstElementChild.textContent = problem === 'auth'
    ? 'specnu did not accept this page. It was probably restarted: open the new address it printed, here or in a new tab.'
    : 'specnu is not responding. Check that the Python process is still running. Trying again every few seconds.';
  if (problem === 'network') retryTimer = setTimeout(reconnect, 2000);
}
async function reconnect() {
  clearTimeout(retryTimer);
  try {
    const again = !!S;
    applyState(await call('GET', 'state'), true);
    resumeJob();
    if (again) say('Connected.');
  } catch (e) {
    if (e.kind === 'network') retryTimer = setTimeout(reconnect, 2000); else report(e);
  }
}
$('connection').lastElementChild.onclick = reconnect;

function notice(text) {
  $('notice').hidden = !text;
  $('notice').firstElementChild.textContent = text ?? '';
}
$('notice').lastElementChild.onclick = () => notice(null);
function report(e) {
  if (!(e instanceof ApiError)) throw e;
  if (e.kind === 'rejected') notice(e.message);       // the others are shown by connection()
}

let sayTimer = 0;
function say(text) {
  $('status').textContent = text;
  clearTimeout(sayTimer);
  sayTimer = setTimeout(() => { $('status').textContent = ''; }, 12000);
}

let active = 0, busyTimer = 0;
function busy(d) {
  active += d;
  if (active && !busyTimer) busyTimer = setTimeout(() => { $('busy').textContent = 'Calculating…'; }, 250);
  if (!active) { clearTimeout(busyTimer); busyTimer = 0; $('busy').textContent = ''; }
}

// Changes are sent one at a time and in order. A waiting job is replaced by a newer one with
// the same key, so a held arrow key never builds up a backlog.
const jobs = [];
let running = null;
function change(run, key = null) {
  const last = jobs.at(-1);
  if (key && last?.key === key) { last.run = run; return last.promise; }
  const job = { run, key };
  job.promise = new Promise((resolve, reject) => Object.assign(job, { resolve, reject }));
  jobs.push(job);
  if (!running) running = drain();
  return job.promise;
}
async function drain() {
  busy(1);
  while (jobs.length) {
    const job = jobs.shift();
    try {
      const doc = await job.run();
      applyState(doc);
      job.resolve(doc);
    } catch (e) {
      // Without a field the input itself was fine, so the session may have changed anyway.
      if (e.kind === 'rejected' && !e.field) await refresh();
      job.reject(e);
    }
  }
  running = null;
  busy(-1);
}
const post = (path, json = {}, key) => change(() => call('POST', path, { json }), key);
const settled = async () => { while (running) await running; };

async function refresh() {
  try { applyState(await call('GET', 'state')); }
  catch (e) { if (!(e instanceof ApiError)) throw e; }
}

// ---- fields ---------------------------------------------------------------------------

const fields = new Set();
const NUMBER = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;
let errorId = 0, stepRuns = 0;

/** An input bound to a server value. Typed text is never overwritten until it is accepted. */
class Field {
  constructor(input, { get, send, errors, text = false, format = String, steps = null, hint = '' }) {
    Object.assign(this, { input, get, send, text, format, hint });
    this.dirty = false; this.pending = 0; this.failed = false;
    this.steps = steps;
    this.error = el('p', { className: 'error', id: `err-${++errorId}`, hidden: true });
    this.error.setAttribute('role', 'alert');
    (errors ?? input.parentElement).append(this.error);
    input.addEventListener('input', () => { this.dirty = true; this.failed = false; });
    input.addEventListener('blur', () => { if (!this.failed) this.commit(); });
    input.addEventListener('keydown', e => {
      if (e.key === 'Enter') { e.preventDefault(); this.commit(); }
      else if (e.key === 'Escape' && (this.dirty || this.failed)) { e.stopPropagation(); this.revert(); input.select(); }
      else if (steps && (e.key === 'ArrowUp' || e.key === 'ArrowDown') && !e.altKey && !e.ctrlKey && !e.metaKey) {
        e.preventDefault(); this.step(e.key === 'ArrowUp' ? 1 : -1);
      }
    });
    if (steps) input.addEventListener('wheel', e => {
      if (document.activeElement !== input || !e.deltaY || e.ctrlKey) return;
      e.preventDefault(); this.step(e.deltaY < 0 ? 1 : -1);
    }, { passive: false });
    fields.add(this);
  }

  remove() { fields.delete(this); }

  /** The typed value, or undefined after showing why it is not valid. */
  read() {
    const t = this.input.value.trim();
    if (this.text) return t;
    const s = t.replace(/[−–]/g, '-'), v = Number(s);
    if (NUMBER.test(s) && Number.isFinite(v)) return v;
    this.fail(/^[^,]*\d,\d[^,]*$/.test(s) ? 'Use a point, not a comma, for decimals.' : 'Enter a number.');
    return undefined;
  }

  commit() {
    if (!this.dirty) return;
    const v = this.read();
    if (v === undefined) return;
    if (v === this.get() && !this.pending) this.revert(); else this.put(v);
  }

  async put(v, key = null) {
    const typed = this.input.value;
    this.pending++;
    try {
      await this.send(v, key);
      if (this.input.value === typed) this.dirty = false;
      this.fail(null);
    } catch (e) {
      // If the text has changed since, the newer value gets its own answer.
      if (this.input.value === typed) { this.dirty = true; this.fail(e.message); }
    } finally {
      this.pending--;
      this.sync();
    }
  }

  step(sign) {
    const from = this.dirty || this.pending ? this.read() : this.get();
    if (from === undefined || from === null) return;
    this.input.value = String(this.steps(from, sign));
    // Steps in quick succession are one undo step.
    const now = performance.now();
    if (!(now - this.stepped < 1000)) this.run = `step-${++stepRuns}`;
    this.stepped = now;
    this.put(Number(this.input.value), this);
  }

  fail(message) {
    this.failed = !!message;
    this.error.hidden = !message;
    this.error.textContent = message ?? '';
    if (message) {
      this.input.setAttribute('aria-invalid', 'true');
      this.input.setAttribute('aria-describedby', this.error.id);
    } else {
      this.input.removeAttribute('aria-invalid');
      this.input.removeAttribute('aria-describedby');
    }
  }

  revert() { this.dirty = false; this.fail(null); this.sync(); }

  sync() {
    if (this.dirty || this.pending || this.failed) return;
    const v = this.get(), s = v === null || v === undefined ? '' : this.format(v);
    if (this.input.value === s && this.synced) return;
    this.synced = true;
    this.input.value = s;
    this.input.title = s.length > 12 ? s : this.hint;         // long values do not fit in the box
  }
}

const merged = field => field ? { merge: field.run } : {};

let zeroStep = 1e-6;
/** One step of a value. Up then down returns to the start, also from zero. */
function stepValue(v, sign) {
  const s = $('step').value, tidy = x => Number(x.toPrecision(15)) || 0;
  if (!s.endsWith('%')) return tidy(v + sign * Number(s));
  if (v === 0) return sign * zeroStep;
  if (v * sign < 0 && Math.abs(v) <= zeroStep * (1 + 1e-9)) return 0;
  const k = 1 + parseFloat(s) / 100;
  return tidy(v * sign > 0 ? v * k : v / k);
}
new Field($('zero-step'), {
  get: () => zeroStep, errors: $('zero-label').parentElement, format: v => v < 0.001 ? v.toExponential() : String(v),
  send: async v => { if (!(v > 0)) throw new Error('Enter a number above 0.'); zeroStep = v; },
});
$('step').onchange = () => { $('zero-label').hidden = !$('step').value.endsWith('%'); };

// ---- state ----------------------------------------------------------------------------

let S = null;                             // the newest state document
let epoch = 0;                            // changes when frequencies change meaning
let savedRevision = Number(sessionStorage.getItem('specnu-saved') ?? 0);
let seriesSlot = new Map();               // data set id -> colour slot, kept while it is loaded

function applyState(doc, force = false) {
  if (S && !force && doc.revision < S.revision) return;
  const old = S, s = doc.state;
  if (force && (!old || doc.revision < old.revision)) {       // a new page or a new server
    if (doc.revision < savedRevision) setSaved(0);
    lastLoaded = ''; loadedRevision = -1;
  }
  S = doc;
  if (!old || signature(old) !== signature(doc)) build();

  plot.full = [doc.stats.full_lo, doc.stats.full_hi];
  let showAll = !old;
  if (old && old.state.units !== s.units) {
    const f = PER_WAVENUMBER[s.units] / PER_WAVENUMBER[old.state.units];
    plot.rescale(f);
    zeroStep = Number((zeroStep * f).toPrecision(3));
    epoch++;
    bounds.clear(); plot.highlight = null;
    if (lw.width) lw.width = Number((lw.width * f).toPrecision(6));
    if (levelDiagram.B !== null) { levelDiagram.B *= f; levelB.revert(); }
  }
  const other = !!old && old.state.band.id !== s.band.id;       // another band is selected
  if (other) { for (const f of [...built, ...bandFields]) f.revert(); plot.highlight = null; }
  const shown = currentData(doc), before = old && currentData(old);
  if (shown?.id !== before?.id) for (const f of dataFields) f.revert();     // another tab
  if (old && (old.state.mode !== s.mode || !other && old.state.model !== s.model)) { epoch++; showAll = true; bounds.clear(); plot.highlight = null; }
  if (old && (other || old.state.model !== s.model)) $('constant-filter').value = '';
  if (old && old.state.model !== s.model) { table.filter = { ground: '', excited: '', lines: '' }; table.sort = {}; filterField.revert(); }
  const ids = new Set(doc.datasets.map(d => d.id));
  seriesSlot = new Map([...seriesSlot].filter(([id]) => ids.has(id)));
  for (const d of doc.datasets) {
    if (seriesSlot.has(d.id)) continue;
    const used = new Set(seriesSlot.values());
    seriesSlot.set(d.id, [1, 2, 3, 4, 5].find(k => !used.has(k)) ?? 'other');
  }
  if (old && shown && (shown.id !== before?.id || shown.x_min !== before.x_min) && (shown.x_max < plot.lo || shown.x_min > plot.hi)) showAll = true;
  plot.units = UNIT[s.units];
  plot.hasData = !!shown;
  plot.assignments = doc.assignments;
  plot.linkShift = 0;
  if (plot.view) plot.view.data = plot.view.data.filter(d => d.id === shown?.id);
  if (!doc.assignments.some(a => a.id === plot.selected)) plot.selected = null;

  for (const f of fields) f.sync();
  for (const c of document.querySelectorAll('[data-vary]')) if (!c.pending) c.checked = isVaried(c);
  document.body.classList.toggle('rotational', s.mode === 'rotational');
  $('units').value = s.units; $('mode').value = s.mode; $('model').value = s.model;
  for (const u of document.querySelectorAll('[data-unit]')) u.textContent = UNIT[s.units];
  $('undo').disabled = !doc.can_undo; $('redo').disabled = !doc.can_redo;
  $('snap').disabled = $('overlay').disabled = $('difference').disabled = !plot.hasData;
  if (assigning) setSnap();
  document.title = s.title ? `${s.title} – specnu` : 'specnu';
  $('line-count').textContent = doc.stats.n_lines.toLocaleString('en');
  $('rms').textContent = doc.stats.rms === null ? '–' : `${sig(doc.stats.rms)} ${UNIT[s.units]}`;
  showUnsaved(); showWarnings(); showViews(); showBands(); showData(); showAssignments(); showFit(); showTable();
  if (showAll) resetView();
  showView();
  plot.draw();
  loadView();
  showConstants();
  loadDiagram();
}

/** The data set shown with the simulation, or undefined. */
const currentData = (doc = S) => doc?.datasets.find(d => d.current);
const isVaried = c => c.dataset.state === 'te' ? S.state.vary.te : S.state.vary[c.dataset.state].includes(c.dataset.vary);
const signature = d => JSON.stringify([d.state.model, d.model.constants, Object.keys(d.state.params), d.models, d.bands.length > 1]);
function resetView() { plot.hist = []; plot.at = -1; plot.view = null; plot.showFull(); }

/** Three significant digits, without an exponent where that stays short. */
function sig(v) {
  const a = Math.abs(v);
  if (!a) return '0';
  if (a < 1e-6 || a >= 1e6) return minus(v.toExponential(2));
  return fixed(v, Math.min(12, Math.max(0, 2 - Math.floor(Math.log10(a)))));
}

const unsaved = () => S.revision !== savedRevision;
function setSaved(rev) { savedRevision = rev; sessionStorage.setItem('specnu-saved', rev); }
function showUnsaved() { $('unsaved').hidden = !unsaved(); }

function showWarnings() {
  const box = $('warnings'), key = JSON.stringify(S.stats.warnings);
  if (box.dataset.key === key) return;
  box.dataset.key = key;
  box.replaceChildren(...S.stats.warnings.map(t => el('p', {}, t)));
}

// ---- inputs ---------------------------------------------------------------------------

const PARAMS = {                          // label, unit ('unit' = session unit), help
  temperature: ['Temperature', 'K', ''],
  jmax: ['J max', '', 'Highest J calculated'],
  doppler: ['Doppler HWHM', 'unit', 'Gaussian half width at half maximum'],
  lorentz: ['Lorentz HWHM', 'unit', 'Lorentzian half width at half maximum'],
  lorentz_j: ['Lorentz × J′', 'unit', 'Added to the Lorentz half width for every unit of the upper J'],
  lorentz_jj: ['Lorentz × J′(J′+1)', 'unit', 'Added to the Lorentz half width, times J′(J′+1) of the upper level'],
  saturation: ['Saturation', '/D²', 'Strong lines get wider and lower: the half width grows by √(1 + G), where G is this number times the line strength in debye² divided by the number of M components of the lower level. 0 turns it off.'],
  weight: ['Weight', '', 'Amount of this isotopologue, or anything else that scales the band'],
  energy: ['Energy of lower state', 'unit', 'How far the lower state lies above that of the first band. It sets the Boltzmann factor of a hot band; 0 for another isotopologue.'],
  species: ['Species', '', 'Bands with the same number belong to one molecule and share its partition function. Give each isotopologue its own number.'],
  cutoff: ['Cutoff', '× strongest', 'Lines weaker than this fraction of the strongest are left out'],
  ...Object.fromEntries([0, 1, 2, 3].map(i => [`spin_${i + 1}`, ['', '', 'Nuclear-spin weight of these levels. Only the ratios matter.']])),
  mu_a: ['Dipole μa', 'D', ''], mu_b: ['Dipole μb', 'D', ''], mu_c: ['Dipole μc', 'D', ''],
};
const FITTABLE = ['energy', 'parameter'];    // kinds of constants that the line fit can change
const OWN = /^(mu_|lorentz|spin_)/, MORE = ['saturation', 'lorentz_j', 'lorentz_jj'];
const built = [];                         // fields that belong to the current model

function textInput(label) {
  const i = el('input', { type: 'text', inputMode: 'decimal', autocomplete: 'off', spellcheck: false });
  i.setAttribute('aria-label', label);
  return i;
}

function fitTick(state, name, label) {
  const c = el('input', { type: 'checkbox', title: 'Fit this value', pending: 0 });
  c.dataset.state = state; c.dataset.vary = name;
  c.setAttribute('aria-label', `Fit ${label}`);
  c.onchange = async () => {
    const on = c.checked;
    c.pending++;
    // The list is made when the job runs, so ticks in quick succession do not undo each other.
    const vary = () => state === 'te' ? { te: on }
      : { [state]: [...S.state.vary[state].filter(n => n !== name), ...(on ? [name] : [])] };
    try { await change(() => call('POST', 'update', { json: { vary: vary() } })); } catch (e) { report(e); }
    if (!--c.pending) c.checked = isVaried(c);
  };
  return c;
}

function build() {
  for (const f of built.splice(0)) f.remove();
  let rows = [];
  const add = (label, help, cells) => {
    const errors = el('td', { colSpan: 3 }), tr = el('tr', {}, el('th', { scope: 'row', title: help }, label));
    for (const c of cells) {
      const input = textInput(c.label);
      tr.append(el('td', { className: c.state === 'excited' ? 'excited' : '', colSpan: c.span ?? 1 },
        el('div', { className: 'fitfield' }, c.kind && !FITTABLE.includes(c.kind) ? '' : fitTick(c.state, c.name, c.label), input)));
      built.push(new Field(input, { get: c.get, send: c.send, errors, steps: c.kind === 'count' ? (v, d) => Math.round(v) + d : stepValue }));
    }
    rows.push(tr, el('tr', {}, errors));
    return tr;
  };
  add('Te', 'Origin of the excited state', [{
    state: 'te', name: 'te', label: 'Te', span: 2, get: () => S.state.te, send: (te, key) => post('update', { te, ...merged(key) }, key),
  }]).classList.add('excited');
  const bodies = [el('tbody', {}, ...rows)], groups = new Map();
  for (const k of S.model.constants) groups.set(k.group, [...(groups.get(k.group) ?? []), k]);
  constantGroups = [];
  for (const [name, list] of groups) {
    rows = [];
    const found = list.map(k => [k, add(k.name, k.help, ['ground', 'excited'].map(st => ({
      state: st, name: k.name, kind: k.kind, label: `${k.name}, ${st} state`, get: () => S.state.constants[st][k.name],
      send: (v, key) => post('update', { constants: { [st]: { [k.name]: v } }, ...merged(key) }, key),
    })))]);
    const body = el('tbody', {}, ...rows), note = el('small', {});
    const toggle = el('button', { className: 'plain' }, el('i', {}), el('span', {}, name), note);
    const g = { name, list, found, body, note, toggle, head: el('tbody', { className: 'group-head' }, el('tr', {}, el('th', { colSpan: 3, scope: 'rowgroup' }, toggle))) };
    toggle.onclick = () => { groupOpen.set(groupKey(name), toggle.getAttribute('aria-expanded') !== 'true'); showConstants(); };
    constantGroups.push(g);
    bodies.push(g.head, body);
  }
  for (const b of [...$('constants').tBodies]) b.remove();
  $('constants').append(...bodies);
  const longest = Math.max(...S.model.constants.map(k => k.name.length));
  $('constants').querySelector('th').style.width = `max(34px, ${longest + 1}ch)`;

  const classes = S.model.spin_classes, spinOf = k => /^spin_\d$/.test(k) ? Number(k.slice(5)) - 1 : -1;
  const number = (k, get, send) => {
    const [name, unit, help] = PARAMS[k] ?? [k, '', ''], lim = S.param_limits?.[k];
    const label = spinOf(k) < 0 ? name : `Spin weight ${classes[spinOf(k)]}`;
    const input = el('input', { type: 'text', inputMode: 'decimal', autocomplete: 'off', spellcheck: false, id: `param-${k}` });
    const small = el('small', {}, unit === 'unit' ? '' : unit);
    if (unit === 'unit') small.dataset.unit = '';
    const box = el('div', {}, el('label', { title: help, htmlFor: input.id }, `${label} `, small), input);
    built.push(new Field(input, {
      get, send, steps: k === 'jmax' ? (v, d) => Math.max(0, Math.round(v) + d) : k === 'species' ? (v, d) => Math.max(1, v + d) : stepValue,
      hint: lim && lim[1] < 1e9 ? `${lim[0]} to ${lim[1]}` : '',
    }));
    return box;
  };
  const params = keys => keys.map(k => number(k, () => S.state.params[k], (v, key) => post('update', { params: { [k]: v }, ...merged(key) }, key)));
  const several = S.bands.length > 1, shown = Object.keys(S.state.params).filter(k => spinOf(k) < classes.length && !MORE.includes(k));
  $('params').replaceChildren(...params(shown.filter(k => !several || !OWN.test(k))));
  $('own-params').replaceChildren(...params(shown.filter(k => several && OWN.test(k))));
  $('own-heading').hidden = !several;
  $('more-params').replaceChildren(...params(MORE));
  if (MORE.some(k => S.state.params[k])) $('more').open = true;
  $('band-numbers').replaceChildren(...['weight', 'energy', 'species'].map(k => number(k, () => S.state.band[k],
    (v, key) => post('update', { band: { [k]: v }, ...merged(key) }, key))));
  const families = new Map();
  for (const m of S.models) families.set(m.family, [...(families.get(m.family) ?? []), el('option', { value: m.name }, m.title || m.name)]);
  $('model').replaceChildren(...[...families].map(([label, list]) => el('optgroup', { label }, ...list)));
  $('model-label').hidden = S.models.length < 2;
}

// Constants come in groups that open and close: a model can have dozens, most of them 0.
let constantGroups = [];                  // of the current model
const groupOpen = new Map();              // model/group -> open, as chosen by the user
const groupKey = name => `${S.state.model}/${name}`;
const MANY_CONSTANTS = 12;

function showConstants() {
  const rot = S.state.mode === 'rotational', states = rot ? ['ground'] : ['ground', 'excited'];
  const many = S.model.constants.length >= MANY_CONSTANTS && constantGroups.length > 1;
  $('constant-filter-label').hidden = S.model.constants.length < 2 * MANY_CONSTANTS;
  const words = many ? $('constant-filter').value.trim().toLowerCase().split(/\s+/).filter(Boolean) : [];
  let seen = 0, hits = 0;
  for (const g of constantGroups) {
    const ticked = g.list.filter(k => states.some(st => S.state.vary[st].includes(k.name))).length;
    const set = g.list.filter(k => states.some(st => S.state.constants[st][k.name])).length;
    // Open from the start: what is in use, and the first few.
    seen += g.list.length;
    const usual = !!set || !!ticked || seen <= 10;
    const open = !many || words.length > 0 || (groupOpen.get(groupKey(g.name)) ?? usual);
    let n = 0;
    for (const [k, tr] of g.found) {
      const show = words.every(w => `${k.name} ${k.help} ${g.name}`.toLowerCase().includes(w));
      tr.hidden = tr.nextElementSibling.hidden = !show;
      n += show;
    }
    hits += n;
    g.head.hidden = !many || !n;
    g.body.hidden = !open || !n;
    g.toggle.setAttribute('aria-expanded', open);
    const note = [set ? `${set} of ${g.list.length} set` : `${g.list.length}, all 0`, ...(ticked ? [`${ticked} fitted`] : [])].join(', ');
    if (g.note.textContent !== note) g.note.textContent = note;
  }
  $('constant-filter').setAttribute('aria-invalid', !!words.length && !hits);
}
$('constant-filter').oninput = () => { if (S) showConstants(); };
$('constant-filter').onkeydown = e => { if (e.key === 'Escape') { e.stopPropagation(); e.target.value = ''; showConstants(); } };

// ---- bands ----------------------------------------------------------------------------

const bandFields = [new Field($('band-name'), { text: true, get: () => S?.state.band.name, send: name => post('update', { band: { name } }) })];
const bandPath = id => `band/${encodeURIComponent(id)}`;
const currentBand = () => S.bands.find(b => b.id === S.state.band.id);

function showBands() {
  const list = $('bands'), now = S.state.band.id, key = JSON.stringify([S.bands, now]);
  if (list.dataset.key === key) return;
  list.dataset.key = key;
  list.hidden = $('band').hidden = S.bands.length < 2;
  const held = list.contains(document.activeElement) && document.activeElement.dataset.id;
  list.replaceChildren(...S.bands.map(b => {
    const on = el('input', { type: 'checkbox', checked: b.on, title: 'Include in the spectrum and the fits' });
    const name = el('button', { className: 'plain', title: 'Edit this band' }, b.title);
    const drop = el('button', { className: 'plain', title: 'Remove' }, '×');
    on.setAttribute('aria-label', `Include ${b.title}`); drop.setAttribute('aria-label', `Remove ${b.title}`);
    name.setAttribute('aria-pressed', b.id === now); name.dataset.id = b.id;
    on.onchange = () => post(bandPath(b.id), { on: on.checked }).catch(e => { on.checked = !on.checked; report(e); });
    name.onclick = () => selectBand(b.id);
    drop.onclick = () => change(() => call('DELETE', bandPath(b.id))).then(() => say(`${b.title} removed. Undo brings it back.`)).catch(report);
    return el('li', { className: `${b.id === now ? 'sel' : ''} ${b.on ? '' : 'off'}` }, on, name,
      el('small', {}, b.assigned ? `${b.assigned} assigned` : ''), drop);
  }));
  if (held) [...list.querySelectorAll('button')].find(b => b.dataset.id === held)?.focus();
  $('band-name').placeholder = currentBand().title;
  for (const menu of document.querySelectorAll('[data-share]')) {
    const st = menu.dataset.share, me = currentBand();
    menu.replaceChildren(el('option', { value: '' }, 'its own'), ...S.bands.filter(b => b.id !== now && b.model === me.model)
      .map(b => el('option', { value: b.id }, `same as ${b.title}`)));
    menu.value = me.share[st][0] ?? '';
  }
}

async function selectBand(id) {
  if (assigning) stopAssign();
  try { await post(bandPath(id), { select: true }); } catch (e) { report(e); }
}
for (const menu of document.querySelectorAll('[data-share]')) menu.onchange = async () => {
  try { await post('update', { band: { share: { [menu.dataset.share]: menu.value } } }); }
  catch (e) { $('bands').dataset.key = ''; showBands(); report(e); }
};
$('add-band').onclick = () => {
  if (S) post('bands').then(() => { say('Added a copy of the band. Change its constants, or share a state.'); $('band-name').focus(); }).catch(report);
};

new Field($('title'), { text: true, get: () => S?.state.title, send: title => post('update', { title }) });

for (const k of ['units', 'mode', 'model']) $(k).onchange = async e => {
  const value = e.target.value;
  if (k === 'model' && S.assignments.length && await ask(S.bands.length > 1 ? `Change the model of ${currentBand().title}?` : 'Change the model?',
    ['The assignments name levels of the current model and will be removed. Constants that both models have are kept. You can undo this.'],
    [['Cancel', ''], ['Change model', 'yes', true]]) !== 'yes') { e.target.value = S.state.model; return; }
  try {
    const doc = await post('update', { [k]: value });
    const now = doc.adjusted, axis = now?.dipole && Object.entries(now.dipole).find(([, v]) => v)[0].slice(-1);
    const done = [...(axis ? [`the dipole is now along ${axis}`] : []), ...(now?.constants ? ['the constants are the defaults of the model'] : [])].join(' and ');
    if (k === 'model') say(done ? `${done[0].toUpperCase()}${done.slice(1)}: the model has no lines with the former ones.` : '');
  } catch (err) { if (S) e.target.value = S.state[k]; report(err); }
};

const undoRedo = kind => { if (S?.[`can_${kind}`]) post(kind).catch(report); };
$('undo').onclick = () => undoRedo('undo');
$('redo').onclick = () => undoRedo('redo');

// ---- plot -----------------------------------------------------------------------------

const canvas = document.querySelector('#plot canvas');
const plot = new Plot(canvas, {
  range: () => { if (S) { hideNear(); showView(); loadView(); if (view === 'fortrat') chart.draw(); } },
  hover: (f, x, y) => { if (S) showTip(f, x, y); },
  click: (f, x, y) => { if (S) assigning ? assign(f) : openNear(f, x, y); },
  dblclick: async () => {
    if (!S || assigning) return;
    const lines = await nearRequest;              // of the click that came with it
    // Lines too weak to see count as empty space, or a dense spectrum would have none.
    if (lines && !lines.some(l => l.intensity > 0.01 * plot.range.stick)) plot.showFull();
  },
  dragstart: () => hideNear(),
  shift: moveOrigin,
  lock: on => { $('lock').checked = on; },
  menu: (f, x, y, hit, cx, cy) => { if (S && performance.now() - menuOpened > 500) plotMenu(f, x, y, hit, cx, cy); },
});
plot.seriesColor = id => plot.colors[`data-${seriesSlot.get(id) ?? 'other'}`];

function theme() {
  const c = getComputedStyle(document.documentElement), names = ['ink', 'muted', 'grid', 'axis', 'surface', 'sim',
    'data-1', 'data-2', 'data-3', 'data-4', 'data-5', 'data-other'];
  plot.colors = Object.fromEntries(names.map(n => [n, c.getPropertyValue(`--${n}`).trim()]));
  plot.colors.accent = plot.colors.ink;
  plot.font = `12px ${c.fontFamily}`;
  plot.draw();
  chart.colors = { ...plot.colors, select: c.getPropertyValue('--select').trim() }; chart.font = plot.font; chart.draw();
}
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', theme);

// One view request at a time. If the range or revision has moved on when it returns, the
// newest is requested; anything in between is never sent.
let loading = false, lastLoaded = '', loadedRevision = -1;
function wantedView() {
  const span = plot.hi - plot.lo;
  const query = { lo: plot.lo - span * OVERSCAN, hi: plot.hi + span * OVERSCAN,
                  bins: Math.min(4000, Math.round(plot.width * (1 + 2 * OVERSCAN) * Math.min(plot.dpr, 2))),
                  difference: plot.difference ? 1 : 0 };
  return { query, key: JSON.stringify([S.revision, epoch, query]) };
}
async function loadView() {
  if (loading || !S || !plot.w || view === 'levels' || view === 'loomis') return;
  const { query, key } = wantedView(), at = epoch;
  if (key === lastLoaded) return;
  loading = true; busy(1);
  let online = true;
  try {
    const v = await call('GET', 'view', { query });
    if (at === epoch && v.revision >= loadedRevision) {
      loadedRevision = v.revision;
      plot.shift = plot.linkShift;
      if (assigning) {
        const i = v.lines.label.indexOf(fullLabel(assigning));
        plot.highlight = i < 0 ? null : v.lines.freq[i];
      }
      v.data = v.data.filter(d => d.id === currentData()?.id);
      plot.setView(v);
      if (view === 'fortrat') chart.draw();
    }
    lastLoaded = key;
    if (v.revision > S.revision) refresh();          // changed from Python or another window
  } catch (e) {
    online = e.kind === 'rejected';
    lastLoaded = online ? key : '';
    if (online) plot.setView(null);                  // the state's warnings say why
  }
  loading = false; busy(-1);
  showView();
  if (online) loadView();
}

function showView() {
  if (!S) return;
  loField.sync(); hiField.sync();
  $('back').disabled = !plot.canStep(-1); $('forward').disabled = !plot.canStep(1);
  if (view !== 'spectrum') { showDiagram(); return; }
  const l = plot.view?.lines, more = l && l.total > l.freq.length;
  const cur = currentData();
  const legend = [['sim', plot.simulation ? 'Simulated' : 'Simulated (hidden)'], ...(cur ? [[`data-${seriesSlot.get(cur.id)}`, cur.name]] : [])];
  const rest = plot.showsDifference && plot.view.difference;
  if (rest) legend.push(['muted', rest.scale > 0 ? `Measured − simulated, rms ${sig(rest.rms)}` : 'Measured − simulated: nothing in common, move the simulation first']);
  showLegend(legend, more ? `strongest ${l.freq.length} of ${l.total.toLocaleString('en')} lines drawn` : '');
  const inView = (a, b) => b >= plot.lo && a <= plot.hi, st = S.stats;
  const any = (st.n_lines && inView(st.freq_min, st.freq_max)) || cur && inView(cur.x_min, cur.x_max);
  $('empty').hidden = !!any;
  $('empty').textContent = st.n_lines || cur ? 'Nothing in this range. Full range shows everything.'
    : 'No lines to show. Import data, or change the constants and parameters.';
}

/** Coloured names above the plot, and a remark. */
function showLegend(legend, remark = '') {
  const key = JSON.stringify([legend, remark]);
  if ($('legend').dataset.key === key) return;
  $('legend').dataset.key = key;
  $('legend').replaceChildren(...legend.map(([c, name]) => {
    const swatch = el('i', { className: 'swatch' });
    swatch.style.background = `var(--${c})`;
    return el('span', { title: name }, swatch, el('b', {}, name));
  }), ...(remark ? [el('span', { className: 'remark' }, remark)] : []));
}

const decimals = () => freqDecimals(plot.perPixel);
const showFreq = f => f.toFixed(Math.max(1, decimals()));
const edgeField = (id, get, range) => new Field($(id), {
  get, errors: document.querySelector('.range'), format: v => v.toFixed(decimals()),
  send: async v => {
    const [a, b] = range(v);
    if (!(b > a)) throw new Error('The second value must be higher than the first.');
    plot.setRange(a, b);
  },
});
const loField = edgeField('range-lo', () => plot.lo, v => [v, plot.hi]);
const hiField = edgeField('range-hi', () => plot.hi, v => [plot.lo, v]);

function showTip(f, x, y) {
  const tip = $('tip');
  $('cursor').textContent = f === null ? '–' : `${showFreq(f)} ${UNIT[S.state.units]}`;
  tip.hidden = f === null || !$('near').hidden;
  if (tip.hidden) return;
  tip.replaceChildren(el('div', {}, showFreq(f)),
    ...plot.nearest(f).map(l => el('div', {}, `${l.label}  ${showFreq(l.freq)}`)));
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = `${x + 14 + w > plot.w ? Math.max(0, x - 14 - w) : x + 14}px`;
  tip.style.top = `${y + 14 + h > plot.h ? Math.max(0, y - 10 - h) : y + 14}px`;
}

async function moveOrigin(d) {
  const back = () => { plot.shift = plot.linkShift = 0; plot.draw(); };
  if (S.state.mode === 'rotational') { back(); say('There is no Te in rotational mode.'); return; }
  const te = Number((S.state.te + d).toFixed(decimals()));
  try { await post('update', { te }); say(`Te moved to ${te}.`); } catch (e) { back(); report(e); }
}

$('back').onclick = () => plot.step(-1);
$('forward').onclick = () => plot.step(1);
const zoomBy = k => view === 'levels' || view === 'loomis' ? diagrams[view].zoom(k) : plot.zoom(k);
$('zoom-in').onclick = () => zoomBy(0.5);
$('zoom-out').onclick = () => zoomBy(2);
$('full').onclick = () => view === 'spectrum' ? plot.showFull() : diagrams[view].reset();
$('sticks').onchange = e => { plot.sticks = e.target.checked; plot.draw(); };
$('overlay').onchange = e => { plot.overlay = e.target.checked; plot.draw(); };
$('difference').onchange = e => { plot.difference = e.target.checked; showView(); plot.draw(); loadView(); };
$('lock').onchange = e => { plot.locked = e.target.checked; plot.draw(); };

// ---- the other views: energy levels, Fortrat diagram, Loomis-Wood plot -------------------

let view = 'spectrum';
const chart = new Chart($('diagram'), {
  hover: (lines, x, y) => showLinesTip(lines, x, y),
  dragstart: () => { closeMenu(false); $('tip').hidden = true; },
});
const levelDiagram = new LevelDiagram(chart, { select: pickLevel });
const fortrat = new FortratDiagram(chart, plot, { pick: pickPoint });
const loomis = new LoomisWood(chart, plot, {
  rows: () => {
    const rows = loomis.doc?.rows ?? [], [from, n] = loomis.wanted;
    if (rows.slice(Math.max(0, Math.floor(loomis.scroll)), from + n - 2).some(r => !r.trace)) lw.first = from;
    loadDiagram();
  },
  width: w => { lw.width = w && Number(w.toPrecision(3)); loadDiagram(); widthField.sync(); },
  assign: assignRow,
  remove: row => row.band && row.band !== S.state.band.id ? say(`${row.label} belongs to ${row.band_name}. Select that band to remove it.`)
    : removeAssignment(row.assigned.id, row.label),
  menu: rowMenu,
});
const diagrams = { levels: levelDiagram, fortrat, loomis };
const lw = { series: '', width: null, first: 0 };        // what the Loomis-Wood plot asks for
const VIEW_LABELS = {
  levels: 'Energy level diagram. Arrow keys move it, plus and minus zoom, Home shows everything. The Levels tab lists the same levels.',
  fortrat: 'Fortrat diagram: J against line position. Left and right pan, plus and minus zoom. The Levels tab lists the same lines.',
  loomis: 'Loomis–Wood plot. Up and down choose the row, left and right move the cursor, Enter assigns the peak there, Delete removes the assignment of the row.',
};
theme();

function setView(name) {
  if (!VIEW_LABELS[name]) name = 'spectrum';
  if (assigning) stopAssign();
  hideNear(); closeMenu(false); $('tip').hidden = true;
  const held = document.activeElement === canvas || document.activeElement === $('diagram');
  view = name;
  sessionStorage.setItem('specnu-view', name);
  document.querySelector(`[name=view][value=${name}]`).checked = true;
  for (const e of document.querySelectorAll('[data-for]')) e.hidden = !e.dataset.for.split(' ').includes(name);
  canvas.hidden = name !== 'spectrum'; $('diagram').hidden = name === 'spectrum';
  if (name !== 'spectrum') $('diagram').setAttribute('aria-label', VIEW_LABELS[name]);
  $('full').textContent = name === 'levels' || name === 'loomis' ? 'Reset' : 'Full range';
  $('full').title = name === 'loomis' ? 'The usual width, from the first row (Home)' : 'Show everything (Home or double-click)';
  chart.show(diagrams[name] ?? null);
  if (held) (name === 'spectrum' ? canvas : $('diagram')).focus({ preventScroll: true });
  if (S) { showView(); plot.draw(); loadView(); loadDiagram(); }
}
for (const r of document.querySelectorAll('[name=view]')) r.onchange = () => setView(r.value);

// As for the spectrum: one request at a time, and the newest wins.
let diagramLoading = false, diagramLoaded = '', diagramError = '';
function wantedDiagram() {
  const query = view !== 'loomis' ? {} : {
    series: lw.series, first: lw.first, count: loomis.wanted[1], bins: clamp(Math.round(chart.w / 50) * 50, 100, 1000),
    ...(lw.width ? { width: lw.width } : {}) };
  return { path: view === 'loomis' ? 'loomis-wood' : view, query, key: JSON.stringify([S.revision, view, query]) };
}
async function loadDiagram() {
  if (!S || view === 'spectrum' || diagramLoading || !chart.w) return;
  const { path, query, key } = wantedDiagram(), now = view;
  if (key === diagramLoaded) return;
  diagramLoading = true; busy(1);
  let online = true;
  try {
    const d = await call('GET', `diagram/${path}`, { query });
    diagramLoaded = key; diagramError = '';
    if (now === view && d.revision >= S.revision) {
      if (now === 'levels') { levelDiagram.set(d, UNIT[S.state.units]); showLevelOptions(d); }
      else if (now === 'fortrat') fortrat.set(d);
      else {
        // What was asked for may be gone: then it is the strongest series, from its first row.
        if (d.chosen !== query.series) Object.assign(lw, { series: d.chosen ?? '', first: d.first });
        loomis.snap = $('snap').checked && !!d.data;
        loomis.set(d, d.data ? `data-${seriesSlot.get(d.data)}` : 'sim');
        diagramLoaded = wantedDiagram().key;
        showSeries(d);
      }
    }
    if (d.revision > S.revision) refresh();
  } catch (e) {
    online = e.kind === 'rejected';
    if (!online && !(e instanceof ApiError)) { diagramLoading = false; busy(-1); throw e; }
    diagramLoaded = online ? key : '';
    diagramError = online ? e.message : '';
  }
  diagramLoading = false; busy(-1);
  showDiagram();
  if (online) loadDiagram();
}

/** Legend, hints and messages that belong to the diagram on screen. */
function showDiagram() {
  const doc = diagrams[view].doc, cur = currentData();
  let empty = diagramError, legend = [], remark = '';
  if (view === 'levels' && doc) {
    const cut = doc.states.find(s => s.total > s.E.length);
    remark = `Click a level to see its transitions.${cut ? ` The ${cut.E.length.toLocaleString('en')} levels of lowest J, of ${cut.total.toLocaleString('en')}, are drawn.` : ''}`;
  } else if (view === 'fortrat' && doc) {
    const branches = new Map(doc.series.map(s => [s.dJ, s.branch]));
    legend = [...branches].sort((a, b) => a[0] - b[0]).slice(0, 7).map(([dJ, name]) => [branchColor(dJ), `${name} branch`]);
    remark = `Click a point to follow its branch.${doc.total > doc.freq.length ? ` The ${doc.freq.length.toLocaleString('en')} strongest lines are drawn.` : ''}`;
    if (!doc.total) empty ||= 'No lines to show. Change the constants and parameters.';
  } else if (view === 'loomis' && doc) {
    legend = [cur ? [`data-${seriesSlot.get(cur.id)}`, cur.name] : ['sim', 'Simulated']];
    remark = cur ? 'Click a peak to assign it to the line of its row. Dots are assigned lines.' : 'The rows show the simulation. Import a measured spectrum to assign its peaks.';
    if (!doc.rows.length) empty ||= 'No lines to show. Change the constants and parameters.';
  }
  showLegend(legend, remark);
  $('empty').textContent = empty;
  $('empty').hidden = !empty;
}

function showLinesTip(lines, x, y) {
  const tip = $('tip');
  tip.hidden = !lines || !$('menu').hidden;
  if (view === 'fortrat') $('cursor').textContent = lines ? `${showFreq(plot.freq(x))} ${UNIT[S.state.units]}` : '–';
  if (tip.hidden) return;
  tip.replaceChildren(...lines.map(t => el('div', {}, t)));
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = `${x + 14 + w > chart.w ? Math.max(0, x - 14 - w) : x + 14}px`;
  tip.style.top = `${y + 14 + h > chart.h ? Math.max(0, y - 10 - h) : y + 14}px`;
}

// Energy levels
function showLevelOptions(d) {
  const fill = (menu, names, value) => {
    const key = JSON.stringify(names);
    if (menu.dataset.key !== key) { menu.dataset.key = key; menu.replaceChildren(...names.map(n => el('option', { value: n }, n))); }
    menu.value = value;
  };
  fill($('level-axis'), Object.keys(d.states[0].axes), levelDiagram.axis);
  fill($('level-group'), d.groups, levelDiagram.group);
  $('level-group-label').hidden = !d.groups.length;
}
$('level-axis').onchange = e => levelDiagram.option('axis', e.target.value);
$('level-group').onchange = e => levelDiagram.option('group', e.target.value);
$('level-reduced').onchange = e => { $('level-b-label').hidden = !e.target.checked; levelDiagram.option('reduced', e.target.checked); };
const levelB = new Field($('level-b'), { text: true, get: () => levelDiagram.B ?? '', errors: $('level-b-label').parentElement, send: async t => {
  const s = t.replace(/[−–]/g, '-');
  if (t && !NUMBER.test(s)) throw new Error('Enter a number, or leave it empty.');
  levelDiagram.option('B', t ? Number(s) : null);
} });

const qnFilter = (qn, mark) => S.model.qn_names.map((n, i) => `${n}${mark}=${qn[i]}`).join(' ');
/** List the transitions of a level in the Levels tab. */
function listLinesOf(state, qn) {
  table.filter.lines = qnFilter(qn, state === 'ground' ? "''" : "'");
  $('table-kind').value = 'lines'; filterField.revert();
  if ($('panel-levels').hidden) showTab($('tab-levels')); else showTable();
}
async function pickLevel(state, qn, label) {
  listLinesOf(state, qn);
  const rot = S.state.mode === 'rotational', get = mark => call('GET', 'table/lines', { query: { filter: qnFilter(qn, mark), sort: 'int', descending: 1, limit: 300 } });
  try {
    const links = [];
    if (state === 'ground') links.push(...(await get("''")).rows.map(r => ({ state: rot ? 'ground' : 'excited', label: r.upper_label, intensity: r.intensity })));
    if (state === 'excited' || rot) links.push(...(await get("'")).rows.map(r => ({ state: 'ground', label: r.lower_label, intensity: r.intensity })));
    if (levelDiagram.selected?.[1] !== label || levelDiagram.selected[0] !== state) return;
    levelDiagram.links = links;
    chart.draw();
    say(links.length ? `${label}: ${links.length} transition${links.length === 1 ? '' : 's'}, listed in the Levels tab.` : `${label} has no transitions above the cutoff.`);
  } catch (e) { report(e); }
}

// Fortrat diagram
function pickPoint(p, x, y) {
  $('tip').hidden = true;
  const show = () => { setView('spectrum'); plot.centre(p.freq); };
  openMenu([
    ...(p.series ? [['Show this branch as a Loomis–Wood plot', () => { Object.assign(lw, { series: p.series.key, first: 0 }); setView('loomis'); }]] : []),
    ['Show this line in the spectrum', () => { show(); plot.highlight = p.freq; plot.draw(); }],
    ['Assign this line…', () => { show(); openNear(p.freq, plot.x(p.freq), 60); }],
    '-', [`Copy frequency ${showFreq(p.freq)}`, () => copyText(showFreq(p.freq))]], x, y, $('diagram'), p.series?.label ?? 'Line');
}

// Loomis-Wood plot
function showSeries(d) {
  const menu = $('series'), key = JSON.stringify([d.series.map(s => [s.key, s.label, s.n])]);
  if (menu.dataset.key !== key) {
    menu.dataset.key = key;
    const branches = new Map();
    for (const s of d.series) branches.set(s.branch, [...(branches.get(s.branch) ?? []), el('option', { value: s.key }, `${s.label} (${s.n})`)]);
    menu.replaceChildren(...[...branches].map(([b, list]) => el('optgroup', { label: `${b} branches, strongest first` }, ...list)));
  }
  menu.value = d.chosen ?? '';
  menu.title = d.series.find(s => s.key === d.chosen)?.label ?? '';
  $('series-prev').disabled = menu.selectedIndex <= 0;
  $('series-next').disabled = menu.selectedIndex >= menu.options.length - 1;
  widthField.sync();
}
function chooseSeries(key) { Object.assign(lw, { series: key, first: 0, width: null }); loadDiagram(); }
$('series').onchange = e => chooseSeries(e.target.value);
for (const [id, d] of [['series-prev', -1], ['series-next', 1]]) $(id).onclick = () => {
  const o = $('series').options[$('series').selectedIndex + d];
  if (o) chooseSeries(o.value);
};
const widthField = new Field($('lw-width'), { get: () => lw.width ?? loomis.doc?.width, errors: $('lw-width').closest('.options'),
  format: v => String(Number(v.toPrecision(4))),
  send: async v => { if (!(v > 0)) throw new Error('Enter a number above 0.'); lw.width = v; loadDiagram(); } });
$('lw-same').onchange = e => { loomis.same = e.target.checked; chart.draw(); };

async function assignRow(row, f, snap) {
  if (!currentData()) { say('Import a measured spectrum first. Then a click on a peak assigns it.'); return; }
  await putAssignment(row, f, snap, freqDecimals(2 * loomis.doc.width / (chart.right - chart.left)));
}
const removeAssignment = (id, label) => post('assignments/remove', { ids: [id] }).then(() => say(`${label} removed. Undo brings it back.`)).catch(report);
function rowMenu(row, f, x, y) {
  $('tip').hidden = true;
  const own = !row.band || row.band === S.state.band.id;
  openMenu([
    ...(currentData() ? [[`Assign ${row.label} here`, () => assignRow(row, f, loomis.snapWidth)]] : []),
    ...(row.assigned && own ? [[`Remove assignment ${row.label}`, () => removeAssignment(row.assigned.id, row.label)]] : []),
    ['Show this line in the spectrum', () => { setView('spectrum'); plot.centre(row.freq); plot.highlight = row.freq; plot.draw(); }]], x, y, $('diagram'), row.label);
}

// ---- lines at a position, assigning ---------------------------------------------------

let nearRequest = null, nearSeq = 0, assigning = null;
const fullLabel = l => l.band_name ? `${l.label}, ${l.band_name}` : l.label;

function hideNear() {
  nearSeq++;
  if ($('near').hidden) return;
  if ($('near').contains(document.activeElement)) canvas.focus({ preventScroll: true });
  $('near').hidden = true;
}

function openNear(f, x, y) {
  hideNear();
  const seq = nearSeq;
  nearRequest = call('GET', 'near', { query: { freq: f, tol: NEAR_PX * plot.perPixel } }).then(({ lines }) => {
    if (seq === nearSeq) { if (lines.length) listLines(lines, x, y); else say('No simulated line here.'); }
    return lines;
  }).catch(e => { report(e); return null; });
}

function listLines(lines, x, y) {
  const box = $('near'), only = lines.length === 1, top = S.stats.max_intensity || 1;
  const percent = r => `${r >= 0.1 ? (100 * r).toFixed(0) : Number((100 * r).toPrecision(1))}%`;
  const done = new Set(S.assignments.map(a => a.label));
  box.replaceChildren(
    el('p', {}, only ? 'Assign this line?' : `${lines.length}${lines.length >= 20 ? ' strongest' : ''} lines here. Choose one to assign.`),
    ...lines.map(l => {
      const b = el('button', { className: only ? 'only' : '', title: `Intensity ${l.intensity.toExponential(3)} cm/molecule` },
        el('span', {}, fullLabel(l) + ((!l.band || l.band === S.state.band.id) && done.has(l.label) ? ' (assigned)' : '')), el('span', {}, showFreq(l.freq)),
        el('small', {}, percent(l.intensity / top)));
      b.onclick = () => startAssign(l);
      return b;
    }));
  box.hidden = false; $('tip').hidden = true;
  box.style.left = `${Math.max(4, Math.min(x + 10, plot.w - box.offsetWidth - 4))}px`;
  box.style.top = `${Math.max(4, Math.min(y + 10, plot.h - box.offsetHeight - 4))}px`;
  (only ? box.lastElementChild : box).focus({ preventScroll: true });
}

$('near').addEventListener('keydown', e => {
  if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
  e.preventDefault();
  const b = [...$('near').querySelectorAll('button')], i = b.indexOf(document.activeElement);
  b.at(e.key === 'ArrowDown' ? (i + 1) % b.length : i < 0 ? -1 : i - 1).focus();
});

function startAssign(line) {
  hideNear();
  assigning = line;
  plot.assigning = true; plot.highlight = line.freq; setSnap();
  $('banner-text').textContent = `Click the measured peak for ${fullLabel(line)}`;
  showBanner(true);
  canvas.focus({ preventScroll: true });
}
function stopAssign() {
  assigning = null;
  plot.assigning = false; plot.highlight = null;
  showBanner(false);
}
function showBanner(on) {
  $('banner').hidden = !on; $('legend').hidden = on;
  document.body.classList.toggle('assigning', on);
  plot.draw();
}
function setSnap() { plot.snapPx = $('snap').checked && plot.hasData ? SNAP_PX : 0; plot.draw(); }
$('snap').onchange = setSnap;
$('cancel-assign').onclick = stopAssign;

async function assign(f) {
  const line = assigning, d = decimals(), clicked = Number(f.toFixed(d)), snap = plot.snapPx * plot.perPixel;
  stopAssign(); nearRequest = null;
  await putAssignment(line, clicked, snap, d);
}
async function putAssignment(line, f, snap, d) {
  const clicked = Number(f.toFixed(d));
  try {
    const doc = await post('assign', { lower: line.lower, upper: line.upper, observed: clicked, snap, ...(line.band ? { band: line.band } : {}) });
    const a = doc.assignments.find(q => `${q.lower}` === `${line.lower}` && `${q.upper}` === `${line.upper}`);
    if (!a) return;
    select(a.id, false);
    const moved = a.observed - clicked;
    say(`Assigned ${a.label} at ${a.observed.toFixed(d + 1)}${moved ? ` (clicked ${clicked}, snapped by ${signed(moved, d)})` : ''}.`);
  } catch (e) { report(e); }
}

// ---- assignments table ----------------------------------------------------------------

const rows = new Map();
let sort = 0;                             // 0 as assigned, 1 largest residual first, 2 smallest first

function select(id, centre = true) {
  plot.selected = id;
  const a = S.assignments.find(q => q.id === id);
  if (a && centre) { inSpectrum(); plot.centre(a.observed, a.residual ?? 0); }
  showAssignments();
  if (!centre) rows.get(id)?.tr.scrollIntoView({ block: 'nearest' });
  plot.draw();
}

/** A line was chosen in a table: show it where positions are on the axis. */
function inSpectrum() { if (view === 'levels' || view === 'loomis') setView('spectrum'); }

function makeRow(id) {
  const now = () => S.assignments.find(a => a.id === id), path = `assignment/${encodeURIComponent(id)}`;
  const use = el('input', { type: 'checkbox' }), label = el('button', { className: 'plain', title: 'Centre the plot on this line' });
  const input = textInput('Observed'), calc = el('td', { className: 'num' }), residual = el('td', { className: 'num' });
  const drop = el('button', { className: 'plain', title: 'Remove' }, '×');
  const unc = el('input', { type: 'text', inputMode: 'decimal', autocomplete: 'off', spellcheck: false, placeholder: 'default', className: 'unc' });
  const blend = el('input', { type: 'checkbox' });
  const tr = el('tr', {}, el('td', {}, use), el('td', {}, label), el('td', { className: 'num' }, input), calc, residual,
    el('td', { className: 'num' }, unc), el('td', {}, blend), el('td', {}, drop));
  use.onchange = () => post(path, { active: use.checked }).catch(e => { use.checked = !!now()?.active; report(e); });
  blend.onchange = () => post(path, { blend: blend.checked }).catch(e => { blend.checked = !!now()?.blend; report(e); });
  drop.onclick = () => post('assignments/remove', { ids: [id] }).catch(report);
  tr.onclick = e => { if (e.target === label || !e.target.closest('input, button')) select(id); };
  const field = new Field(input, { get: () => now()?.observed, send: v => post(path, { observed: v }) });
  const uncField = new Field(unc, { text: true, get: () => now()?.uncertainty ?? '', format: v => v === '' ? '' : minus(String(v)), send: t => {
    const v = Number(t.replace(/[−–]/g, '-'));
    if (t && !(NUMBER.test(t) && v > 0)) return Promise.reject(new Error('Enter a number above 0, or leave it empty.'));
    return post(path, { uncertainty: t ? v : null });
  } });
  return { tr, use, label, input, calc, residual, drop, field, unc, uncField, blend };
}

function showAssignments() {
  const list = [...S.assignments], size = a => a.residual === null ? -1 : Math.abs(a.residual);
  if (sort === 1) list.sort((a, b) => size(b) - size(a));
  if (sort === 2) list.sort((a, b) => (a.residual === null) - (b.residual === null) || size(a) - size(b));
  const ids = new Set(list.map(a => a.id));
  for (const [id, r] of rows) if (!ids.has(id)) { r.field.remove(); r.uncField.remove(); r.tr.remove(); rows.delete(id); }
  // Enough decimals for three digits of a typical residual.
  const sizes = list.map(size).filter(v => v > 0).sort((a, b) => a - b), mid = sizes[sizes.length >> 1] ?? 1e-4;
  const dec = Math.min(10, Math.max(2, 2 - Math.floor(Math.log10(mid))));
  const body = $('assignments').tBodies[0], set = (node, text) => { if (node.textContent !== text) node.textContent = text; };
  list.forEach((a, i) => {
    let r = rows.get(a.id);
    if (!r) rows.set(a.id, r = makeRow(a.id));
    r.use.checked = a.active;
    r.blend.checked = !!a.blend;
    r.use.setAttribute('aria-label', `Use ${a.label} in the fit`);
    r.unc.setAttribute('aria-label', `Uncertainty of ${a.label}`);
    r.blend.setAttribute('aria-label', `${a.label} is part of a blend`);
    r.input.setAttribute('aria-label', `Observed frequency of ${a.label}`);
    r.drop.setAttribute('aria-label', `Remove ${a.label}`);
    set(r.label, a.label);
    set(r.calc, a.calc === null ? 'above J max' : fixed(a.calc, dec));
    set(r.residual, a.residual === null ? '–' : signed(a.residual, dec));
    r.tr.className = `${a.active ? '' : 'off'} ${a.id === plot.selected ? 'sel' : ''}`;
    r.label.setAttribute('aria-pressed', a.id === plot.selected);
    if (body.children[i] !== r.tr) body.insertBefore(r.tr, body.children[i] ?? null);
    r.field.sync(); r.uncField.sync();
  });
  $('assignments').hidden = $('clear').hidden = !list.length;
  $('no-assignments').hidden = !!list.length;
  $('n-assigned').textContent = list.length ? `(${list.length})` : '';
  $('sort').querySelector('span').textContent = ['', '▾', '▴'][sort];
  $('sort-cell').setAttribute('aria-sort', ['none', 'descending', 'ascending'][sort]);
}
$('sort').onclick = () => { sort = (sort + 1) % 3; showAssignments(); };
$('clear').onclick = () => post('assignments/remove', { ids: S.assignments.map(a => a.id) })
  .then(() => say('All assignments removed. Undo brings them back.')).catch(report);

// ---- fit ------------------------------------------------------------------------------

let fit = null, fitting = false;          // fit: {fit, summary, inputs, units, accepted}

/** Stands for everything a fit depends on. It can only be accepted while this is unchanged. */
const fitInputs = (d, kind) => d.fit.inputs[kind === 'lines' ? 'lines' : 'spectrum'];

function showFit() {
  const box = $('fit-result'), [ready, why] = showMethod();
  $('fit').disabled = !ready || fitting;
  $('fit').textContent = fitting ? 'Working…' : $('method').value === 'assign' ? 'Assign' : 'Fit';
  if ($('fit-reason').textContent !== why) $('fit-reason').textContent = why;
  const stale = !!fit && !fit.accepted && fit.inputs !== fitInputs(S, fit.kind);
  if (box.shown?.[0] === fit && box.shown[1] === stale && box.shown[2] === fit?.accepted && box.shown[3] === fit?.version) return;
  box.shown = [fit, stale, fit?.accepted, fit?.version];
  if (!fit) { box.replaceChildren(); return; }

  const r = fit.fit, buttons = el('div', { className: 'row' });
  if (fit.accepted) buttons.append(el('span', {}, 'Accepted. Undo restores the old values.'));
  else {
    const accept = el('button', { className: 'primary', disabled: stale }, 'Accept'), discard = el('button', {}, 'Discard');
    accept.onclick = async () => {
      const mine = fit;
      accept.disabled = true;
      try {
        await change(async () => { const d = await call('POST', 'fit/accept', { json: {} }); mine.accepted = true; return d; });
        say('Fit accepted.');
      } catch (e) { accept.disabled = false; report(e); }
    };
    discard.onclick = () => { fit = null; showFit(); $('fit').focus(); say('Discarded. The constants are as before.'); };
    buttons.append(accept, discard, ...(stale ? [el('span', {}, 'The inputs changed after this fit. Run it again.')] : []));
  }
  if (fit.kind === 'lines' && r.statistics) {
    box.replaceChildren(...lineResults(fit, buttons, stale));
    return;
  }
  const copy = el('button', {}, 'Copy summary'), pre = el('pre', { tabIndex: 0 }, fit.summary);
  pre.setAttribute('aria-label', 'Fit summary');
  copy.onclick = async () => {
    try { await navigator.clipboard.writeText(fit.summary); say('Summary copied.'); }
    catch { getSelection().selectAllChildren(pre); say('Press Ctrl+C to copy the selected summary.'); }
  };
  const u = UNIT[fit.units], more = [], lines = fit.kind === 'assign' ? r.fit ?? (r.params.length ? r : null) : r;       // lines: the fit inside
  let text;
  if (fit.kind === 'profile') {
    text = `rms residual ${sig(100 * r.rms)}% of the strongest point. ${r.evaluations.toLocaleString('en')} spectra compared.`;
    const other = r.solutions.filter(s => s.probability > 0.01);
    if (other.length > 1) more.push(el('p', {}, `Solutions found: ${other.length}, with probabilities ${other.map(s => sig(s.probability)).join(', ')}. The best one is shown.`));
  } else if (fit.kind === 'assign') {
    text = `${r.assignments.length} lines assigned. Of ${r.expected} lines that should be visible alone, ${r.found} have a peak; ${Math.round(r.chance)} would by chance.`
      + (r.fit ? ` rms ${sig(lines.rms)} ${u}.` : '');
  } else text = `${r.n_lines} lines, ${r.n_params} parameters. rms ${sig(r.rms)} ${u}.`;
  box.replaceChildren(
    ...(lines?.converged === false ? [el('p', { className: 'warn' }, lines.message || 'Not converged.')] : []),
    buttons, el('p', {}, text), ...r.warnings.map(w => el('p', { className: 'warn' }, w)), ...more,
    ...(lines ? [fitTable(lines)] : []), el('div', { className: 'row' }, copy), pre);
}

// ---- methods: the assigned lines, automatic assignment, the whole spectrum ------------

const METHOD_HELP = {
  lines: 'Least squares on the positions of the lines you assigned.',
  assign: 'Matches calculated lines to measured peaks and fits the ticked constants, round after round. Start within a few line widths.',
  profile: 'Compares whole spectra, so no assignments are needed. It searches between the bounds and then gives errors by nested sampling. This takes 10 seconds to a minute.',
};
const bounds = new Map();                 // 'state.name.band' -> {state, name, band, lo, hi, edited}
const extra = new Set();                  // such keys, to fit besides the ticked constants
const boundRows = new Map();
let asked = '', seed = 0, tolerance = null;

const spinLabel = k => /^spin_\d$/.test(k) ? `Spin weight ${S.model.spin_classes[k.slice(5) - 1] ?? k.slice(5)}` : null;
/** Name of a parameter, with the band if it belongs to another one than the selected one. */
function boundLabel(state, name, band) {
  const text = state === 'te' ? 'Te' : state === 'params' || state === 'band' ? spinLabel(name) ?? PARAMS[name][0] : `${name} ${state}`;
  return band && band !== S.state.band.id ? `${text}, ${S.bands.find(b => b.id === band)?.title ?? band}` : text;
}
/** What can be fitted to the spectrum besides ticked constants, for the selected band. */
function fittable() {
  const now = S.state.band.id, rot = S.state.mode === 'rotational', several = S.bands.length > 1;
  const own = ['lorentz', 'mu_a', 'mu_b', 'mu_c', ...S.model.spin_classes.map((_, i) => `spin_${i + 1}`), 'lorentz_j', 'lorentz_jj'];
  const dipoles = S.model.constants.filter(c => c.kind === 'dipole').flatMap(c => (rot ? ['ground'] : ['ground', 'excited']).map(st => [st, c.name, now]));
  return [...['temperature', 'doppler', 'saturation'].map(n => ['params', n, '']), ...own.map(n => ['params', n, now]),
    ...dipoles, ...(several ? [['band', 'weight', now], ['band', 'energy', now]] : [])];
}
function wantedBounds() {
  const on = new Set(S.bands.filter(b => b.on).map(b => b.id)), names = new Set(S.model.constants.map(c => c.name));
  for (const k of extra) {                // what no longer exists
    const [state, name, band] = k.split('.');
    if (band && !S.bands.some(b => b.id === band) || band === S.state.band.id && (
      (state === 'ground' || state === 'excited') && !names.has(name) || /^spin_/.test(name) && name.slice(5) > S.model.spin_classes.length)) extra.delete(k);
  }
  return [...S.fit.varied, ...[...extra].map(k => k.split('.')).filter(([st, , b]) => (!b || on.has(b)) && !(st === 'excited' && S.state.mode === 'rotational'))];
}

/** Show the form of the chosen method. Returns whether it can run, and why not. */
function showMethod() {
  const m = $('method').value, profile = m === 'profile', f = S.fit;
  if ($('method-help').textContent !== METHOD_HELP[m]) $('method-help').textContent = METHOD_HELP[m];
  $('profile-options').hidden = !profile;
  $('fit-options').hidden = m !== 'lines';
  if (m === 'lines') showOptions();
  $('assign-options').hidden = m !== 'assign';
  $('data-options').hidden = m === 'lines' || !S.datasets.length;
  // The data follows the tab above the plot; choosing it here selects that tab.
  const data = $('fit-data'), key = JSON.stringify(S.datasets.map(d => [d.id, d.name, d.fit])), cur = currentData();
  if (data.dataset.key !== key) {
    data.dataset.key = key;
    data.replaceChildren(...S.datasets.map(d => el('option', { value: d.id }, d.fit ? d.name : `${d.name} (not used in fits)`)));
  }
  if (cur && data.value !== cur.id) data.value = cur.id;
  if (m === 'lines') return [f.ready, f.ready ? `${f.n_active} lines, ${f.n_vary} constant${f.n_vary === 1 ? '' : 's'}` : f.reason];
  if (!cur) return [false, 'Import a measured spectrum first.'];
  if (!cur.fit) return [false, `${cur.name} is not used in fits. Tick Use in fits under Data.`];
  if (!profile) return f.n_vary ? [true, `${f.n_vary} constant${f.n_vary === 1 ? '' : 's'}`] : [true, 'No constant is ticked: lines are assigned at the present constants.'];
  const want = wantedBounds();
  showBounds(want);
  if (!want.length) return [false, 'Tick the constants to fit.'];
  return want.every(k => bounds.has(k.join('.'))) ? [true, `${want.length} parameter${want.length === 1 ? '' : 's'}`] : [false, ''];
}

function showBounds(want) {
  const keys = want.map(k => k.join('.')), body = $('bounds').tBodies[0];
  for (const [k, r] of boundRows) if (!keys.includes(k)) { r.fields.forEach(f => f.remove()); r.nodes.forEach(n => n.remove()); boundRows.delete(k); }
  for (const [state, name, band] of want) {
    const k = [state, name, band].join('.');
    if (!boundRows.has(k)) {
      const label = boundLabel(state, name, band), errors = el('td', { colSpan: 4 }), tr = el('tr', {}, el('th', { scope: 'row' }, label));
      const made = ['lo', 'hi'].map(side => {
        const input = textInput(`${label}, ${side === 'lo' ? 'from' : 'to'}`);
        tr.append(el('td', {}, input));
        return new Field(input, { errors, get: () => bounds.get(k)?.[side], send: async v => {
          const b = bounds.get(k);
          b[side] = v; b.edited = true;
          if (!(b.hi > b.lo)) throw new Error('“To” must be higher than “From”.');
          made.forEach(f => f.fail(null));
        } });
      });
      const drop = el('button', { className: 'plain', title: 'Do not fit this' }, '×');
      drop.setAttribute('aria-label', `Do not fit ${label}`);
      drop.onclick = () => {
        if (extra.delete(k)) { showFit(); return; }
        if (band !== S.state.band.id) { say('Select that band, then untick the constant.'); return; }
        const vary = state === 'te' ? { te: false } : { [state]: S.state.vary[state].filter(n => n !== name) };
        post('update', { vary }).catch(report);
      };
      tr.append(el('td', {}, drop));
      boundRows.set(k, { fields: made, nodes: [tr, el('tr', {}, errors)] });
    }
    const head = boundRows.get(k).nodes[0].firstElementChild, title = boundLabel(state, name, band);
    if (head.textContent !== title) head.textContent = title;
    body.append(...boundRows.get(k).nodes.filter(n => n.parentNode !== body));
    for (const f of boundRows.get(k).fields) f.sync();
  }
  $('bounds').hidden = !want.length;
  const free = fittable().filter(k => !extra.has(k.join('.'))), add = $('add-bound'), list = JSON.stringify([free, S.model.spin_classes]);
  if (add.dataset.key !== list) {
    add.dataset.key = list;
    add.replaceChildren(el('option', { value: '' }, 'choose…'), ...free.map(k => el('option', { value: k.join('.') }, boundLabel(...k))));
  }
  suggestBounds(want);
}

/** Bounds that nobody typed follow the present values. */
async function suggestBounds(want) {
  const open = want.filter(k => !bounds.get(k.join('.'))?.edited);
  const key = JSON.stringify([open, S.fit.inputs.spectrum]);
  if (!open.length || key === asked) return;
  asked = key;
  try {
    const r = await call('POST', 'fit/bounds', { json: { keys: open.map(k => k[2] ? k : k.slice(0, 2)) } });
    if (key !== asked) return;
    for (const b of r.bounds) bounds.set([b.state, b.name, b.band ?? ''].join('.'), b);
    showFit();
  } catch (e) { report(e); }
}
$('suggest').onclick = () => { bounds.clear(); asked = ''; for (const r of boundRows.values()) r.fields.forEach(f => f.revert()); showFit(); };
$('add-bound').onchange = e => { if (e.target.value) { extra.add(e.target.value); e.target.value = ''; showFit(); } };
$('method').onchange = () => showFit();
$('fit-data').onchange = () => selectData($('fit-data').value);
$('auto').onclick = () => { $('method').value = 'assign'; showTab($('tab-fit')); if (S) showFit(); $('fit').focus(); };
new Field($('seed'), { get: () => seed, errors: $('seed').closest('.row'), send: async v => {
  if (!Number.isInteger(v) || v < 0 || v > 4294967295) throw new Error('Enter a whole number from 0.');
  seed = v;
} });
new Field($('tolerance'), { text: true, get: () => tolerance ?? '', errors: $('assign-options'), send: async t => {
  if (t && !(NUMBER.test(t) && Number(t) > 0)) throw new Error('Enter a number above 0, or leave it empty.');
  tolerance = t ? Number(t) : null;
} });

const STAGES = { start: 'Starting', search: 'Searching between the bounds', polish: 'Refining the best candidates', sample: 'Measuring the errors' };
function showJob(j) {
  $('job').hidden = $('fit-cancel').hidden = !j;
  if (!j) return;
  const bar = $('job').firstElementChild, part = { search: 0, polish: 1, sample: 2 }[j.stage];
  if (j.fraction === null || part === undefined) bar.removeAttribute('value'); else bar.value = (part + j.fraction) / 3;
  const text = STAGES[j.stage] ?? j.stage.replace(/^r/, 'R');
  $('job').lastElementChild.textContent = `${j.cancelled ? 'Cancelling' : text}, ${Math.round(j.seconds)} s`;
}
$('fit-cancel').onclick = async () => { try { showJob(await call('POST', 'fit/cancel', { json: {} })); } catch (e) { report(e); } };

/** Follow a running job until it ends, and show its result. */
async function follow(j, before) {
  let lost = 0;
  while (j.running) {
    showJob(j);
    await new Promise(done => setTimeout(done, 300));
    try { j = await call('GET', 'fit/job'); lost = 0; }
    catch (e) { if (e.kind === 'rejected' || ++lost > 20) throw e; }
  }
  if (j.cancelled) { say('Cancelled. Nothing was changed.'); return; }
  if (j.error) { notice(j.error.message); return; }
  if (!j.result) return;
  fit = { kind: j.kind, fit: j.result, summary: j.summary, inputs: fitInputs(before, j.kind), units: before.state.units, accepted: false };
  say('Finished. Accept or discard the result.');
}
async function startJob(method) {
  const json = { data: $('fit-data').value || null };
  if ($('fit-visible').checked) Object.assign(json, { lo: plot.lo, hi: plot.hi });
  if (method === 'assign') return call('POST', 'fit/assign', { json: { ...json, tolerance } });
  json.bounds = wantedBounds().map(k => {
    const { lo, hi } = bounds.get(k.join('.')), [state, name, band] = k;
    return { state, name, lo, hi, ...(band ? { band } : {}) };
  });
  return call('POST', 'fit/profile', { json: { ...json, seed, loss: $('loss').value } });
}
/** After a reload of the page, a fit may still be running. */
async function resumeJob() {
  try {
    const j = await call('GET', 'fit/job');
    if (!j.running || fitting) return;
    $('method').value = j.kind; fitting = true; showTab($('tab-fit')); showFit();
    await follow(j, S);
  } catch (e) { report(e); } finally { fitting = false; showJob(null); showFit(); }
}

function fitTable(r) {
  const head = ['', 'Old', 'New', 'Error', 'Change'].map(t => el('th', { scope: 'col' }, t));
  return el('table', {}, el('thead', {}, el('tr', {}, ...head)), el('tbody', {}, ...r.params.map(p => {
    const weak = weakness(p, r.warnings), ok = Number.isFinite(p.error) && p.error > 0;
    // Two digits of the error decide how many decimals mean anything.
    const d = ok ? Math.min(14, Math.max(0, 1 - Math.floor(Math.log10(p.error)))) : null;
    const num = v => !Number.isFinite(v) ? '–' : d === null ? minus(String(Number(v.toPrecision(10)))) : fixed(v, d);
    const cell = (v, t) => el('td', { title: Number.isFinite(v) ? String(v) : '' }, t);
    const change = p.value - p.start;
    return el('tr', { className: weak ? 'weak' : '' },
      el('td', {}, boundLabel(p.state, p.name) + (p.band_name ? `, ${p.band_name}` : ''), ...(weak ? [el('small', {}, weak)] : [])),
      cell(p.start, num(p.start)), cell(p.value, num(p.value)), cell(p.error, ok ? num(p.error) : '–'),
      cell(change, (change > 0 ? '+' : '') + num(change)));
  })));
}

/** What is wrong with this parameter, in a word or two: from warnings such as
 *  "Weakly determined: ground A, Te. The assigned lines ...". Empty if nothing is. */
function weakness(p, warnings) {
  if (!Number.isFinite(p.error)) return warnings.some(w => w.includes('without errors')) ? '' : 'not determined';
  const label = (p.state === 'te' ? 'Te' : `${p.state} ${p.name}`) + (p.band_name ? ` of ${p.band_name}` : '');
  for (const w of warnings) {
    const m = /^([^:.]+): (.*?)\. /.exec(w);
    if (m && m[2].split(', ').includes(label)) return m[1].toLowerCase();
  }
  return '';
}

$('fit').onclick = async () => {
  const method = $('method').value;
  const last = fit;
  fitting = true; notice(null); showFit(); busy(1);
  try {
    await settled();
    if (method !== 'lines') { const before = S; await follow(await startJob(method), before); return; }
    const before = S, r = await call('POST', 'fit', { json: {} });
    fit = { ...r, kind: 'lines', inputs: fitInputs(before, 'lines'), units: before.state.units, accepted: false };
    say(r.fit.converged ? 'Fit finished. Accept or discard the result.' : 'The fit did not converge.');
  } catch (e) { report(e); } finally {
    fitting = false; busy(-1); showJob(null); showFit();
    if (fit && fit !== last) $('fit-result').scrollIntoView({ block: 'start' });      // the options above can be long
  }
};

const tabs = [$('tab-assignments'), $('tab-fit'), $('tab-levels')];
function showTab(t) {
  for (const b of tabs) {
    const on = b === t;
    b.setAttribute('aria-selected', on); b.tabIndex = on ? 0 : -1;
    $(b.getAttribute('aria-controls')).hidden = !on;
  }
  if (S) showTable();
}
for (const t of tabs) {
  t.onclick = () => showTab(t);
  t.onkeydown = e => {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
    const other = tabs.at((tabs.indexOf(t) + (e.key === 'ArrowRight' ? 1 : -1)) % tabs.length);
    showTab(other); other.focus();
  };
}

// ---- results of a fit to the assigned lines ---------------------------------------------

/** A value with its error in the usual notation, 1.23456(12): two digits of the error. */
function valueError(v, e) {
  if (!Number.isFinite(v)) return '–';
  if (!(e > 0)) return `${minus(String(Number(v.toPrecision(10))))} (not determined)`;
  const big = Math.abs(v) >= 1e6 || (Math.abs(v) < 1e-4 && v !== 0);
  const p = big ? Math.floor(Math.log10(Math.abs(v))) : 0, f = 10 ** p;
  const d = clamp(1 - Math.floor(Math.log10(e / f)), 0, 15);
  const digits = Math.round(e / f * 10 ** d);
  return minus(`${(v / f).toFixed(d)}(${digits})${big ? `e${p}` : ''}`);
}

/** Name of a fitted parameter: "B ground", "Te", "Offset of scan 2", with another band's name. */
function paramLabel(p) {
  if (p.state === 'calibration') return `${p.name === 'offset' ? 'Offset' : 'Scale'} of ${S.datasets.find(d => d.id === p.data)?.name ?? p.data}`;
  return boundLabel(p.state, p.name) + (p.band_name ? `, ${p.band_name}` : '');
}

/** Key of a line in fit.labels: an assignment id, or "band/id" for another band. */
const idKey = i => Array.isArray(i) ? i.join('/') : String(i);
const rowKey = row => idKey(row.ids[0]);
const rowLabel = (f, row) => row.ids.map(i => f.labels?.[idKey(i)]?.label ?? idKey(i)).join(' + ');

function section(title, open, ...body) {
  return el('details', { open, className: 'result' }, el('summary', {}, title), ...body);
}

/** The results view of a line fit: tools, then parameters, quality, residuals and the rest. */
function lineResults(f, buttons, stale) {
  const r = f.fit, st = r.statistics, u = UNIT[f.units];
  // Without uncertainties the lines have relative weights: σ̄ then has the units of the positions.
  f.relative ??= S.state.fit_options.default_uncertainty === null && S.assignments.every(a => a.uncertainty === null || a.uncertainty === undefined);
  const out = [];
  if (r.converged === false) out.push(el('p', { className: 'warn' }, r.message || 'Not converged.'));
  out.push(buttons, el('p', {}, `${r.message} ${st.n_lines} line${st.n_lines === 1 ? '' : 's'}, ${st.n_params} parameter${st.n_params === 1 ? '' : 's'}, σ̄ = ${sig(st.sigma)}.`));
  if (f.rejected?.length) out.push(el('p', { className: 'warn' }, `Switched off as outliers (Accept keeps them off): ${f.rejected.map(i => f.labels?.[i]?.label ?? i).join(', ')}.`));
  else if (f.rejected) out.push(el('p', {}, 'No line is beyond the outlier threshold.'));
  out.push(...r.warnings.map(w => el('p', { className: 'warn' }, w)));
  out.push(fitTools(f, stale));
  if (f.tool) out.push(toolResult(f));
  out.push(section('Parameters', true, parameterTable(r)),
    section('Fit quality', true, qualityList(r, u)),
    section('Residuals', true, residualPlot(f), ...[groupTable(f)].filter(Boolean), residualTable(f)),
    section('Correlation matrix', false, correlationTable(r)),
    section('Diagnostics', false, ...diagnostics(r)));
  const copy = el('button', {}, 'Copy summary'), pre = el('pre', { tabIndex: 0 }, f.summary);
  pre.setAttribute('aria-label', 'Fit summary');
  copy.onclick = async () => {
    try { await navigator.clipboard.writeText(f.summary); say('Summary copied.'); }
    catch { getSelection().selectAllChildren(pre); say('Press Ctrl+C to copy the selected summary.'); }
  };
  out.push(section('Summary as text', false, el('div', { className: 'row' }, copy), pre));
  return out;
}

const statNumber = v => v === null || v === undefined || !Number.isFinite(v) ? '–' : sig(v);

function statTable(head, rows) {
  return el('div', { className: 'scroll' }, el('table', { className: 'stats' },
    el('thead', {}, el('tr', {}, ...head.map((h, i) => el('th', { scope: 'col', className: i ? 'num' : '' }, h)))), el('tbody', {}, ...rows)));
}

function parameterTable(r) {
  const st = r.statistics, labels = r.params.map(paramLabel);
  const rows = st.parameters.map((q, i) => {
    const p = r.params[i], weak = weakness(p, r.warnings), lc = q.largest_correlation;
    const k = lc ? st.parameters.findIndex(x => x.param === lc.with) : -1;
    return el('tr', { className: weak ? 'weak' : '' },
      el('th', { scope: 'row' }, labels[i], ...(weak ? [el('small', {}, weak)] : [])),
      el('td', { className: 'num', title: `${p.value} ± ${p.error ?? 'not determined'}` }, q.error === null ? valueError(q.value, null) : minus(q.text)),
      el('td', { className: 'num' }, statNumber(q.change)), el('td', { className: 'num' }, statNumber(q.change_over_error)),
      el('td', { className: 'num' }, statNumber(q.t)),
      el('td', { className: 'num' }, lc && Number.isFinite(lc.value) ? `${fixed(lc.value, 3)} with ${k < 0 ? lc.with : labels[k]}` : '–'));
  });
  for (const p of r.derived ?? []) {
    const rule = `${p.factor === 1 ? '' : `${sig(p.factor)} × `}${p.source}${p.offset ? ` ${p.offset > 0 ? '+' : '−'} ${sig(Math.abs(p.offset))}` : ''}`;
    rows.push(el('tr', {}, el('th', { scope: 'row' }, paramLabel(p), el('small', {}, `set by constraint: ${rule}`)),
      el('td', { className: 'num' }, valueError(p.value, p.error)), el('td', { className: 'num' }, statNumber(p.value - p.start)),
      el('td', { className: 'num' }, '–'), el('td', { className: 'num' }, '–'), el('td', { className: 'num' }, '–')));
  }
  return statTable(['Parameter', 'Value (error)', 'Change', 'Change / error', 't', 'Largest correlation'], rows);
}

function qualityList(r, u) {
  const st = r.statistics, info = st.information ?? {}, relative = fit?.relative;
  const items = [
    ['Lines (N)', `${st.n_lines}${st.n_blends ? `, of them ${st.n_blends} blend${st.n_blends === 1 ? '' : 's'}` : ''}${st.n_priors ? `, plus ${st.n_priors} prior${st.n_priors === 1 ? '' : 's'}` : ''}`],
    ['Parameters (P)', String(st.n_params)], ['Degrees of freedom', String(st.dof)],
    ['σ̄, standard deviation of the fit', statNumber(st.sigma) + (relative ? ` ${u}` : '')],
    ['rms, unweighted', `${statNumber(st.rms)} ${u}`], ['rms, weighted', `${statNumber(st.weighted_rms)} ${u}`],
    ['Mean residual', `${statNumber(st.mean_residual)} ${u}`], ['χ²', statNumber(st.chisq)],
    ['AIC', statNumber(info.aic)], ['BIC', statNumber(info.bic)],
    ['Condition number', statNumber(st.condition_number)],
    ['Lines beyond 3σ̄', String(st.n_beyond_3)],
    ['Errors', st.errors_scaled ? 'scaled by σ̄' : 'from the uncertainties as given'],
    ...(st.robust ? [['Robust weights', `${st.robust.method}, tuning ${sig(st.robust.tuning)}, ${st.robust.rounds} round${st.robust.rounds === 1 ? '' : 's'}. σ̄ with the original weights: ${statNumber(st.sigma_nominal)}`]] : []),
  ];
  return el('dl', { className: 'facts' }, ...items.flatMap(([k, v]) => [el('dt', {}, k), el('dd', {}, v)]));
}

const RES_COLUMNS = [            // title, value of a row, numeric, sorted by size
  ['Line', (f, r) => rowLabel(f, r), false], ['Observed', (f, r) => r.observed, true], ['Calculated', (f, r) => r.calculated, true],
  ['Obs − calc', (f, r) => r.residual, true, true], ['Unc.', (f, r) => r.uncertainty, true], ['Weighted', (f, r) => r.weighted, true, true],
  ['Leverage', (f, r) => r.leverage, true], ['Studentised', (f, r) => r.studentised, true, true], ['Outlier', (f, r) => r.outlier ? 1 : 0, true],
];

/** rms and σ̄ of parts of the data: by branch, data set, band or kind of observation. */
function groupTable(f) {
  const title = { branch: 'Branch', data: 'Data set', band: 'Band', kind: 'Kind' };
  const name = (by, g) => by === 'data' ? S.datasets.find(d => d.id === g)?.name ?? (g || 'none') : String(g);
  const rows = Object.entries(f.fit.statistics.groups ?? {}).flatMap(([by, list]) => list.map(g =>
    el('tr', { className: g.ratio > 2 ? 'weak' : '' }, el('th', { scope: 'row' }, `${title[by] ?? by} ${name(by, g.group)}`),
      ...[String(g.n), statNumber(g.rms), statNumber(g.mean), g.sigma === null ? '–' : statNumber(g.sigma)].map(x => el('td', { className: 'num' }, x)))));
  return rows.length ? statTable(['Part of the data', 'Observations', 'rms', 'Mean', 'σ̄'], rows) : null;
}

function residualTable(f) {
  const rows = [...f.fit.statistics.residuals], [by, down] = f.sort ?? [-1, false];
  if (by >= 0) {
    const [, get, numeric, size] = RES_COLUMNS[by];
    const value = r => { const v = get(f, r); return size ? Math.abs(v) : v; };
    rows.sort((a, b) => {
      const x = value(a), y = value(b);
      const c = numeric ? (Number.isFinite(x) ? x : -Infinity) - (Number.isFinite(y) ? y : -Infinity) : String(x).localeCompare(String(y));
      return down ? -c || 0 : c || 0;
    });
  }
  const mid = f.fit.statistics.rms || 1e-4;
  const dec = Math.min(10, Math.max(2, 2 - Math.floor(Math.log10(mid))));
  const head = RES_COLUMNS.map(([title, , , size], i) => {
    const b = el('button', { title: `Sort by ${title}${size ? ', largest size first' : ''}` }, `${title} `, el('span', {}, by === i ? (down ? '▾' : '▴') : ''));
    b.onclick = () => { f.sort = [i, by === i ? !down : i > 0]; f.version = (f.version ?? 0) + 1; showFit(); };
    const th = el('th', { scope: 'col', className: i ? 'num' : '' }, b);
    th.setAttribute('aria-sort', by === i ? (down ? 'descending' : 'ascending') : 'none');
    return th;
  });
  const body = rows.map(row => {
    const cells = [
      rowLabel(f, row), fixed(row.observed, dec), fixed(row.calculated, dec), signed(row.residual, dec), f.relative ? '–' : sig(row.uncertainty),
      sig(row.weighted), fixed(row.leverage, 3), Number.isFinite(row.studentised) ? fixed(row.studentised, 2) : '–', row.outlier ? 'yes' : '',
    ];
    const tr = el('tr', { tabIndex: 0, className: row.outlier ? 'outlier' : '', title: 'Show this line in the plot' },
      ...cells.map((c, i) => el('td', { className: i ? 'num' : '' }, c)));
    const go = () => showResidual(f, row);
    tr.onclick = go;
    tr.onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); go(); } };
    return tr;
  });
  return el('div', { className: 'scroll res' }, el('table', { className: 'stats' }, el('thead', {}, el('tr', {}, ...head)), el('tbody', {}, ...body)));
}

/** Select the assignment of a residual row and zoom the plot to it. */
function showResidual(f, row) {
  const id = row.lines ? idKey(row.lines[0]) : rowKey(row), a = S.assignments.find(q => q.id === id);
  const half = Math.max(30 * (S.stats.width || 0), 4 * Math.abs(row.residual), Math.abs(row.observed) * 1e-9);
  if (a) { plot.selected = id; showAssignments(); rows.get(id)?.tr.scrollIntoView({ block: 'nearest' }); }
  const at = row.lines ? a?.observed : row.observed;      // a combination difference has no position of its own
  if (at !== undefined) { inSpectrum(); plot.setRange(at - half, at + half); }
  if (!a) say(`${rowLabel(f, row)} belongs to another band. Select that band to edit it.`);
}

/** Obs − calc against frequency or the upper J, on a small canvas; outliers are ringed. */
function residualPlot(f) {
  const rows = f.fit.statistics.residuals;
  const by = el('select', {}, el('option', { value: 'freq' }, 'position'), el('option', { value: 'J' }, 'upper J'));
  by.value = f.residualAxis ?? 'freq';
  const canvas = el('canvas', { className: 'residuals' });
  canvas.setAttribute('role', 'img');
  const n = rows.filter(r => r.outlier).length;
  canvas.setAttribute('aria-label', `Plot of the residuals of ${rows.length} lines${n ? `, ${n} outlier${n === 1 ? '' : 's'}` : ''}. The table below lists them.`);
  const draw = () => drawResiduals(canvas, f, by.value);
  by.onchange = () => { f.residualAxis = by.value; draw(); };
  new ResizeObserver(draw).observe(canvas);
  return el('div', {}, el('div', { className: 'row' }, el('label', {}, 'Obs − calc against ', by)), canvas);
}

function drawResiduals(canvas, f, axis) {
  const w = canvas.clientWidth, h = canvas.clientHeight, dpr = devicePixelRatio || 1;
  if (!w || !h) return;
  canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  const g = canvas.getContext('2d'), css = getComputedStyle(document.documentElement), c = k => css.getPropertyValue(k).trim();
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const pts = f.fit.statistics.residuals.map(r => ({ x: axis === 'J' ? f.labels?.[rowKey(r)]?.J : r.observed, y: r.residual, r }))
    .filter(p => Number.isFinite(p.x) && Number.isFinite(p.y));
  if (!pts.length) return;
  const L = 62, R = 8, T = 8, B = 38, unit = UNIT[f.units];
  let x0 = Math.min(...pts.map(p => p.x)), x1 = Math.max(...pts.map(p => p.x));
  const ymax = Math.max(...pts.map(p => Math.abs(p.y))) * 1.15 || 1;
  if (x1 === x0) { x0 -= 1; x1 += 1; } else { const pad = (x1 - x0) * 0.04; x0 -= pad; x1 += pad; }
  const X = x => L + (x - x0) / (x1 - x0) * (w - L - R), Y = y => T + (1 - (y + ymax) / (2 * ymax)) * (h - T - B);
  g.font = `11px ${css.fontFamily}`; g.fillStyle = c('--muted'); g.strokeStyle = c('--grid'); g.lineWidth = 1;
  g.textAlign = 'right'; g.textBaseline = 'middle';
  for (const t of ticks(-ymax, ymax, 4).list) {
    const y = Math.round(Y(t.value)) + 0.5;
    g.beginPath(); g.moveTo(L, y); g.lineTo(w - R, y); g.stroke(); g.fillText(t.label, L - 4, y);
  }
  g.textAlign = 'center'; g.textBaseline = 'top';
  const tx = ticks(x0, x1, Math.max(2, Math.floor((w - L) / 90)));
  for (const t of tx.list) g.fillText(t.label, X(t.value), h - B + 5);
  g.fillStyle = c('--ink');
  g.fillText(axis === 'J' ? 'Upper J' : tx.offset ? `Position − ${tx.offset} (${unit})` : `Position (${unit})`, L + (w - L - R) / 2, h - 15);
  g.save(); g.translate(8, T + (h - T - B) / 2); g.rotate(-Math.PI / 2); g.textBaseline = 'middle'; g.fillText(`Obs − calc (${unit})`, 0, 0); g.restore();
  g.strokeStyle = c('--axis');
  g.beginPath(); g.moveTo(L, Math.round(Y(0)) + 0.5); g.lineTo(w - R, Math.round(Y(0)) + 0.5); g.stroke();
  for (const p of pts) {
    g.fillStyle = p.r.outlier ? c('--bad') : c('--sim');
    g.beginPath(); g.arc(X(p.x), Y(p.y), 2.5, 0, 2 * Math.PI); g.fill();
    if (p.r.outlier) { g.strokeStyle = c('--bad'); g.beginPath(); g.arc(X(p.x), Y(p.y), 6, 0, 2 * Math.PI); g.stroke(); }
  }
}

function correlationTable(r) {
  const labels = r.params.map(paramLabel), m = r.correlation, n = labels.length;
  if (n < 2) return el('p', { className: 'hint' }, 'One parameter: nothing to correlate.');
  if (n > 40) return el('p', { className: 'hint' }, 'Too many parameters to show the matrix. Diagnostics lists the strongly correlated pairs.');
  const head = el('tr', {}, el('th', { scope: 'col' }, el('span', { className: 'sr' }, 'Parameter')),
    ...labels.map((l, j) => { const th = el('th', { scope: 'col', title: l, className: 'num' }, String(j + 1)); th.setAttribute('aria-label', l); return th; }));
  const body = labels.map((l, i) => el('tr', {}, el('th', { scope: 'row' }, `${i + 1}  ${l}`), ...labels.map((_, j) => {
    const v = m[i][j];
    if (v === null || !Number.isFinite(v)) return el('td', { className: 'num', title: 'not determined' }, '–');
    const a = Math.abs(v), level = i === j ? 'diag' : a > 0.95 ? 'c3' : a > 0.8 ? 'c2' : a > 0.5 ? 'c1' : 'c0';
    return el('td', { className: `num ${level} ${v < 0 ? 'neg' : 'pos'}`, title: `${l} and ${labels[j]}: ${fixed(v, 4)}` }, i === j ? '1' : fixed(v, 2));
  })));
  return el('div', {}, el('div', { className: 'scroll' }, el('table', { className: 'corr' }, el('thead', {}, head), el('tbody', {}, ...body))),
    el('p', { className: 'hint' }, 'Blue: positive, orange: negative. Stronger colour above 0.5 and 0.8; bold above 0.95, where the lines fix mainly a combination of the two.'));
}

function diagnostics(r) {
  const st = r.statistics, out = [];
  const labelOf = t => { const i = st.parameters.findIndex(q => q.param === t); return i < 0 ? t : paramLabel(r.params[i]); };
  for (const c of st.combinations ?? []) {
    const terms = c.parameters.map((p, k) => `${k ? (p.coefficient < 0 ? ' − ' : ' + ') : p.coefficient < 0 ? '−' : ''}${fixed(Math.abs(p.coefficient), 2)} × ${labelOf(p.param)}`).join('');
    out.push(el('p', {}, c.discarded
      ? `Not determined: the lines do not fix the combination ${terms}. Its constants keep their starting values along it.`
      : `Nearly degenerate (relative singular value ${sig(c.relative_singular_value)}): the lines hardly fix the combination ${terms}.`));
  }
  for (const p of st.correlated_pairs ?? []) out.push(el('p', {}, `${labelOf(p.params[0])} and ${labelOf(p.params[1])} are correlated by ${fixed(p.value, 4)}${p.nearly_degenerate ? ': nearly degenerate' : ''}.`));
  if (!out.length) out.push(el('p', {}, 'Every combination of the fitted constants is well determined.'));
  out.push(el('p', { className: 'hint' }, `${st.rank} of ${st.n_params} combinations determined. To fix a problem named here: fix a constant, constrain it, give it a prior, or assign other kinds of lines.`));
  return out;
}

// ---- tools built on the line fit ---------------------------------------------------------

function fitTools(f, stale) {
  const make = (text, title, act) => {
    const b = el('button', { title, disabled: stale || fitting }, text);
    b.onclick = () => runTool(f, b, act);
    return b;
  };
  const tool = (kind, path) => async () => ({ kind, data: await call('POST', path, { json: {} }) });
  return el('div', { className: 'row tools-row' },
    make('Reject outliers and refit', `Switch off the worst line beyond the outlier threshold (${sig(S.state.fit_options.outlier_threshold)}) and fit again, until no line is beyond it`, rejectOutliers),
    make('Round constants', 'Round each constant to the fewest digits the lines allow, refitting the others (Le Roy)', tool('round', 'fit/round')),
    make('Test parameters', 'Which fitted constants are significant, and which other constants would improve the fit', tool('tests', 'fit/tests')),
    make('Term values', 'The energy of every assigned upper level as a free parameter, whatever the model of the upper state says. Shows perturbations. Uses the constants as they are now.', tool('levels', 'fit/levels')),
    make('Try other starts', 'Fit again from 24 random starting points around the present constants, to see whether there is another minimum', tool('starts', 'fit/starts')),
    make('Check derivatives', 'Compare the derivatives that the fit uses with finite differences', tool('derivatives', 'fit/derivatives')),
    make('Predicted uncertainties', 'Download every line of this band with the uncertainty of its position from this fit', async () => { await download('predicted'); return null; }));
}

async function runTool(f, button, act) {
  button.disabled = true; busy(1);
  try {
    await settled();
    const tool = await act();
    if (tool && fit === f) { f.tool = tool; f.version = (f.version ?? 0) + 1; }
  } catch (e) { report(e); } finally { busy(-1); button.disabled = false; showFit(); }
}

async function rejectOutliers() {
  const before = S, r = await call('POST', 'fit/outliers', { json: {} });
  fit = { ...r, kind: 'lines', inputs: fitInputs(before, 'lines'), units: before.state.units, accepted: false };
  const n = r.rejected.length;
  say(n ? `${n} line${n === 1 ? '' : 's'} switched off in this fit. Accept or discard it.` : 'No line is beyond the outlier threshold.');
  return null;
}

function toolResult(f) {
  const { kind, data } = f.tool;
  if (kind === 'round') {
    const apply = el('button', {}, 'Use rounded values');
    apply.onclick = async () => {
      try {
        await post('fit/values', { values: data.values.map(({ state, name, band, value }) => ({ state, name, band, value })) });
        say('Rounded values set. Undo restores the old ones.');
      } catch (e) { report(e); }
    };
    return section('Rounded constants', true, statTable(['Parameter', 'Rounded', 'Rounding sensitivity'], data.values.map(v =>
      el('tr', {}, el('th', { scope: 'row' }, boundLabel(v.state, v.name, v.band)), el('td', { className: 'num' }, minus(v.text)), el('td', { className: 'num' }, statNumber(v.sensitivity))))),
    el('p', {}, `σ̄ is ${statNumber(data.sigma_before)} before rounding and ${statNumber(data.sigma_after)} after. Quote the rounded values with the errors of the full fit.`),
    el('div', { className: 'row' }, apply));
  }
  if (kind === 'tests') {
    const rows = data.tests.map(x => el('tr', { className: x.error ? '' : x.significant ? 'good' : '' },
      el('th', { scope: 'row' }, x.param === 'te te' ? 'Te' : x.param), el('td', {}, x.action === 'remove' ? 'fitted' : 'not fitted'),
      ...(x.error ? [el('td', { colSpan: 4 }, x.error)] : [el('td', { className: 'num' }, statNumber(x.t)),
        el('td', { className: 'num' }, x.p_value < 1e-4 ? '< 0.0001' : fixed(x.p_value, 4)), el('td', { className: 'num' }, statNumber(x.delta_bic)),
        el('td', {}, x.action === 'remove' ? (x.significant ? 'needed' : 'could be fixed') : (x.significant ? 'would help' : 'not needed'))])));
    return section('Parameter tests', true, statTable(['Parameter', 'Now', 't', 'F-test p', 'ΔBIC', 'Verdict'], rows),
      el('p', { className: 'hint' }, 'Each test compares the fit with and without the constant. p below 0.05: significant. ΔBIC is the larger fit minus the smaller; negative favours the larger.'));
  }
  if (kind === 'levels') {
    const mid = data.sigma && data.lines.length ? Math.sqrt(data.lines.reduce((t, x) => t + x.residual ** 2, 0) / data.lines.length) || 1e-4 : 1e-4;
    const dec = Math.min(10, Math.max(2, 2 - Math.floor(Math.log10(mid))));
    const rows = data.levels.map(x => el('tr', { className: x.n_lines < 2 ? 'weak' : '' },
      el('th', { scope: 'row' }, x.label + (S.state.mode !== 'rotational' && x.state === 'ground' ? ' (lower)' : '')),
      el('td', { className: 'num' }, x.reference ? `${fixed(x.energy, dec)} (held)` : valueError(x.energy, x.error)), el('td', { className: 'num' }, String(x.n_lines)),
      el('td', { className: 'num' }, x.n_lines > 1 ? statNumber(x.rms) : '–'), el('td', { className: 'num' }, fixed(x.calculated, dec)),
      el('td', { className: 'num' }, signed(x.difference, dec))));
    return section('Term values', true, ...data.warnings.map(w => el('p', { className: 'warn' }, w)),
      statTable(['Level', 'Energy (error)', 'Lines', 'rms of its lines', 'Calculated', 'Energy − calc'], rows),
      el('p', { className: 'hint' }, `Each energy is a free parameter, so Energy − calc shows where the model fails. Nothing checks a level with one line. ${data.sigma === null ? '' : `σ̄ = ${statNumber(data.sigma)}, ${data.dof} degrees of freedom.`}${data.components > 1 ? ` The lines join the levels in ${data.components} separate parts; in each, one energy is held.` : ''}`));
  }
  if (kind === 'starts') {
    const names = data.minima[0].params.map(paramLabel), lost = data.failed + data.not_converged;
    const rows = data.minima.map((m, i) => el('tr', {}, el('th', { scope: 'row' }, String(i + 1)), el('td', { className: 'num' }, String(m.count)),
      el('td', { className: 'num' }, statNumber(m.sigma)), ...m.params.map(p => el('td', { className: 'num' }, valueError(p.value, p.error)))));
    return section('Other starting points', true, statTable(['Minimum', 'Starts', 'σ̄', ...names], rows),
      el('p', { className: 'hint' }, `${data.minima.length === 1 ? 'All converged starts led to the same minimum.' : 'The fit has more than one minimum. Compare σ̄ and check which constants make sense.'}${lost ? ` ${lost} of ${data.starts} starts did not converge.` : ''}`));
  }
  return section('Derivative check', true, statTable(['Parameter', 'Largest relative difference', 'At line'], data.derivatives.map(x =>
    el('tr', { className: x.max_relative_difference > 1e-4 ? 'weak' : '' }, el('th', { scope: 'row' }, x.param),
      el('td', { className: 'num' }, statNumber(x.max_relative_difference)), el('td', { className: 'num' }, x.ids.map(i => f.labels?.[idKey(i)]?.label ?? idKey(i)).join(' + '))))),
  el('p', { className: 'hint' }, 'Values around 1e-6 or below are normal. Large values point at a model error or at levels that swap within the step.'));
}

// ---- fit options ---------------------------------------------------------------------------

const optionPost = (k, v) => post('update', { fit_options: { [k]: v } });
function optText(id, k, { empty = false, whole = false } = {}) {
  return new Field($(id), {
    text: true, get: () => S?.state.fit_options[k] ?? '', errors: $(id).parentElement,
    format: v => v === '' ? '' : minus(String(v)),
    send: t => {
      const s = t.replace(/[−–]/g, '-'), v = Number(s);
      if (!t && empty) return optionPost(k, null);
      if (!NUMBER.test(s) || !(v > 0) || whole && !Number.isInteger(v)) {
        return Promise.reject(new Error(whole ? 'Enter a whole number above 0.' : empty ? 'Enter a number above 0, or leave it empty.' : 'Enter a number above 0.'));
      }
      return optionPost(k, v);
    },
  });
}
optText('opt-uncertainty', 'default_uncertainty', { empty: true });
optText('opt-tuning', 'robust_tuning', { empty: true });
optText('opt-iterations', 'max_iterations', { whole: true });
optText('opt-outliers', 'outlier_threshold');
for (const [id, k] of [['opt-method', 'method'], ['opt-robust', 'robust'], ['opt-differences', 'differences']]) {
  $(id).onchange = e => optionPost(k, e.target.value).catch(err => { e.target.value = S.state.fit_options[k]; report(err); });
}
for (const [id, k] of [['opt-scale', 'scale_errors'], ['opt-merge', 'merge_blends']]) {
  $(id).onchange = e => optionPost(k, e.target.checked).catch(err => { e.target.checked = S.state.fit_options[k]; report(err); });
}

/** The constants that constraints and priors can name: [state, name, band id]. */
function constantChoices() {
  const now = S.state.band.id, rot = S.state.mode === 'rotational';
  const energy = S.model.constants.filter(c => FITTABLE.includes(c.kind));
  return [...(rot ? [] : [['te', 'te', now]]), ...(rot ? ['ground'] : ['ground', 'excited']).flatMap(st => energy.map(c => [st, c.name, now]))];
}
function constantSelect(value, choices, label, onchange) {
  const key = k => k.join('.'), list = choices.some(k => key(k) === key(value)) ? choices : [value, ...choices];
  const s = el('select', {}, ...list.map(k => el('option', { value: key(k) }, boundLabel(...k))));
  s.value = key(value);
  s.setAttribute('aria-label', label);
  s.onchange = () => onchange(s.value.split('.'));
  return s;
}
function numberBox(value, label, onchange) {
  const i = textInput(label);
  i.value = minus(String(value));
  i.onchange = () => {
    const s = i.value.trim().replace(/[−–]/g, '-');
    if (!NUMBER.test(s)) { i.setAttribute('aria-invalid', 'true'); say(`${label}: enter a number.`); return; }
    i.removeAttribute('aria-invalid');
    onchange(Number(s));
  };
  return i;
}

function showOptions() {
  const o = S.state.fit_options, box = $('fit-options');
  $('opt-method').value = o.method; $('opt-robust').value = o.robust; $('opt-differences').value = o.differences;
  $('opt-scale').checked = o.scale_errors; $('opt-merge').checked = o.merge_blends;
  $('opt-tuning').disabled = o.robust === 'none';
  const key = JSON.stringify([o.constraints, o.priors, o.calibrate, S.datasets.map(d => [d.id, d.name]), S.model.constants, S.state.band.id, S.state.mode, S.bands.map(b => b.title)]);
  if (box.dataset.key === key) return;
  box.dataset.key = key;
  const choices = constantChoices(), cal = $('opt-calibrate');
  cal.hidden = !S.datasets.length;
  cal.lastElementChild.replaceChildren(...S.datasets.map(d => {
    const s = el('select', {}, ...[['none', 'no'], ['offset', 'offset'], ['scale', 'scale'], ['both', 'offset and scale']].map(([v, t]) => el('option', { value: v }, t)));
    s.value = o.calibrate[d.id] ?? 'none';
    s.setAttribute('aria-label', `Calibrate ${d.name}`);
    s.onchange = () => optionPost('calibrate', { ...o.calibrate, [d.id]: s.value }).catch(report);
    return el('label', {}, el('span', {}, d.name), s);
  }));
  const send = (k, list) => optionPost(k, list).catch(e => { box.dataset.key = ''; showOptions(); report(e); });
  $('opt-constraints').replaceChildren(...o.constraints.map((c, i) => {
    const change = part => send('constraints', o.constraints.map((x, k) => k === i ? { ...x, ...part } : x));
    const drop = el('button', { className: 'plain', title: 'Remove this constraint' }, '×');
    drop.setAttribute('aria-label', `Remove the constraint on ${boundLabel(...c.param)}`);
    drop.onclick = () => send('constraints', o.constraints.filter((_, k) => k !== i));
    return el('div', { className: 'rule' }, constantSelect(c.param, choices, 'Constrained constant', v => change({ param: v })), el('span', {}, '='),
      numberBox(c.factor, 'Factor', v => change({ factor: v })), el('span', {}, '×'), constantSelect(c.source, choices, 'Source constant', v => change({ source: v })),
      el('span', {}, '+'), numberBox(c.offset, 'Offset', v => change({ offset: v })), drop);
  }));
  $('opt-priors').replaceChildren(...o.priors.map((c, i) => {
    const change = part => send('priors', o.priors.map((x, k) => k === i ? { ...x, ...part } : x));
    const drop = el('button', { className: 'plain', title: 'Remove this prior' }, '×');
    drop.setAttribute('aria-label', `Remove the prior on ${boundLabel(...c.param)}`);
    drop.onclick = () => send('priors', o.priors.filter((_, k) => k !== i));
    return el('div', { className: 'rule' }, constantSelect(c.param, choices, 'Constant with a prior', v => change({ param: v })), el('span', {}, '='),
      numberBox(c.value, 'Prior value', v => change({ value: v })), el('span', {}, '±'), numberBox(c.uncertainty, 'Prior uncertainty', v => change({ uncertainty: v })), drop);
  }));
  $('add-constraint').disabled = choices.length < 2;
  $('add-prior').disabled = !choices.length;
}
const constantValue = ([state, name]) => state === 'te' ? S.state.te : S.state.constants[state][name];
$('add-constraint').onclick = () => {
  const c = constantChoices(), ex = c.find(k => k[0] === 'excited');
  const param = ex ?? c[1], source = (ex && c.find(k => k[0] === 'ground' && k[1] === ex[1])) ?? c[0];
  post('update', { fit_options: { constraints: [...S.state.fit_options.constraints, { param, source, factor: 1, offset: 0 }] } }).catch(report);
};
$('add-prior').onclick = () => {
  const c = constantChoices(), param = c.find(k => k[0] !== 'te') ?? c[0], v = constantValue(param);
  post('update', { fit_options: { priors: [...S.state.fit_options.priors, { param, value: v, uncertainty: Math.abs(v) * 0.01 || 1e-6 }] } }).catch(report);
};

// ---- assignments from an SPFIT .lin file ------------------------------------------------

$('import-lin').onclick = () => $('lin-file').click();
$('lin-file').onchange = async e => {
  const file = e.target.files[0];
  e.target.value = '';
  if (!file || !S) return;
  const unit = el('select', { id: 'lin-unit' }, ...Object.entries(UNIT).map(([v, t]) => el('option', { value: v }, t)));
  unit.value = 'MHz';
  const answer = await ask(`Import assignments from ${file.name}`, [
    el('p', {}, el('label', { htmlFor: 'lin-unit' }, 'Positions in '), unit),
    `The quantum numbers of each level must be those of the model, in its order: ${S.model.qn_names.join(', ')}. Lines at the same position become blends.`],
  [['Cancel', ''], ['Import', 'yes', true]]);
  if (!answer) return;
  try {
    const text = await file.text();
    const doc = await change(() => call('POST', 'import/lin', { body: new Blob([text]), query: { unit: unit.value } }));
    const r = doc.imported, missed = r.unmatched, n = r.added + r.replaced;
    say(`Imported ${n} assignment${n === 1 ? '' : 's'} from ${file.name}${r.replaced ? ` (${r.replaced} replaced)` : ''}. Undo removes them.`);
    if (missed.length || r.note) {
      await ask('Not everything was imported', [...(r.note ? [r.note] : []),
        ...(missed.length ? [`${missed.length} line${missed.length === 1 ? '' : 's'} did not match a level of this model:`,
          el('ul', {}, ...missed.slice(0, 200).map(m => el('li', {}, `Line ${m.line}: ${m.text}`)))] : [])],
      [['OK', 'ok', true]]);
    }
  } catch (err) { if (err.kind === 'rejected') notice(`${file.name} was not imported. ${err.message}`); else report(err); }
};

// ---- constants from an SPFIT .par or .var file --------------------------------------------

$('import-par').onclick = () => {
  const input = el('input', { type: 'file', accept: '.par,.var' });
  input.onchange = async () => {
    const file = input.files[0];
    if (!file || !S) return;
    if (S.assignments.length && !await ask(`Import constants from ${file.name}`, ['If the file is for another model, the model changes and the assignments are removed. You can undo this.'],
      [['Cancel', ''], ['Import', 'yes', true]])) return;
    try {
      const text = await file.text();
      const r = (await change(() => call('POST', 'import/par', { body: new Blob([text]) }))).imported;
      say(`Imported the constants of ${r.states === 2 ? 'two states' : 'one state'} from ${file.name}. Undo restores the old ones.`);
      if (r.notes.length) await ask('Not everything was imported', r.notes, [['OK', 'ok', true]]);
    } catch (err) { if (err.kind === 'rejected') notice(`${file.name} was not imported. ${err.message}`); else report(err); }
  };
  input.click();
};

// ---- tables of levels and lines -------------------------------------------------------

const PAGE = 200;
const table = { sort: {}, filter: { ground: '', excited: '', lines: '' }, shown: '', rows: [], total: 0, busy: false };

/** [title, column to sort by, value of a row, numeric?]; the filter knows the columns by the same names. */
function tableColumns(kind) {
  const E = v => fixed(v, S.state.units === 'cm-1' ? 4 : 1);
  if (kind === 'lines') return [['Frequency', 'nu', r => showFreq(r.freq), true], ['Upper', '', r => r.upper_label], ['Lower', '', r => r.lower_label],
    ['Relative', 'int', r => sig(r.intensity), true], ['E lower', "E''", r => E(r.E), true]];
  return [...S.model.qn_names.map((n, i) => [n, n, r => n === 'e/f' ? (r.qn[i] > 0 ? 'e' : 'f') : String(r.qn[i]), true]), ['Energy', 'E', r => E(r.E), true],
    ...(kind === 'ground' || S.state.mode === 'rotational' ? [['Population', 'pop', r => `${sig(100 * r.pop)}%`, true]] : [])];
}

async function showTable(more = false) {
  if ($('panel-levels').hidden) return;
  const kind = $('table-kind'), rot = S.state.mode === 'rotational';
  kind.options[1].hidden = kind.options[1].disabled = rot;
  if (rot && kind.value === 'excited') kind.value = 'ground';
  const k = kind.value, filter = table.filter[k], [by, down] = table.sort[k] ?? [k === 'lines' ? 'nu' : '', false];
  const key = JSON.stringify([S.revision, k, filter, by, down]);
  if (!more && key === table.shown || table.busy) return;
  table.busy = true; table.shown = key;
  let ok = true;
  try {
    const r = await call('GET', `table/${k}`, { query: { filter, sort: by, descending: down ? 1 : 0, limit: PAGE, offset: more ? table.rows.length : 0 } });
    table.rows = more ? [...table.rows, ...r.rows] : r.rows;
    table.total = r.total;
    $('table-note').textContent = `${S.bands.length > 1 ? `${currentBand().title}: ` : ''}${r.total.toLocaleString('en')} ${k === 'lines' ? 'line' : 'level'}${r.total === 1 ? '' : 's'}${table.rows.length < r.total ? `, first ${table.rows.length} shown` : ''}. `
      + (k === 'lines' ? 'Click one to see it in the plot.' : 'Click one to list its lines.');
    $('table-note').className = 'hint';
    drawTable(k, by, down);
  } catch (e) {
    ok = e.kind === 'rejected';
    if (ok) { $('table-note').textContent = e.message; $('table-note').className = 'error'; $('table').hidden = $('table-more').hidden = true; } else { table.shown = ''; report(e); }
  }
  table.busy = false;
  if (ok) showTable();                    // in case something changed meanwhile
}

function drawTable(kind, by, down) {
  const columns = tableColumns(kind);
  $('table').tHead.replaceChildren(el('tr', {}, ...columns.map(([title, name, , number]) => {
    const on = name && name === by, th = el('th', { scope: 'col', className: number ? 'num' : '' });
    if (!name) { th.append(title); return th; }
    const b = el('button', { title: name === title ? `Sort by ${title}` : `Sort by ${title}. Its name in a filter is ${name}` }, `${title} `, el('span', {}, on ? (down ? '▾' : '▴') : ''));
    b.onclick = () => { table.sort[kind] = [name, on && !down]; showTable(); };
    th.setAttribute('aria-sort', on ? (down ? 'descending' : 'ascending') : 'none');
    th.append(b);
    return th;
  })));
  $('table').tBodies[0].replaceChildren(...table.rows.map(r => {
    const tr = el('tr', { tabIndex: 0 }, ...columns.map(([, , f, number]) => el('td', { className: number ? 'num' : '' }, f(r))));
    const use = () => {
      if (kind === 'lines') {
        if (assigning) return;
        inSpectrum(); plot.highlight = r.freq; plot.centre(r.freq); plot.draw();
        return;
      }
      listLinesOf(kind, r.qn);
    };
    tr.onclick = use;
    tr.onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); use(); } };
    return tr;
  }));
  $('table').hidden = !table.rows.length;
  $('table-more').hidden = table.rows.length >= table.total;
}
const filterField = new Field($('table-filter'), { text: true, get: () => table.filter[$('table-kind').value], errors: $('panel-levels'),
  send: async t => { table.filter[$('table-kind').value] = t; showTable(); } });
$('table-kind').onchange = () => { filterField.revert(); showTable(); };
$('table-more').onclick = () => showTable(true);
$('table-save').onclick = () => {
  const k = $('table-kind').value, [by, down] = table.sort[k] ?? ['', false];
  download(k, { format: 'tsv', filter: table.filter[k], sort: by, descending: down ? 1 : 0 }, 'table');
};

// ---- data sets: tabs above the plot, the Data section on the left ----------------------

const dataPath = id => `data/${encodeURIComponent(id)}`;
let renaming = null;                      // id of the tab whose name is being edited

async function selectData(id) {
  if (!S || currentData()?.id === id) return;
  try { await post(dataPath(id), { select: true }); } catch (e) { report(e); }
}

function removeData(d) {
  change(() => call('DELETE', dataPath(d.id))).then(() => say(`${d.name} removed. Undo brings it back.`)).catch(report);
}

/** The tabs above the plot: one per data set, or "Simulation" when there is none. */
const viewTabs = new Map();               // id -> {wrap, tab, name, swatch}
function showViews() {
  const box = $('views'), cur = currentData();
  const key = JSON.stringify([S.datasets.map(d => [d.id, d.name, d.current, seriesSlot.get(d.id)]), renaming]);
  if (box.dataset.key === key) return;
  box.dataset.key = key;
  const held = box.contains(document.activeElement) && document.activeElement.getAttribute('role') === 'tab';
  const list = S.datasets.length ? S.datasets : [{ id: 'sim', name: 'Simulation', current: true, simulation: true }];
  for (const id of [...viewTabs.keys()]) if (!list.some(d => d.id === id)) { viewTabs.get(id).wrap.remove(); viewTabs.delete(id); }
  const nodes = list.map(d => {
    let t = viewTabs.get(d.id);
    if (!t) viewTabs.set(d.id, t = makeTab(d));
    t.data = d;
    if (t.name.textContent !== d.name) t.name.textContent = d.name;
    t.tab.title = d.simulation ? 'The simulation by itself. Import data to compare.' : `${d.name}. Double-click or F2 to rename.`;
    t.tab.setAttribute('aria-selected', d.current);
    t.tab.tabIndex = d.current ? 0 : -1;
    t.wrap.classList.toggle('sel', d.current);
    if (!d.simulation) t.swatch.style.background = `var(--data-${seriesSlot.get(d.id)})`;
    const editing = renaming === d.id;
    t.tab.hidden = editing; t.close && (t.close.hidden = editing);
    if (editing && !t.input) t.wrap.prepend(t.input = renameInput(d));
    if (!editing && t.input) { t.input.remove(); t.input = null; }
    return t.wrap;
  });
  if (nodes.some((n, i) => box.children[i] !== n) || box.children.length !== nodes.length) box.replaceChildren(...nodes);
  const sel = `view-${cur?.id ?? 'sim'}`;
  $('plot').setAttribute('aria-labelledby', sel);
  if (held && !renaming) $(sel)?.focus();
}

function makeTab(d) {
  const swatch = el('i', { className: 'swatch' }), name = el('span', { className: 'name' });
  const tab = el('button', { id: `view-${d.id}` }, ...(d.simulation ? [] : [swatch]), name);
  tab.setAttribute('role', 'tab'); tab.setAttribute('aria-controls', 'plot');
  const wrap = el('div', { className: 'vtab' }, tab);
  wrap.setAttribute('role', 'presentation');
  const t = { wrap, tab, name, swatch, data: d, close: null, input: null };
  tab.onkeydown = e => tabKey(e, t);
  if (d.simulation) return t;
  const close = el('button', { className: 'close', tabIndex: -1, title: 'Remove this data (Delete)' }, '×');
  close.setAttribute('aria-hidden', 'true');
  close.onclick = () => removeData(t.data);
  wrap.append(close);
  t.close = close;
  tab.onclick = () => selectData(t.data.id);
  tab.ondblclick = () => startRename(t.data.id);
  wrap.oncontextmenu = e => { e.preventDefault(); tabMenu(t, e.clientX, e.clientY); };
  return t;
}

function tabKey(e, t) {
  const tabs = [...$('views').querySelectorAll('[role=tab]')], i = tabs.indexOf(t.tab);
  const go = { ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: tabs.length - 1 }[e.key];
  if (go !== undefined) {
    e.preventDefault();
    const next = tabs.at(go % tabs.length);
    next.focus();
    selectData(next.id.slice(5));
  } else if (t.data.simulation) {
    return;
  } else if (e.key === 'F2') { e.preventDefault(); startRename(t.data.id); }
  else if (e.key === 'Delete') { e.preventDefault(); removeData(t.data); }
  else if (e.key === 'ContextMenu' || e.key === 'F10' && e.shiftKey) {
    e.preventDefault();
    const r = t.tab.getBoundingClientRect();
    menuOpened = performance.now();
    tabMenu(t, r.left + 8, r.bottom);
  }
}

function tabMenu(t, x, y) {
  openMenu([['Rename…', () => startRename(t.data.id)], ['Remove', () => removeData(t.data)]], x, y, t.tab, `${t.data.name}`);
}

function startRename(id) {
  if (!S?.datasets.some(d => d.id === id)) return;
  renaming = id;
  showViews();
  viewTabs.get(id)?.input?.select();
  viewTabs.get(id)?.input?.focus();
}

/** The box that replaces a tab while it is renamed: Enter or leaving it saves, Esc cancels. */
function renameInput(d) {
  const input = el('input', { type: 'text', value: d.name, maxLength: 100, className: 'rename', autocomplete: 'off', spellcheck: false });
  input.setAttribute('aria-label', `New name for ${d.name}`);
  let done = false;
  const finish = async save => {
    if (done) return;
    done = true;
    const name = input.value.trim();
    renaming = null;
    showViews();
    $(`view-${d.id}`)?.focus();
    if (!save || name === d.name) return;
    if (!name) { say('A name cannot be empty. The old one is kept.'); return; }
    try { await post(dataPath(d.id), { name }); say(`Renamed to ${name}. Undo brings the old name back.`); } catch (e) { report(e); }
  };
  input.onkeydown = e => {
    if (e.key === 'Enter') { e.preventDefault(); finish(true); }
    else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); finish(false); }
  };
  input.onblur = () => finish(true);
  return input;
}

// The Data section shows the data set of the selected tab.
const dataFields = [['data-name', 'name'], ['data-shift', 'shift'], ['data-scale', 'scale'], ['data-offset', 'offset'], ['data-x-scale', 'x_scale']]
  .map(([id, k]) => new Field($(id), {
    text: k === 'name', get: () => currentData()?.[k], steps: k === 'name' ? null : stepValue,
    send: (v, key) => {
      const d = currentData();
      if (!d) return Promise.reject(new Error('No data is selected.'));
      return post(dataPath(d.id), { [k]: v, ...merged(key) }, key);
    },
  }));

function showData() {
  const d = currentData();
  $('no-data').hidden = !!d; $('data-props').hidden = !d;
  if (!d) return;
  const key = JSON.stringify([d, S.state.units, S.bands.map(b => [b.id, b.title])]);
  if ($('data-props').dataset.key === key) return;
  $('data-props').dataset.key = key;
  const span = d.x_max - d.x_min, dec = span > 0 ? Math.min(6, Math.max(0, 3 - Math.floor(Math.log10(span)))) : 3;
  const skipped = d.skipped ? ` (${d.skipped.toLocaleString('en')} line${d.skipped === 1 ? '' : 's'} skipped)` : '';
  const read = READ_AS[d.read_as] ?? d.read_as;
  const facts = [['File', d.file], ['Points', d.n.toLocaleString('en') + skipped],
    ['Range', `${fixed(d.x_min, dec)} to ${fixed(d.x_max, dec)} ${UNIT[S.state.units]}`],
    ['Read as', d.read_as === S.state.units ? read : `${read}, converted`]];
  $('data-facts').replaceChildren(...facts.flatMap(([k, v]) => [el('dt', {}, k), el('dd', { title: v }, v)]));
  $('data-fit').checked = d.fit;
  const box = $('data-bands');
  box.hidden = S.bands.length < 2;
  box.lastElementChild.replaceChildren(...S.bands.map(b => {
    const c = el('input', { type: 'checkbox', checked: !d.bands.length || d.bands.includes(b.id) });
    c.dataset.id = b.id;
    c.onchange = () => {
      const on = [...box.querySelectorAll('input:checked')].map(i => i.dataset.id);
      if (!on.length) { c.checked = true; say('Keep at least one band.'); return; }
      post(dataPath(d.id), { bands: on.length === S.bands.length ? [] : on }).catch(e => { $('data-props').dataset.key = ''; showData(); report(e); });
    };
    return el('label', {}, c, b.title);
  }));
}
$('data-fit').onchange = e => {
  const d = currentData();
  if (d) post(dataPath(d.id), { fit: e.target.checked }).catch(err => { e.target.checked = d.fit; report(err); });
};
for (const id of ['data-import', 'no-data-import', 'tab-import']) $(id).onclick = () => $('data-file').click();
$('no-data-simulate').onclick = () => {
  plot.showFull();
  canvas.focus();
  say('The plot shows the simulation. Change the constants and parameters on the left; the plot follows.');
};

// ---- menus -----------------------------------------------------------------------------

let menuOpened = 0, menuBack = null;      // when a menu was opened by a key; where focus returns
const menuItems = () => [...$('menu').querySelectorAll('[role=menuitem]:not(:disabled)')];

/** A menu at (x, y) of the window. `items` are [label, action] or '-' for a line between groups. */
function openMenu(items, x, y, back, label = 'Plot') {
  const m = $('menu');
  hideNear(); $('tip').hidden = true;
  m.setAttribute('aria-label', label);
  m.replaceChildren(...items.map(it => {
    if (it === '-') { const line = el('div', { className: 'msep' }); line.setAttribute('role', 'separator'); return line; }
    const [text, act] = it, b = el('button', { tabIndex: -1 }, text);
    b.setAttribute('role', 'menuitem');
    b.onclick = () => { closeMenu(); act(); };
    return b;
  }));
  menuBack = back;
  m.hidden = false;
  const w = m.offsetWidth, h = m.offsetHeight;
  m.style.left = `${clamp(x, 4, innerWidth - w - 4)}px`;
  m.style.top = `${y + h > innerHeight - 4 ? Math.max(4, y - h) : y}px`;
  menuItems()[0]?.focus();
}
function closeMenu(focus = true) {
  if ($('menu').hidden) return;
  $('menu').hidden = true;
  if (focus) menuBack?.focus({ preventScroll: true });
}
$('menu').addEventListener('keydown', e => {
  const b = menuItems(), i = b.indexOf(document.activeElement);
  const go = { ArrowDown: (i + 1) % b.length, ArrowUp: (i - 1 + b.length) % b.length, Home: 0, End: b.length - 1 }[e.key];
  if (go !== undefined) { e.preventDefault(); b[go]?.focus(); }
  else if (e.key === 'Escape' || e.key === 'Tab') { e.preventDefault(); e.stopPropagation(); closeMenu(); }
});

/** The menu of the plot at frequency f; `hit` is the assignment whose marker was clicked. */
function plotMenu(f, x, y, hit, cx, cy) {
  const a = hit && S.assignments.find(q => q.id === hit), line = plot.nearest(f, 40, 1)[0], here = showFreq(f);
  const items = [];
  if (a) items.push([`Remove assignment ${a.label}`, () => post('assignments/remove', { ids: [a.id] })
    .then(() => say(`${a.label} removed. Undo brings it back.`)).catch(report)], '-');
  if (line) items.push([`Assign line here: ${line.label}…`, () => assignNearest(line)]);
  items.push(['Lines near here', () => openNear(f, x, y)], '-',
    ['Zoom in here', () => plot.zoom(0.5, f)], ['Zoom out', () => plot.zoom(2, f)], ['Full range', () => plot.showFull()], '-');
  if (line && S.state.mode === 'electronic') items.push([`Set Te so ${line.label} lands here`, () => teToHere(line, f)]);
  items.push([`Copy frequency ${here}`, () => copyText(here)]);
  if (currentData()) items.push(['Rename this plot…', () => startRename(currentData().id)]);
  items.push(['Export visible range…', exportVisible], '-',
    [plot.simulation ? 'Hide simulation' : 'Show simulation', () => { plot.simulation = !plot.simulation; showView(); plot.draw(); }],
    [plot.sticks ? 'Hide lines (sticks)' : 'Show lines (sticks)', () => $('sticks').click()]);
  openMenu(items, cx, cy, canvas);
}

canvas.addEventListener('keydown', e => {
  if (e.key !== 'ContextMenu' && !(e.key === 'F10' && e.shiftKey)) return;
  e.preventDefault();
  const f = plot.cursor ?? (plot.lo + plot.hi) / 2, x = plot.x(f), y = (plot.L?.sim[0] ?? 40) + 10;
  const r = canvas.getBoundingClientRect();
  menuOpened = performance.now();
  if (S) plotMenu(f, x, y, null, r.left + x, r.top + y);
});

/** The simulated line behind a drawn one, with its quantum numbers. */
async function lineAt(l) {
  const { lines } = await call('GET', 'near', { query: { freq: l.freq, tol: Math.max(plot.perPixel / 2, Math.abs(l.freq) * 1e-12) } });
  return lines.find(q => fullLabel(q) === l.label) ?? lines[0] ?? null;
}
async function assignNearest(l) {
  try { const q = await lineAt(l); if (q) startAssign(q); else say('No simulated line here.'); } catch (e) { report(e); }
}
async function teToHere(l, f) {
  try {
    const q = await lineAt(l);
    if (!q) return;
    if (q.band && q.band !== S.state.band.id) { say(`${q.label} belongs to ${q.band_name}. Select that band first.`); return; }
    const te = Number((S.state.te + f - q.freq).toFixed(decimals()));
    await post('update', { te });
    say(`Te set to ${te}. Undo brings the old value back.`);
  } catch (e) { report(e); }
}
async function copyText(text) {
  try { await navigator.clipboard.writeText(text); say(`Copied ${text}.`); } catch { say(`Could not copy. The frequency is ${text}.`); }
}
async function exportVisible() {
  const cur = currentData(), range = `${showFreq(plot.lo)} to ${showFreq(plot.hi)} ${UNIT[S.state.units]}`;
  const what = cur ? await ask('Export the visible range', [`From ${range}. Which spectrum?`, `The measured one is ${cur.name}, with its shift, scale and offset.`],
    [['Cancel', ''], ['Measured', 'data'], ['Simulated', 'sim', true]]) : 'sim';
  await settled();
  if (what === 'sim') download('spectrum', exportRange('view'));
  else if (what === 'data') download('data', { id: cur.id, lo: plot.lo, hi: plot.hi });
}

// ---- dialogs and files ----------------------------------------------------------------

/** Show a dialog. `body` holds strings or nodes; `buttons` are [label, value, primary?]. */
function ask(title, body, buttons) {
  const d = $('dialog');
  if (d.open) return Promise.resolve('');
  let main, answer;
  const reply = new Promise(resolve => { answer = resolve; });
  d.replaceChildren(el('h2', { id: 'dialog-title' }, title), ...body.map(b => typeof b === 'string' ? el('p', {}, b) : b),
    el('div', { className: 'buttons' }, ...buttons.map(([label, value, primary]) => {
      const b = el('button', { className: primary ? 'primary' : '' }, label);
      b.onclick = () => { d.close(); answer(value); };
      if (primary) main = b;
      return b;
    })));
  d.showModal();
  main?.focus();
  d.onclose = () => { if (!d.open) answer(''); };    // Esc; a late event may meet the next dialog
  return reply;
}

/** Read each file, show what it holds, and add it, or add it and fit the simulation to it. */
async function importData(files) {
  if (!S) return;
  for (const f of files) if (!(await importOne(f))) break;
}

async function importOne(file) {
  let p;
  busy(1);
  try { p = await call('POST', 'data/preview', { body: file, query: { name: file.name } }); }
  catch (e) {
    if (e.kind === 'rejected') notice(`${file.name} was not imported. ${e.message}`); else report(e);
    return e.kind === 'rejected';
  } finally { busy(-1); }
  const num = v => minus(String(Number(v.toPrecision(10))));
  const unit = el('select', { id: 'import-unit' }, ...Object.entries(READ_AS).map(([v, t]) => el('option', { value: v }, t)));
  unit.value = p.guess;
  const skipped = p.skipped ? ` (${p.skipped.toLocaleString('en')} other lines skipped)` : '';
  const facts = el('dl', {}, el('dt', {}, 'Points'), el('dd', {}, p.n.toLocaleString('en') + skipped),
    el('dt', {}, 'Range'), el('dd', {}, `${num(p.x_min)} to ${num(p.x_max)}`),
    el('dt', {}, el('label', { htmlFor: 'import-unit' }, 'Positions in')), el('dd', {}, unit));
  const guess = p.guess === S.state.units ? 'The positions look like the units of the page.'
    : `The positions look like ${READ_AS[p.guess]}. Change this if it is wrong.`;
  const answer = await ask(`Import ${p.name}`, [facts, el('p', { className: 'hint' }, guess),
    'Set up simulation also shows the range of the data, switches to its units and, if needed, moves Te into it.'],
  [['Cancel', ''], ['Import', 'add'], ['Import and set up simulation', 'setup', true]]);
  if (!answer) return true;
  const chosen = unit.value, done = [];
  try {
    if (answer === 'setup' && chosen in PER_WAVENUMBER && chosen !== S.state.units) {
      await post('update', { units: chosen });
      done.push(`units ${UNIT[chosen]}`);
    }
    const x_unit = chosen === S.state.units ? 'native' : chosen;
    await change(() => call('POST', 'data', { query: { preview: p.key, x_unit } }));
    notice(null);
    if (answer === 'setup') await setUpSimulation(done); else say(`Imported ${p.name}.`);
  } catch (e) {
    if (e.kind === 'rejected') notice(`${p.name} was not imported. ${e.message}`); else report(e);
    return e.kind === 'rejected';
  }
  return true;
}

/** Show the range of the new data set and move the simulation into it. */
async function setUpSimulation(done) {
  await settled();
  const d = currentData();
  if (!d) return;
  const lo = d.x_min, hi = d.x_max, st = S.stats;
  if (S.state.mode === 'electronic') {
    const centre = Number(((lo + hi) / 2).toFixed(clamp(4 - Math.floor(Math.log10(hi - lo || 1)), 0, 10)));
    const inside = st.n_lines && st.freq_max >= lo && st.freq_min <= hi;
    const move = !inside || await ask('Move Te?', [`The simulation already overlaps ${d.name}. Move Te to the centre of the data, ${centre}?`],
      [['Keep Te', 'keep', true], ['Move Te', 'move']]) === 'move';
    if (move) { await post('update', { te: centre }); done.push(`Te ${centre}`); }
  }
  await settled();
  const pad = (hi - lo) * 0.02 || Math.abs(lo) * 1e-6 || 1;
  plot.setRange(lo - pad, hi + pad);
  say(`Imported ${d.name}${done.length ? `: ${done.join(', ')}` : ''}. The plot shows the range of the data.`);
}

async function openProject(file) {
  if (!S) return;
  await settled();
  if (unsaved()) {
    const a = await ask('Replace the current session?',
      [`Opening ${file.name} replaces the constants, data and assignments. The current ones have changes that are not saved.`],
      [['Cancel', ''], ['Open without saving', 'open'], ['Save, then open', 'save', true]]);
    if (!a || (a === 'save' && !(await save()))) return;
  }
  try {
    const doc = await change(async () => { const d = await call('POST', 'open', { body: file, query: { name: file.name } }); epoch++; return d; });
    setSaved(doc.revision); showUnsaved();
    fit = null; showFit(); notice(null); stopAssign();
    for (const f of fields) f.revert();
    resetView();
    say(`Opened ${file.name}.`);
    if (doc.notes?.length) {
      await ask('Opened a SpecView file', ['The constants were converted and all levels calculated anew. Please check:',
        el('ul', {}, ...doc.notes.map(n => el('li', {}, n)))], [['OK', 'ok', true]]);
    }
  } catch (e) { if (e.kind === 'rejected') notice(`${file.name} was not opened. ${e.message}`); else report(e); }
}

/** Fetch an export with the token, then hand it to the browser as a download. */
async function download(kind, query, path = 'export') {
  busy(1);
  try {
    const r = await request('GET', `${path}/${kind}`, { query }), blob = await r.blob();
    const cd = r.headers.get('Content-Disposition') ?? '', utf8 = /filename\*=UTF-8''([^;]+)/i.exec(cd)?.[1];
    const name = utf8 ? decodeURIComponent(utf8) : /filename="?([^";]+)"?/i.exec(cd)?.[1];
    const a = el('a', { href: URL.createObjectURL(blob), download: name || (kind === 'project' ? 'spectrum.specnu.json' : `${kind}.txt`) });
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
    say(`Downloaded ${a.download}.`);
    return true;
  } catch (e) { report(e); return false; } finally { busy(-1); }
}

async function save() {
  if (document.activeElement?.matches('input[type=text]')) document.activeElement.blur();   // commit what is typed
  await settled();
  const rev = S.revision;
  if (!(await download('project'))) return false;
  setSaved(rev); showUnsaved();
  return true;
}

$('save').onclick = () => { if (S) save(); };
$('open').onclick = () => $('open-file').click();
$('import').onclick = () => $('data-file').click();
for (const [id, use] of [['open-file', f => openProject(f[0])], ['data-file', importData]]) {
  $(id).onchange = e => { const f = [...e.target.files]; e.target.value = ''; if (f.length) use(f); };
}

let dragDepth = 0;
const onFiles = (type, f) => addEventListener(type, e => { if (e.dataTransfer?.types.includes('Files')) { e.preventDefault(); f(e); } });
onFiles('dragenter', () => { dragDepth++; $('drop').hidden = false; });
onFiles('dragover', () => {});
onFiles('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; $('drop').hidden = true; } });
onFiles('drop', async e => {
  dragDepth = 0; $('drop').hidden = true;
  const projects = [], data = [];
  for (const f of [...e.dataTransfer.files]) {
    const head = await f.slice(0, 200).text().catch(() => '');
    (/\.(json|svw|asn)$/i.test(f.name) || head.includes('"specnu-project"') ? projects : data).push(f);
  }
  if (projects.length > 1) { notice('Drop one project at a time.'); return; }
  if (projects.length) await openProject(projects[0]);
  if (data.length) await importData(data);
});

// ---- ab initio --------------------------------------------------------------------------

const AB = { job: null, options: null, following: false, checkTimer: 0, checkSeq: 0 };
const AB_FIELDS = { xyz: 'ab-xyz', units: 'ab-units', charge: 'ab-charge', multiplicity: 'ab-mult', method: 'ab-method',
  basis: 'ab-basis', isotopes: 'ab-isotopes', state: 'ab-state', optimize: 'ab-optimize', frequencies: 'ab-frequencies', anharmonic: 'ab-anharmonic' };
const AB_WATER = 'O   0.000000   0.000000   0.117300\nH   0.000000   0.757200  -0.469200\nH   0.000000  -0.757200  -0.469200';
const AB_STAGES = { start: 'Starting', optimize: 'Optimising the geometry', scf: 'Final SCF', properties: 'Dipole moment', frequencies: 'Harmonic frequencies', anharmonic: 'Anharmonic force field' };

function abInput() {
  const v = id => $(id).value.trim();
  return { xyz: $('ab-xyz').value, units: v('ab-units'), charge: v('ab-charge') || '0', multiplicity: v('ab-mult') || null,
    method: v('ab-method'), basis: v('ab-basis'), isotopes: v('ab-isotopes'), state: v('ab-state'),
    optimize: $('ab-optimize').checked, frequencies: $('ab-frequencies').checked || $('ab-anharmonic').checked,
    ...($('ab-anharmonic').checked ? { anharmonic: true } : {}) };
}
/** After a reload of the page the boxes are empty, but the server still knows what was calculated. */
function abRestore(input) {
  if (!input || $('ab-xyz').value.trim()) return;
  for (const [k, id] of Object.entries(AB_FIELDS)) {
    const v = input[k], box = $(id);
    if (box.type === 'checkbox') box.checked = !!v;
    else if (v !== undefined && !(k === 'state' && S.state.mode === 'rotational')) box.value = v ?? '';
  }
  abShowAnharmonic();
}
/** Anharmonic constants need the harmonic ones. */
function abShowAnharmonic() {
  const on = $('ab-anharmonic').checked, box = $('ab-frequencies');
  if (on) box.checked = true;
  box.disabled = on;
}
/** Show a message of the server next to the input it is about. */
function abError(message, field) {
  for (const id of Object.values(AB_FIELDS)) $(id).removeAttribute('aria-invalid');
  const id = AB_FIELDS[field];
  if (id && message) $(id).setAttribute('aria-invalid', 'true');
  const label = id && document.querySelector(`label[for=${id}]`)?.textContent;
  $('ab-error').textContent = message ? (label ? `${label}: ${message}` : message) : '';
}
function abShowCheck(c) {
  const parts = c ? [`${c.natom} atoms, ${c.nbf} basis functions (${c.basis})`, ...c.warnings] : [];
  $('ab-check').textContent = parts.join('. ');
}
/** Check the input as it is typed, so mistakes show before Run. */
function abCheckSoon() {
  clearTimeout(AB.checkTimer);
  AB.checkTimer = setTimeout(async () => {
    const seq = ++AB.checkSeq, input = abInput();
    if (!input.xyz.trim()) { abError(null); abShowCheck(null); return; }
    try {
      const c = await call('POST', 'abinitio/check', { json: input });
      if (seq === AB.checkSeq) { abError(null); abShowCheck(c); }
    } catch (e) {
      if (seq !== AB.checkSeq) return;
      if (e.kind === 'rejected') { abError(e.message, e.field); abShowCheck(null); } else report(e);
    }
  }, 350);
}

async function openAbinitio() {
  if (!S) return;
  const d = $('abinitio');
  if (d.open) return;
  const rotational = S.state.mode === 'rotational';
  $('ab-state').querySelector('[value=excited]').disabled = rotational;
  if (rotational) $('ab-state').value = 'ground';
  d.showModal();
  $(AB.job?.result ? 'ab-result-title' : 'ab-xyz')?.focus();
  try {
    if (!AB.options) {
      AB.options = await call('GET', 'abinitio/options');
      const basis = $('ab-basis'), keep = basis.value;
      basis.replaceChildren(...AB.options.basis_sets.map(b => el('option', { value: b }, b)));
      basis.value = AB.options.basis_sets.includes(keep) ? keep : 'STO-3G';
      $('ab-anharmonic-label').hidden = !AB.options.anharmonic;
    }
    const j = await call('GET', 'abinitio/job');
    if (j.running || j.result || j.error) { AB.job = j; abRestore(j.input); abShow(); if (j.running) abFollow(); }
  } catch (e) { report(e); }
}

function abProgressText(j) {
  const parts = [AB_STAGES[j.stage] ?? j.stage];
  if (j.stage === 'optimize' && j.step) parts.push(`step ${j.step}`);
  if (j.stage !== 'optimize' && j.total) parts.push(`${j.done} of ${j.total} displaced geometries`);
  if (j.scf_iteration) parts.push(`SCF iteration ${j.scf_iteration}`);
  if (j.energy !== null) parts.push(`E = ${fixed(j.energy, 8)} Eh`);
  return `${j.cancelled ? 'Cancelling' : parts.join(', ')} · ${Math.round(j.seconds)} s`;
}

/** Bring the dialog in step with AB.job. */
function abShow() {
  const j = AB.job, run = !!j?.running, r = j?.result;
  $('ab-input').disabled = run;
  $('ab-run').hidden = run; $('ab-cancel').hidden = !run;
  $('ab-progress').hidden = !run;
  if (run) {
    const bar = $('ab-progress').firstElementChild;
    if (j.stage !== 'optimize' && j.total) bar.value = j.done / j.total; else bar.removeAttribute('value');
    $('ab-progress').lastElementChild.textContent = abProgressText(j);
  }
  for (const id of ['ab-apply', 'ab-copy', 'ab-save']) $(id).hidden = run || !r;
  abVibrations(run ? null : r);
  $('ab-apply').disabled = !r?.can_apply;
  $('ab-result').hidden = run || !r;
  if (!run && r) abResult(r);
}

async function abFollow() {
  if (AB.following) return;
  AB.following = true;
  let lost = 0;
  try {
    while (AB.job?.running) {
      abShow();
      await new Promise(done => setTimeout(done, 300));
      try { AB.job = await call('GET', 'abinitio/job'); lost = 0; }
      catch (e) { if (e.kind === 'rejected' || ++lost > 20) throw e; }
    }
    const j = AB.job, open = $('abinitio').open;
    abShow();
    if (j.cancelled) say('Ab initio calculation cancelled.');
    else if (j.error) { abError(j.error.message, j.error.field); if (!open) notice(`The ab initio calculation stopped: ${j.error.message}`); }
    else if (j.result) {
      say(`Ab initio calculation finished in ${Math.round(j.seconds)} s.`);
      if (open) $('ab-result-title')?.focus();
    }
  } catch (e) { report(e); } finally { AB.following = false; }
}

async function abRun() {
  abError(null);
  try {
    AB.job = await call('POST', 'abinitio/run', { json: abInput() });
    abShow(); abFollow();
  } catch (e) { if (e.kind === 'rejected') abError(e.message, e.field); else report(e); }
}

const abUnit = () => UNIT[S.state.units];
const abInUnits = cm => cm * PER_WAVENUMBER[S.state.units];
/** Six significant digits. */
function sig6(v) {
  if (v === null || v === undefined || !Number.isFinite(v)) return '–';
  const a = Math.abs(v);
  if (!a) return '0';
  if (a < 1e-3 || a >= 1e7) return minus(v.toExponential(5));
  return fixed(v, Math.min(12, Math.max(0, 5 - Math.floor(Math.log10(a)))));
}
function abTable(caption, head, rows) {
  return el('div', {}, el('table', {},
    el('caption', {}, caption),
    el('thead', {}, el('tr', {}, ...head.map((h, i) => el('th', { scope: 'col', className: i ? 'num' : '' }, h)))),
    el('tbody', {}, ...rows.map(([name, ...cells]) => el('tr', {}, el('th', { scope: 'row' }, name), ...cells.map(c => el('td', {}, c)))))));
}

/** Which A, B, C to use: those of the minimum or, with anharmonic results, of a vibrational state. */
function abVibrations(r) {
  const x = r?.can_apply ? r.anharmonic : null, menu = $('ab-vibration');
  $('ab-vibration-label').hidden = !x?.B0;
  const key = x?.B0 ? JSON.stringify([x.B0, x.alpha?.B]) : '';
  if (menu.dataset.key === key) return;
  menu.dataset.key = key;
  menu.replaceChildren(el('option', { value: 'ground' }, 'ground state (B₀)'), el('option', { value: 'equilibrium' }, 'equilibrium (Bₑ)'),
    ...(x?.alpha?.B ?? []).map((_, i) => el('option', { value: String(i + 1) }, `state v${i + 1} = 1`)));
  menu.value = key ? 'ground' : 'equilibrium';
}

/** The anharmonic results: fundamentals, ground-state constants, x matrix, alphas, resonances. */
function abAnharmonic(x, be, canApply) {
  if (!x) return [];
  const u = abUnit(), num = (v, d = 1) => Number.isFinite(v) ? fixed(v, d) : '–', n = x.harmonic?.length ?? 0, out = [];
  const box = (...tables) => el('div', { className: 'ab-tables' }, ...tables), mode = i => `ν${i + 1}`;
  const first = [];
  if (n && x.fundamentals) {
    const shared = new Set((x.degenerate ?? []).flat());
    const setUp = i => {
      if (shared.has(i + 1)) return el('small', { title: 'Its band needs a model with Coriolis coupling, such as symmetric-top or spherical-top-f2' }, 'degenerate');
      const b = el('button', { className: 'link', title: 'Simulate this band in the current band: Te, the constants of both states and the transition dipole (one step, Undo reverts it)' }, 'Set up this band');
      b.setAttribute('aria-label', `Set up the band of ${mode(i)}`);
      b.onclick = () => abBand(i + 1);
      return b;
    };
    first.push(abTable(`Fundamentals${Number.isFinite(x.zpe) ? `, zero-point energy ${num(x.zpe)} cm⁻¹` : ''}`, ['Mode', 'harmonic, cm⁻¹', 'anharmonic, cm⁻¹', 'difference', ...(canApply ? [''] : [])],
      x.harmonic.map((w, i) => [mode(i), num(w), num(x.fundamentals[i]), num(x.fundamentals[i] - w), ...(canApply ? [setUp(i)] : [])])));
  }
  if (x.B0) {
    first.push(abTable(`Rotational constants, ${u}`, ['', 'equilibrium (Bₑ)', 'ground state (B₀)', 'B₀ in MHz'], ['A', 'B', 'C'].filter(k => Number.isFinite(x.B0[k]))
      .map(k => [k, Number.isFinite(be[k]) ? sig6(abInUnits(be[k])) : '–', sig6(abInUnits(x.B0[k])), sig6(x.B0[k] * PER_WAVENUMBER.MHz)])));
  }
  if (first.length) out.push(box(...first));
  const second = [];
  if (x.alpha) {
    const keys = ['A', 'B', 'C'].filter(k => x.alpha[k]?.some(Number.isFinite) && (!x.B0 || Number.isFinite(x.B0[k])));
    second.push(abTable(`Vibration–rotation constants α, ${u}`, ['Mode', ...keys.map(k => `α(${k})`)],
      x.alpha[keys[0]]?.map((_, i) => [mode(i), ...keys.map(k => sig6(abInUnits(x.alpha[k][i])))]) ?? []));
  }
  for (const [set, name] of [[x.sextic, 'A'], [canApply ? x.sextic_S : null, 'S']]) if (set && Object.keys(set).length) second.push(abTable(`Sextic distortion${canApply ? `, ${name} reduction` : ''}`, ['', u, 'Hz'], Object.entries(set).map(([k, v]) => [k, sig6(abInUnits(v)), sig6(v * PER_WAVENUMBER.MHz * 1e6)])));
  if (x.x?.length) {
    second.push(abTable('Anharmonic constants x, cm⁻¹', ['', ...x.x.map((_, i) => mode(i))], x.x.map((row, i) => [mode(i), ...row.slice(0, i + 1).map(v => num(v, 2)), ...row.slice(i + 1).map(() => '')])));
  }
  if (x.bands?.length) second.push(abTable('Band positions', ['Band', 'cm⁻¹'], x.bands.map(b => [b.label, num(b.position)])));
  if (second.length) out.push(box(...second));
  if (x.resonances?.length) out.push(el('div', {}, el('h4', {}, 'Resonances'), el('ul', {}, ...x.resonances.map(t => el('li', {}, String(t))))));
  for (const t of x.notes ?? []) out.push(el('p', { className: 'hint' }, String(t)));
  return [el('h3', {}, 'Anharmonic results (VPT2)'), ...out];
}

function abResult(r) {
  const u = abUnit(), MHZ = PER_WAVENUMBER.MHz;
  const facts = [
    ['Energy', `${fixed(r.energy, 8)} Eh` + (r.mp2_correlation !== null ? ` (SCF ${fixed(r.scf_energy, 8)}, MP2 correlation ${fixed(r.mp2_correlation, 8)})` : '')],
    ['Method', `${r.method}/${r.basis}`],
    ['Point group', r.point_group],
    ['Rotor', `${r.rotor}${Number.isFinite(r.kappa) ? `, κ = ${fixed(r.kappa, 4)}` : ''}`],
    ['Geometry', r.optimized ? `optimised in ${r.steps} steps` : 'as given (not optimised)'],
    ['Inertial defect', `${fixed(r.inertial_defect, 4)} u Å²`],
  ];
  if (r.isotopes) facts.push(['Isotopes', r.isotopes]);
  const rot = ['A', 'B', 'C'].map(k => [k, sig6(r['rotational_cm-1'][k] === null ? null : abInUnits(r['rotational_cm-1'][k])), sig6(r.rotational_MHz[k])]);
  const tables = [abTable('Rotational constants (equilibrium)', ['', u, 'MHz'], rot)];
  if (r.dipole) {
    tables.push(abTable('Dipole moment', ['', 'D'], [...['mu_a', 'mu_b', 'mu_c'].map(k => [`μ${k.slice(3)}`, fixed(r.dipole[k], 4)]), ['|μ|', fixed(r.dipole.total, 4)]]));
  }
  const dist = [];
  if (r.distortion) {
    for (const red of ['A', 'S']) {
      dist.push(abTable(`Quartic distortion, ${red} reduction (Iʳ)`, ['', u, 'kHz'],
        Object.entries(r.distortion[red]).map(([k, mhz]) => [k, sig6(abInUnits(mhz / MHZ)), sig6(mhz * 1e3)])));
    }
  }
  const geometry = abTable(`${r.optimized ? 'Optimised geometry' : 'Geometry'} (Å)`, ['Atom', 'x', 'y', 'z'],
    r.geometry.map((xyz, i) => [`${i + 1} ${r.symbols[i]}`, ...xyz.map(c => fixed(Math.abs(c) < 5e-9 ? 0 : c, 6))]));
  const freq = r.frequencies ? abTable(`Harmonic frequencies${r.zpe !== null ? `, zero-point energy ${fixed(r.zpe, 1)} cm⁻¹` : ''}`,
    ['Mode', 'cm⁻¹', 'IR, km/mol'],
    r.frequencies.map((f, i) => [String(i + 1), f['cm-1'] < 0 ? `${fixed(-f['cm-1'], 1)}i` : fixed(f['cm-1'], 1), f.ir === null ? '–' : fixed(f.ir, 2)])) : null;
  $('ab-result').replaceChildren(
    el('h3', { id: 'ab-result-title', tabIndex: -1 }, 'Results'),
    ...r.warnings.map(w => el('p', { className: 'warn' }, w)),
    el('dl', { className: 'facts' }, ...facts.flatMap(([k, v]) => [el('dt', {}, k), el('dd', {}, v)])),
    el('div', { className: 'ab-tables' }, ...tables),
    ...(dist.length ? [el('div', { className: 'ab-tables' }, ...dist)] : []),
    el('div', { className: 'ab-tables' }, geometry, ...(freq ? [freq] : [])),
    ...abAnharmonic(r.anharmonic, r['rotational_cm-1'], r.can_apply),
    el('p', { className: 'hint' }, r.anharmonic?.B0 ? 'Compare measured constants with the ground-state values (B₀). The rest of the difference is the error of the method.'
      : 'Equilibrium values from a harmonic force field. Measured ground-state constants differ by the vibration–rotation corrections and the error of the method.'));
}

async function abApply() {
  const r = AB.job?.result;
  if (!r) return;
  const state = $('ab-state').value;
  const hasABC = ['A', 'B', 'C'].every(k => S.model.constants.some(c => c.name === k));
  let switchModel = false;
  if (!hasABC) {
    const a = await ask('Switch to the asymmetric top?', [`The model ${S.model.title} has no A, B and C. Switch this band to the asymmetric top and put the constants there? The assignments of this band are removed; Undo brings everything back.`],
      [['Cancel', ''], ['Switch and use', 'yes', true]]);
    if (a !== 'yes') return;
    switchModel = true;
  }
  try {
    await settled();
    const which = $('ab-vibration').value || 'equilibrium', vibration = Number(which) || which;
    await change(() => call('POST', 'abinitio/apply', { json: { state, switch_model: switchModel, vibration } }));
    const band = S.bands.length > 1 ? ` of ${currentBand()?.title ?? 'the band'}` : '';
    const kind = { equilibrium: 'Equilibrium constants', ground: 'Ground-state constants (B₀)' }[which] ?? `Constants of the state v${which} = 1`;
    const text = `${kind} put into the ${state} state${band}. Undo (Ctrl+Z) reverts them.`;
    abError(null); $('ab-check').textContent = text; say(text);
  } catch (e) {
    if (e.kind === 'rejected' && e.field === 'switch_model') { await refresh(); return abApply(); }
    if (e.kind === 'rejected') abError(e.message, e.field); else report(e);
  }
}

/** Simulate the fundamental band of a mode: Te, both states and the transition dipole. */
async function abBand(mode, switchModel = false) {
  try {
    await settled();
    const doc = await change(() => call('POST', 'abinitio/band', { json: { mode, switch_model: switchModel } }));
    $('ab-check').textContent = '';
    abError(null); $('abinitio').close();
    if (doc.range?.[1] > doc.range?.[0]) plot.setRange(...doc.range);      // measured data can be far away
    say(`The band of ν${mode} is set up, from the ground state to v${mode} = 1. Undo (Ctrl+Z) reverts it.`);
  } catch (e) {
    if (e.kind === 'rejected' && e.field === 'switch_model' && !switchModel) {
      const a = await ask('Switch to the asymmetric top?', [`${e.message} The assignments of this band are removed; Undo brings everything back.`],
        [['Cancel', ''], ['Switch and set up', 'yes', true]]);
      if (a === 'yes') await abBand(mode, true);
    } else if (e.kind === 'rejected') abError(e.message, e.field); else report(e);
  }
}

$('abinitio-open').onclick = openAbinitio;
$('ab-close').onclick = () => $('abinitio').close();
$('ab-run').onclick = abRun;
$('ab-cancel').onclick = async () => {
  try { AB.job = await call('POST', 'abinitio/cancel', { json: {} }); abShow(); } catch (e) { report(e); }
};
$('ab-example').onclick = () => { $('ab-xyz').value = AB_WATER; $('ab-units').value = 'angstrom'; abCheckSoon(); $('ab-xyz').focus(); };
$('ab-load').onclick = () => $('ab-file').click();
$('ab-file').onchange = async e => {
  const f = e.target.files[0];
  e.target.value = '';
  if (!f) return;
  if (f.size > 100000) { abError('The file is too large for a geometry.', 'xyz'); return; }
  $('ab-xyz').value = await f.text();
  abCheckSoon();
};
$('ab-xyz').addEventListener('input', abCheckSoon);
for (const id of ['ab-units', 'ab-charge', 'ab-mult', 'ab-method', 'ab-basis', 'ab-optimize', 'ab-frequencies', 'ab-anharmonic']) $(id).addEventListener('change', abCheckSoon);
$('ab-anharmonic').addEventListener('change', abShowAnharmonic);
$('ab-isotopes').addEventListener('change', async () => {
  if (!AB.job?.result || AB.job.running) { abCheckSoon(); return; }
  try { AB.job = await call('POST', 'abinitio/isotopes', { json: { isotopes: $('ab-isotopes').value.trim() } }); abError(null); abShow(); }
  catch (e) { if (e.kind === 'rejected') abError(e.message, e.field); else report(e); }
});
$('ab-apply').onclick = abApply;
$('ab-copy').onclick = async () => {
  const text = AB.job?.result?.summary;
  if (!text) return;
  try { await navigator.clipboard.writeText(text); say('Summary copied.'); } catch { say('Could not copy the summary.'); }
};
$('ab-save').onclick = () => {
  const r = AB.job?.result;
  if (!r) return;
  const formula = r.symbols.join('').slice(0, 40), name = `${formula}-${r.method}-${r.basis}`.replace(/[^\w.+-]+/g, '_') + '.json';
  const a = el('a', { href: URL.createObjectURL(new Blob([JSON.stringify(r.data, null, 1)], { type: 'application/json' })), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  say(`Downloaded ${name}.`);
};

// ---- size of the panel with the tables ---------------------------------------------------

/** The border between the plot and the panel: to its left on a wide window, above it otherwise. */
const splitter = $('splitter'), mainBox = document.querySelector('main'), wide = matchMedia('(min-width: 1500px)');
const remember = (k, v) => { try { v === null ? localStorage.removeItem(k) : localStorage.setItem(k, v); } catch { /* not allowed here */ } };
const recall = k => { try { return Number(localStorage.getItem(k)) || null; } catch { return null; } };
function sizePanel(px) {
  const across = wide.matches, name = across ? '--side-width' : '--side-height', r = mainBox.getBoundingClientRect();
  const size = px && Math.round(across ? clamp(px, 320, Math.max(320, r.width - 322 - 420)) : clamp(px, 110, Math.max(110, r.height - 260)));
  if (size) mainBox.style.setProperty(name, `${size}px`); else mainBox.style.removeProperty(name);
  splitter.setAttribute('aria-orientation', across ? 'vertical' : 'horizontal');
  return size;
}
const sizeKey = () => `specnu-side-${wide.matches ? 'width' : 'height'}`;
const panelSize = () => { const r = $('side').getBoundingClientRect(); return wide.matches ? r.width : r.height; };
const keepPanel = px => remember(sizeKey(), sizePanel(px) || null);
splitter.onpointerdown = e => { if (e.button === 0) { splitter.setPointerCapture(e.pointerId); splitter.classList.add('on'); e.preventDefault(); splitter.focus(); } };
splitter.onpointermove = e => {
  if (!splitter.classList.contains('on')) return;
  const r = mainBox.getBoundingClientRect();
  keepPanel(wide.matches ? r.right - e.clientX : r.bottom - e.clientY);
};
splitter.onpointerup = splitter.onpointercancel = () => splitter.classList.remove('on');
splitter.ondblclick = () => keepPanel(null);
splitter.onkeydown = e => {
  const d = { ArrowLeft: 20, ArrowUp: 20, ArrowRight: -20, ArrowDown: -20 }[e.key];
  if (d) { e.preventDefault(); keepPanel(panelSize() + d); }
};
wide.addEventListener('change', () => sizePanel(recall(sizeKey())));
sizePanel(recall(sizeKey()));

// ---- export menu, help, global keys ---------------------------------------------------

/** Range and number of points for an exported spectrum: five points per half width, within reason. */
function exportRange(which) {
  const [lo, hi] = which === 'view' ? [plot.lo, plot.hi] : plot.full, w = S.stats.width;
  return { lo, hi, points: Math.min(1e6, Math.max(2000, Math.ceil((hi - lo) / w * 5) + 1)) };
}
function toggleMenu(open) {
  if (open) {
    const note = (k, n) => { $('export-menu').querySelector(`[data-export=${k}] small`).textContent = n.toLocaleString('en'); };
    for (const k of ['view', 'full']) note(k, exportRange(k).points);
    note('lines', S.stats.n_lines); note('assignments', S.bands.reduce((n, b) => n + b.assigned, 0));
  }
  $('export-menu').hidden = !open;
  $('export').setAttribute('aria-expanded', open);
}
$('export').onclick = () => {
  if (!S) return;
  toggleMenu($('export-menu').hidden);
  if (!$('export-menu').hidden) $('export-menu').querySelector('button').focus();
};
for (const b of $('export-menu').querySelectorAll('button')) b.onclick = async () => {
  const k = b.dataset.export;
  toggleMenu(false); $('export').focus();
  await settled();
  if (k === 'view' || k === 'full') download('spectrum', exportRange(k)); else download(k);
};

$('cache').onclick = async () => {
  try {
    const c = await call('GET', 'cache');
    const body = !c.enabled ? ['Saving is turned off.'] : [
      'specnu keeps slow calculations on this computer, so the same spectrum appears at once the next time. Deleting them is safe: they are calculated again when needed.',
      `${c.entries ?? 0} saved, ${(c.file_bytes / 1e6).toFixed(1)} MB of at most ${Math.round(c.limit / 1e6)} MB.`,
      c.path, ...(c.problem ? [el('p', { className: 'warn' }, c.problem)] : [])];
    const a = await ask('Saved calculations', body, c.entries ? [['Delete all', 'clear'], ['Close', '', true]] : [['Close', '', true]]);
    if (a === 'clear') { await call('POST', 'cache/clear', { json: {} }); say('Saved calculations deleted.'); }
  } catch (e) { report(e); }
};

$('help').onclick = () => {
  const items = [
    ['Wheel', 'Zoom at the cursor. Over the left axis: vertical scale'], ['Drag', 'Move along the spectrum'],
    ['Shift + drag', 'Zoom to the box'], ['Alt + drag', 'Move Te'], ['Double-click', 'Full range'],
    ['Click a line', 'List the lines there. Choose one, then click its measured peak'], ['Esc', 'Cancel'],
    ['← →', 'Move (Shift: further)'], ['+ −', 'Zoom'], ['Home', 'Full range'], ['[ ]', 'Previous and next view'],
    ['↑ ↓', 'Go to the next line. When assigning: move the cursor by a pixel (Shift: 10)'], ['Enter', 'Same as a click at the cursor'],
    ['Right-click, Shift+F10', 'Menu: assign, zoom, move Te, copy, export, hide the simulation'],
    ['Energy levels', 'Wheel zooms, drag moves, a click shows the transitions of a level'],
    ['Fortrat', 'As in the spectrum; a click on a point opens a menu'],
    ['Loomis–Wood', 'Click a peak to assign it. ↑ ↓ row, ← → cursor, Enter assign, Delete remove, + − width of the rows'],
    ['Tabs above the plot', 'Choose the data set. Double-click or F2: rename. Delete: remove'],
    ['↑ ↓ in a value', 'Change it by the chosen step'], ['Ctrl+Z, Ctrl+Y', 'Undo, redo'], ['Ctrl+S', 'Save the project'],
  ];
  ask('Mouse and keyboard', [el('dl', {}, ...items.flatMap(([k, t]) => [el('dt', {}, k), el('dd', {}, t)]))], [['Close', '', true]]);
};

addEventListener('pointerdown', e => {
  if (!$('near').contains(e.target)) hideNear();
  if (!$('menu').contains(e.target)) closeMenu(false);
  if (!e.target.closest('.menu')) toggleMenu(false);
}, true);
addEventListener('keydown', e => {
  if ($('dialog').open || $('abinitio').open) return;
  if (e.key === 'Escape') {
    if (plot.cancelDrag()) return;
    if (!$('menu').hidden) { closeMenu(); return; }
    if (!$('near').hidden) hideNear();
    else if (!$('export-menu').hidden) { toggleMenu(false); $('export').focus(); }
    else if (assigning) stopAssign();
    return;
  }
  if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === 's') { e.preventDefault(); if (S) save(); return; }
  // While text is being typed, undo belongs to the text.
  if ([...fields].some(f => f.dirty && f.input === document.activeElement)) return;
  if (k === 'z' || k === 'y') { e.preventDefault(); undoRedo(k === 'y' || e.shiftKey ? 'redo' : 'undo'); }
});

// Python code may share the session, so look for changes when the page comes back to the front.
addEventListener('focus', () => { if (S && !running && !broken) refresh(); });
addEventListener('hashchange', () => { if (readToken()) { connection(null); reconnect(); } });

setView(sessionStorage.getItem('specnu-view'));
readToken();
if (token) reconnect(); else connection('auth');
