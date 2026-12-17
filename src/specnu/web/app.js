// specnu web page: talks to /api, keeps the form, tables and plot in step with the session.
// Text from the server or from files only ever reaches the page through textContent.
import { Plot, freqDecimals } from './plot.js';

const $ = id => document.getElementById(id);
const UNIT = { 'cm-1': 'cm⁻¹', MHz: 'MHz', GHz: 'GHz' };
const PER_WAVENUMBER = { 'cm-1': 1, MHz: 29979.2458, GHz: 29.9792458 };
const OVERSCAN = 0.25;                    // fraction of the view fetched beyond each edge
const NEAR_PX = 5, SNAP_PX = 6;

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
  }
  const other = !!old && old.state.band.id !== s.band.id;       // another band is selected
  if (other) { for (const f of [...built, ...bandFields]) f.revert(); plot.highlight = null; }
  if (old && (old.state.mode !== s.mode || !other && old.state.model !== s.model)) { epoch++; showAll = true; bounds.clear(); plot.highlight = null; }
  if (old && old.state.model !== s.model) { table.filter = { ground: '', excited: '', lines: '' }; table.sort = {}; filterField.revert(); }
  const ids = new Set(doc.datasets.map(d => d.id));
  seriesSlot = new Map([...seriesSlot].filter(([id]) => ids.has(id)));
  for (const d of doc.datasets) {
    if (seriesSlot.has(d.id)) continue;
    const used = new Set(seriesSlot.values());
    seriesSlot.set(d.id, [1, 2, 3, 4, 5].find(k => !used.has(k)) ?? 'other');
    if (old && (d.x_max < plot.lo || d.x_min > plot.hi)) showAll = true;
  }
  plot.units = UNIT[s.units];
  plot.hasData = doc.datasets.length > 0;
  plot.assignments = doc.assignments;
  plot.linkShift = 0;
  if (plot.view) plot.view.data = plot.view.data.filter(d => ids.has(d.id));
  if (!doc.assignments.some(a => a.id === plot.selected)) plot.selected = null;

  for (const f of fields) f.sync();
  for (const c of document.querySelectorAll('[data-vary]')) if (!c.pending) c.checked = isVaried(c);
  document.body.classList.toggle('rotational', s.mode === 'rotational');
  $('units').value = s.units; $('mode').value = s.mode; $('model').value = s.model;
  for (const u of document.querySelectorAll('[data-unit]')) u.textContent = UNIT[s.units];
  $('undo').disabled = !doc.can_undo; $('redo').disabled = !doc.can_redo;
  $('snap').disabled = $('overlay').disabled = !plot.hasData;
  if (assigning) setSnap();
  document.title = s.title ? `${s.title} – specnu` : 'specnu';
  $('line-count').textContent = doc.stats.n_lines.toLocaleString('en');
  $('rms').textContent = doc.stats.rms === null ? '–' : `${sig(doc.stats.rms)} ${UNIT[s.units]}`;
  showUnsaved(); showWarnings(); showBands(); showData(); showAssignments(); showFit(); showTable();
  if (showAll) resetView();
  showView();
  plot.draw();
  loadView();
}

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
  const rows = [];
  const add = (label, help, cells) => {
    const errors = el('td', { colSpan: 3 }), tr = el('tr', {}, el('th', { scope: 'row', title: help }, label));
    for (const c of cells) {
      const input = textInput(c.label);
      tr.append(el('td', { className: c.state === 'excited' ? 'excited' : '', colSpan: c.span ?? 1 },
        el('div', { className: 'fitfield' }, c.kind && c.kind !== 'energy' ? '' : fitTick(c.state, c.name, c.label), input)));
      built.push(new Field(input, { get: c.get, send: c.send, errors, steps: c.kind === 'count' ? (v, d) => Math.round(v) + d : stepValue }));
    }
    rows.push(tr, el('tr', {}, errors));
    return tr;
  };
  add('Te', 'Origin of the excited state', [{
    state: 'te', name: 'te', label: 'Te', span: 2, get: () => S.state.te, send: (te, key) => post('update', { te, ...merged(key) }, key),
  }]).classList.add('excited');
  for (const k of S.model.constants) add(k.name, k.help, ['ground', 'excited'].map(st => ({
    state: st, name: k.name, kind: k.kind, label: `${k.name}, ${st} state`, get: () => S.state.constants[st][k.name],
    send: (v, key) => post('update', { constants: { [st]: { [k.name]: v } }, ...merged(key) }, key),
  })));
  $('constants').tBodies[0].replaceChildren(...rows);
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
  $('model').replaceChildren(...S.models.map(m => el('option', { value: m.name }, m.title || m.name)));
  $('model-label').hidden = S.models.length < 2;
}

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
  try { await post('update', { [k]: value }); }
  catch (err) { if (S) e.target.value = S.state[k]; report(err); }
};

const undoRedo = kind => { if (S?.[`can_${kind}`]) post(kind).catch(report); };
$('undo').onclick = () => undoRedo('undo');
$('redo').onclick = () => undoRedo('redo');

// ---- plot -----------------------------------------------------------------------------

const canvas = document.querySelector('#plot canvas');
const plot = new Plot(canvas, {
  range: () => { if (S) { hideNear(); showView(); loadView(); } },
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
});
plot.seriesColor = id => plot.colors[`data-${seriesSlot.get(id) ?? 'other'}`];

function theme() {
  const c = getComputedStyle(document.documentElement), names = ['ink', 'muted', 'grid', 'axis', 'surface', 'sim',
    'data-1', 'data-2', 'data-3', 'data-4', 'data-5', 'data-other'];
  plot.colors = Object.fromEntries(names.map(n => [n, c.getPropertyValue(`--${n}`).trim()]));
  plot.colors.accent = plot.colors.ink;
  plot.font = `12px ${c.fontFamily}`;
  plot.draw();
}
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', theme);
theme();

// One view request at a time. If the range or revision has moved on when it returns, the
// newest is requested; anything in between is never sent.
let loading = false, lastLoaded = '', loadedRevision = -1;
function wantedView() {
  const span = plot.hi - plot.lo;
  const query = { lo: plot.lo - span * OVERSCAN, hi: plot.hi + span * OVERSCAN,
                  bins: Math.min(4000, Math.round(plot.width * (1 + 2 * OVERSCAN) * Math.min(plot.dpr, 2))) };
  return { query, key: JSON.stringify([S.revision, epoch, query]) };
}
async function loadView() {
  if (loading || !S || !plot.w) return;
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
      v.data = v.data.filter(d => seriesSlot.has(d.id));
      plot.setView(v);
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
  const l = plot.view?.lines, more = l && l.total > l.freq.length;
  const legend = [['sim', 'Simulated'], ...S.datasets.map(d => [`data-${seriesSlot.get(d.id)}`, d.name])];
  const key = JSON.stringify([legend, more && l.total]);
  if ($('legend').dataset.key !== key) {
    $('legend').dataset.key = key;
    $('legend').replaceChildren(...legend.map(([c, name]) => {
      const swatch = el('i', { className: 'swatch' });
      swatch.style.background = `var(--${c})`;
      return el('span', { title: name }, swatch, el('b', {}, name));
    }), ...(more ? [el('span', {}, `strongest ${l.freq.length} of ${l.total.toLocaleString('en')} lines drawn`)] : []));
  }
  const inView = (a, b) => b >= plot.lo && a <= plot.hi, st = S.stats;
  const any = (st.n_lines && inView(st.freq_min, st.freq_max)) || S.datasets.some(d => inView(d.x_min, d.x_max));
  $('empty').hidden = !!any;
  $('empty').textContent = st.n_lines || S.datasets.length ? 'Nothing in this range. Full range shows everything.'
    : 'No lines to show. Import data, or change the constants and parameters.';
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
$('zoom-in').onclick = () => plot.zoom(0.5);
$('zoom-out').onclick = () => plot.zoom(2);
$('full').onclick = () => plot.showFull();
$('sticks').onchange = e => { plot.sticks = e.target.checked; plot.draw(); };
$('overlay').onchange = e => { plot.overlay = e.target.checked; plot.draw(); };
$('lock').onchange = e => { plot.locked = e.target.checked; plot.draw(); };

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
  if (a && centre) plot.centre(a.observed, a.residual ?? 0);
  showAssignments();
  if (!centre) rows.get(id)?.tr.scrollIntoView({ block: 'nearest' });
  plot.draw();
}

function makeRow(id) {
  const now = () => S.assignments.find(a => a.id === id), path = `assignment/${encodeURIComponent(id)}`;
  const use = el('input', { type: 'checkbox' }), label = el('button', { className: 'plain', title: 'Centre the plot on this line' });
  const input = textInput('Observed'), calc = el('td', { className: 'num' }), residual = el('td', { className: 'num' });
  const drop = el('button', { className: 'plain', title: 'Remove' }, '×');
  const tr = el('tr', {}, el('td', {}, use), el('td', {}, label), el('td', { className: 'num' }, input), calc, residual, el('td', {}, drop));
  use.onchange = () => post(path, { active: use.checked }).catch(e => { use.checked = !!now()?.active; report(e); });
  drop.onclick = () => post('assignments/remove', { ids: [id] }).catch(report);
  tr.onclick = e => { if (e.target === label || !e.target.closest('input, button')) select(id); };
  const field = new Field(input, { get: () => now()?.observed, send: v => post(path, { observed: v }) });
  return { tr, use, label, input, calc, residual, drop, field };
}

function showAssignments() {
  const list = [...S.assignments], size = a => a.residual === null ? -1 : Math.abs(a.residual);
  if (sort === 1) list.sort((a, b) => size(b) - size(a));
  if (sort === 2) list.sort((a, b) => (a.residual === null) - (b.residual === null) || size(a) - size(b));
  const ids = new Set(list.map(a => a.id));
  for (const [id, r] of rows) if (!ids.has(id)) { r.field.remove(); r.tr.remove(); rows.delete(id); }
  // Enough decimals for three digits of a typical residual.
  const sizes = list.map(size).filter(v => v > 0).sort((a, b) => a - b), mid = sizes[sizes.length >> 1] ?? 1e-4;
  const dec = Math.min(10, Math.max(2, 2 - Math.floor(Math.log10(mid))));
  const body = $('assignments').tBodies[0], set = (node, text) => { if (node.textContent !== text) node.textContent = text; };
  list.forEach((a, i) => {
    let r = rows.get(a.id);
    if (!r) rows.set(a.id, r = makeRow(a.id));
    r.use.checked = a.active;
    r.use.setAttribute('aria-label', `Use ${a.label} in the fit`);
    r.input.setAttribute('aria-label', `Observed frequency of ${a.label}`);
    r.drop.setAttribute('aria-label', `Remove ${a.label}`);
    set(r.label, a.label);
    set(r.calc, a.calc === null ? 'above J max' : fixed(a.calc, dec));
    set(r.residual, a.residual === null ? '–' : signed(a.residual, dec));
    r.tr.className = `${a.active ? '' : 'off'} ${a.id === plot.selected ? 'sel' : ''}`;
    r.label.setAttribute('aria-pressed', a.id === plot.selected);
    if (body.children[i] !== r.tr) body.insertBefore(r.tr, body.children[i] ?? null);
    r.field.sync();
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
  if (box.shown?.[0] === fit && box.shown[1] === stale && box.shown[2] === fit?.accepted) return;
  box.shown = [fit, stale, fit?.accepted];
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
    discard.onclick = () => { fit = null; showFit(); $('fit').focus(); };
    buttons.append(accept, discard, ...(stale ? [el('span', {}, 'The inputs changed after this fit. Run it again.')] : []));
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
  $('assign-options').hidden = m !== 'assign';
  $('data-options').hidden = m === 'lines' || !S.datasets.length;
  const data = $('fit-data'), key = JSON.stringify(S.datasets.map(d => [d.id, d.name]));
  if (data.dataset.key !== key) {
    const old = data.value;
    data.dataset.key = key;
    data.replaceChildren(...S.datasets.map(d => el('option', { value: d.id }, d.name)));
    if (S.datasets.some(d => d.id === old)) data.value = old;
  }
  if (m === 'lines') return [f.ready, f.ready ? `${f.n_active} lines, ${f.n_vary} constant${f.n_vary === 1 ? '' : 's'}` : f.reason];
  if (!S.datasets.length) return [false, 'Import a measured spectrum first.'];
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
  fitting = true; notice(null); showFit(); busy(1);
  try {
    await settled();
    if (method !== 'lines') { const before = S; await follow(await startJob(method), before); return; }
    const before = S, r = await call('POST', 'fit', { json: {} });
    fit = { ...r, kind: 'lines', inputs: fitInputs(before, 'lines'), units: before.state.units, accepted: false };
    say(r.fit.converged ? 'Fit finished. Accept or discard the result.' : 'The fit did not converge.');
  } catch (e) { report(e); } finally { fitting = false; busy(-1); showJob(null); showFit(); }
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
        plot.highlight = r.freq; plot.centre(r.freq); plot.draw();
        return;
      }
      const mark = kind === 'ground' ? "''" : "'";
      table.filter.lines = S.model.qn_names.map((n, i) => `${n}${mark}=${r.qn[i]}`).join(' ');
      $('table-kind').value = 'lines'; filterField.revert(); showTable();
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

// ---- data sets and files --------------------------------------------------------------

function showData() {
  const list = $('datasets'), key = JSON.stringify([S.datasets, S.state.units]);
  if (list.dataset.key === key) return;
  list.dataset.key = key;
  $('no-data').hidden = !!S.datasets.length;
  list.replaceChildren(...S.datasets.map(d => {
    const drop = el('button', { className: 'plain', title: 'Remove' }, '×'), swatch = el('i', { className: 'swatch' });
    drop.setAttribute('aria-label', `Remove ${d.name}`);
    drop.onclick = () => change(() => call('DELETE', `data/${encodeURIComponent(d.id)}`)).catch(report);
    swatch.style.background = `var(--data-${seriesSlot.get(d.id)})`;
    const span = d.x_max - d.x_min, dec = span > 0 ? Math.min(6, Math.max(0, 3 - Math.floor(Math.log10(span)))) : 3;
    const skipped = d.skipped ? `, ${d.skipped} line${d.skipped === 1 ? '' : 's'} skipped` : '';
    return el('li', {}, swatch, el('span', { className: 'name', title: d.name }, d.name), drop,
      el('small', {}, `${d.n.toLocaleString('en')} points, ${fixed(d.x_min, dec)} to ${fixed(d.x_max, dec)}${skipped}`));
  }));
}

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

async function importData(files) {
  if (!S) return;
  const radio = (value, label, checked) =>
    el('label', {}, el('input', { type: 'radio', name: 'x-unit', value, checked }), label);
  const choice = el('fieldset', {}, el('legend', {}, 'Unit of the first column'),
    radio('native', `${UNIT[S.state.units]} (session unit)`, true), radio('nm', 'nm (vacuum wavelength)', false));
  const answer = await ask(files.length === 1 ? 'Import data' : `Import ${files.length} files`,
    [el('ul', {}, ...files.map(f => el('li', {}, f.name))), choice], [['Cancel', ''], ['Import', 'ok', true]]);
  if (answer !== 'ok') return;
  const x_unit = choice.querySelector(':checked').value, failed = [];
  let n = 0;
  for (const f of files) {
    try { await change(() => call('POST', 'data', { body: f, query: { name: f.name, x_unit } })); n++; }
    catch (e) { failed.push(`${f.name}: ${e.message}`); if (e.kind !== 'rejected') break; }
  }
  notice(failed.length ? `Not imported. ${failed.join(' ')}` : null);
  if (n) say(`Imported ${n} file${n === 1 ? '' : 's'}.`);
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
    ['↑ ↓ in a value', 'Change it by the chosen step'], ['Ctrl+Z, Ctrl+Y', 'Undo, redo'], ['Ctrl+S', 'Save the project'],
  ];
  ask('Mouse and keyboard', [el('dl', {}, ...items.flatMap(([k, t]) => [el('dt', {}, k), el('dd', {}, t)]))], [['Close', '', true]]);
};

addEventListener('pointerdown', e => {
  if (!$('near').contains(e.target)) hideNear();
  if (!e.target.closest('.menu')) toggleMenu(false);
}, true);
addEventListener('keydown', e => {
  if ($('dialog').open) return;
  if (e.key === 'Escape') {
    if (plot.cancelDrag()) return;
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

readToken();
if (token) reconnect(); else connection('auth');
