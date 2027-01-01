// The diagrams that can take the place of the spectrum: energy levels, a Fortrat diagram and a
// Loomis-Wood plot. Like plot.js, this module knows nothing about the server: it draws the
// documents it is given and reports what the user does with them.
import { clamp, freqDecimals, lowerBound, scale, ticks, trace } from './plot.js';

const GUTTER = 58, RIGHT = 12, TOP = 12, BOTTOM = 40, CLICK_PX = 4;
const PALETTE = ['sim', 'data-1', 'data-2', 'data-4', 'data-3', 'data-5'];
const BRANCH = { '-2': 'data-4', '-1': 'data-1', 0: 'data-2', 1: 'sim', 2: 'data-3' };
/** Name in the theme of the colour of a branch, by its change of J. */
export const branchColor = dJ => BRANCH[dJ] ?? 'data-5';

/** One canvas, shared by the three diagrams: size, gestures and the parts of the axes. */
export class Chart {
  /**
   * @param canvas the canvas element; its parent decides the size
   * @param on callbacks: hover(text lines or null, x, y), dragstart()
   */
  constructor(canvas, on) {
    this.canvas = canvas; this.g = canvas.getContext('2d'); this.on = on;
    this.colors = {}; this.font = '12px sans-serif'; this.view = null;
    this.w = this.h = 0; this.pointer = null;
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    addEventListener('resize', () => { if (devicePixelRatio !== this.dpr) this.resize(); });
    this.bind();
  }

  show(view) {
    this.view = view; this.pointer = null;
    this.canvas.style.touchAction = view?.scrolls ? 'none' : '';
    this.draw();
  }

  get left() { return GUTTER; }
  get right() { return Math.max(GUTTER + 1, this.w - RIGHT); }
  get top() { return TOP; }
  get bottom() { return Math.max(TOP + 1, this.h - BOTTOM); }

  resize() {
    const r = this.canvas.parentElement.getBoundingClientRect(), d = devicePixelRatio || 1;
    if (!r.width || !r.height) return;
    this.w = r.width; this.h = r.height; this.dpr = d;
    this.canvas.width = Math.round(r.width * d); this.canvas.height = Math.round(r.height * d);
    this.view?.resized?.();
    this.paint();
  }

  draw() {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => { this.frame = 0; this.paint(); });
  }

  paint() {
    const g = this.g;
    if (!this.w || !this.view) return;
    g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    g.clearRect(0, 0, this.w, this.h);
    g.font = this.font;
    this.view.paint(g, this.colors);
  }

  clip(a, b, f) {
    const g = this.g;
    g.save(); g.beginPath(); g.rect(GUTTER, a, this.right - GUTTER, b - a); g.clip(); f(); g.restore();
  }

  line(x0, y0, x1, y1, color, width = 1) {
    const g = this.g;
    g.strokeStyle = color; g.lineWidth = width; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
  }

  text(s, x, y, color, align = 'left', baseline = 'middle') {
    const g = this.g;
    g.fillStyle = color; g.textAlign = align; g.textBaseline = baseline; g.fillText(s, x, y);
  }

  rotated(s, a, b) {
    const g = this.g;
    if (g.measureText(s).width > b - a + 10) return;
    g.save(); g.translate(11, (a + b) / 2); g.rotate(-Math.PI / 2);
    this.text(s, 0, 0, this.colors.ink, 'center'); g.restore();
  }

  /** Axis at the bottom with a title. `grid` [a, b] draws lines between these heights. */
  axisX(lo, hi, title, y, grid, whole = false) {
    const c = this.colors, X = v => GUTTER + (v - lo) / (hi - lo) * (this.right - GUTTER);
    const t = ticks(lo, hi, clamp(Math.floor((this.right - GUTTER) / 75), 2, 12));
    for (const k of t.list) {
      if (whole && !Number.isInteger(k.value)) continue;
      const x = Math.round(X(k.value)) + 0.5;
      if (grid) this.line(x, grid[0], x, grid[1], c.grid);
      this.line(x, y, x, y + 4, c.axis);
      this.text(whole ? String(k.value) : k.label, x, y + 7, c.muted, 'center', 'top');
    }
    this.line(GUTTER, Math.round(y) + 0.5, this.right, Math.round(y) + 0.5, c.axis);
    this.text(t.offset && !whole ? title.replace(' (', ` − ${t.offset} (`) : title, (GUTTER + this.right) / 2, y + 23, c.ink, 'center', 'top');
  }

  /** Values on the left between the heights a and b. */
  axisY(lo, hi, [a, b], title, whole = false) {
    const c = this.colors, y = scale([a, b], [lo, hi]);
    const t = ticks(lo, hi, clamp(Math.floor((b - a) / 42), 1, 10));
    for (const k of t.list) {
      if (whole && !Number.isInteger(k.value)) continue;
      const py = Math.round(y(k.value)) + 0.5;
      this.line(GUTTER, py, this.right, py, c.grid);
      this.text(whole ? String(k.value) : k.label, GUTTER - 6, clamp(py, a + 5, b - 3), c.muted, 'right');
    }
    this.rotated(t.offset && !whole ? `${title} − ${t.offset}` : title, a, b);
  }

  bind() {
    const el = this.canvas, at = e => { const r = el.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    let drag = null;
    el.addEventListener('wheel', e => {
      if (!this.view) return;
      e.preventDefault();
      const [x, y] = at(e), unit = e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1;
      this.on.dragstart?.();
      this.view.wheel(e.deltaX * unit, e.deltaY * unit, x, y, e.ctrlKey);
      this.draw();
    }, { passive: false });
    el.addEventListener('pointerdown', e => {
      if (e.button !== 0 || drag || !this.view) return;
      const [x, y] = at(e);
      el.setPointerCapture(e.pointerId);
      drag = { x, y, moved: false };
    });
    el.addEventListener('pointermove', e => {
      if (!this.view) return;
      const [x, y] = at(e);
      if (drag && !drag.moved && Math.hypot(x - drag.x, y - drag.y) >= CLICK_PX) {
        drag.moved = true; el.classList.add('panning'); this.on.dragstart?.(); this.on.hover(null);
      }
      this.pointer = [x, y];
      if (drag?.moved) { this.view.drag(x - drag.x, y - drag.y); drag.x = x; drag.y = y; }
      else this.on.hover(this.view.hover(x, y), x, y);
      this.draw();
    });
    const finish = (e, click) => {
      if (!drag) return;
      const d = drag;
      drag = null; el.classList.remove('panning');
      if (d.moved) this.view?.settled?.(); else if (click) this.view?.click(d.x, d.y, e.clientX, e.clientY);
      this.draw();
    };
    el.addEventListener('pointerup', e => finish(e, true));
    el.addEventListener('pointercancel', e => finish(e, false));
    el.addEventListener('pointerleave', () => { if (!drag) { this.pointer = null; this.on.hover(null); this.view?.leave?.(); this.draw(); } });
    el.addEventListener('dblclick', e => { this.view?.double?.(...at(e)); this.draw(); });
    el.addEventListener('contextmenu', e => {
      e.preventDefault();
      if (!drag) this.view?.menu?.(...at(e), e.clientX, e.clientY);
    });
    el.addEventListener('keydown', e => {
      if (e.ctrlKey || e.metaKey || e.altKey || !this.view) return;
      if (this.view.key(e.key, e.shiftKey)) { e.preventDefault(); this.draw(); }
    });
  }
}

const range = (values, pad = 0.04) => {
  let lo = Infinity, hi = -Infinity;
  for (const v of values) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (!(hi >= lo)) return [0, 1];
  const p = (hi - lo) * pad || Math.abs(hi) * pad || 1;
  return [lo - p, hi + p];
};

// ---- energy levels ---------------------------------------------------------------------------

/** Energy against J, one panel per state, with the transitions of the level last clicked. */
export class LevelDiagram {
  /** @param on select(state, index of the level): the caller then sets `links` */
  constructor(chart, on) {
    this.chart = chart; this.on = on;
    this.doc = null; this.units = ''; this.axis = ''; this.group = ''; this.reduced = true; this.B = null;
    this.selected = null;                 // [state, label of the level]
    this.links = [];                      // [{state, label, intensity}]: levels joined to it
    this.x = [0, 1]; this.ranges = {};
  }

  set(doc, units) {
    const old = this.doc, same = old && JSON.stringify(old.names) === JSON.stringify(doc.names) && this.units === units
      && old.states.length === doc.states.length;
    this.doc = doc; this.units = units;
    const axes = Object.keys(doc.states[0].axes);
    if (!axes.includes(this.axis)) this.axis = axes[0];
    if (!same || !doc.groups.includes(this.group)) this.group = doc.group;
    if (!same) { this.selected = null; this.links = []; }
    this.measure();
    if (!same || this.fitted) this.reset(); else this.chart.draw();
  }

  /** Energies as drawn, the colour of each level, and where each group is labelled. */
  measure() {
    const d = this.doc, k = d.names.indexOf(this.group);
    this.panels = [...d.states].reverse().map(s => {
      const xs = s.axes[this.axis], B = this.B ?? s.B[this.axis];
      const y = this.reduced ? s.E.map((e, i) => e - B * xs[i] * (xs[i] + 1)) : s.E;
      const value = s.qn.map(q => k < 0 ? 0 : this.group === 'k' ? Math.abs(q[k]) : q[k]);
      const at = new Map();
      s.label.forEach((l, i) => at.set(l, i));
      return { ...s, xs, y, B, value, at };
    });
    this.values = [...new Set(this.panels.flatMap(p => p.value))].sort((a, b) => a - b);
    this.rank = new Map(this.values.map((v, i) => [v, i]));
  }

  color(value) { return this.chart.colors[PALETTE[this.rank.get(value) % PALETTE.length]]; }

  option(k, v) {
    this[k] = v;
    if (this.doc) { this.measure(); this.reset(); }
  }

  reset() {
    this.fitted = true;
    if (!this.doc) return;
    const all = this.panels.flatMap(p => p.xs);
    const lo = Math.min(...all, 0) - 0.6, hi = Math.max(...all, 1) + 0.6, room = 26 / Math.max(200, this.chart.right - this.chart.left);
    this.x = [lo, lo + (hi - lo) / (1 - room)];        // room for the labels of the ladders
    for (const p of this.panels) this.ranges[p.state] = range(p.y, 0.09);
    this.chart.draw();
  }

  /** Height range of panel i on the canvas. */
  box(i) {
    const c = this.chart, n = this.panels.length, gap = 26, h = (c.bottom - c.top - gap * (n - 1)) / n;
    return [c.top + i * (h + gap), c.top + i * (h + gap) + h];
  }
  X(v) { const c = this.chart; return c.left + (v - this.x[0]) / (this.x[1] - this.x[0]) * (c.right - c.left); }

  place(p, i, k) { return [this.X(p.xs[k]), scale(this.box(i), this.ranges[p.state])(p.y[k])]; }

  paint(g, c) {
    const ch = this.chart;
    if (!this.doc) return;
    const half = clamp((this.X(1) - this.X(0)) * 0.36, 2, 26);
    ch.axisX(this.x[0], this.x[1], this.axis, ch.bottom, [ch.top, ch.bottom], true);
    this.panels.forEach((p, i) => {
      const b = this.box(i), y = scale(b, this.ranges[p.state]);
      const name = this.panels.length > 1 ? (p.state === 'excited' ? 'Upper E' : 'Lower E') : 'Energy';
      g.clearRect(0, b[1] + 1, ch.w, i < this.panels.length - 1 ? 24 : 0);
      const term = this.reduced && p.B ? `E ${p.B < 0 ? '+' : '−'} ${Number(Math.abs(p.B).toPrecision(5))}·${this.axis}(${this.axis}+1)` : 'E';
      ch.axisY(...this.ranges[p.state], b, `${name} (${this.units})`);
      ch.line(ch.left, Math.round(b[1]) + 0.5, ch.right, Math.round(b[1]) + 0.5, c.axis);
      ch.clip(...b, () => {
        const batches = new Map();
        for (let k = 0; k < p.xs.length; k++) {
          const x = this.X(p.xs[k]), py = y(p.y[k]);
          if (x < ch.left - half || x > ch.right + half || py < b[0] - 2 || py > b[1] + 2) continue;
          if (!batches.has(p.value[k])) batches.set(p.value[k], []);
          batches.get(p.value[k]).push(x, py);
        }
        for (const [v, xy] of batches) {
          g.strokeStyle = this.color(v); g.lineWidth = 1.6; g.beginPath();
          for (let k = 0; k < xy.length; k += 2) { g.moveTo(xy[k] - half, xy[k + 1]); g.lineTo(xy[k] + half, xy[k + 1]); }
          g.stroke();
        }
        this.labels(p, y, half);
        g.fillStyle = c.surface; g.globalAlpha = 0.85;
        g.fillRect(ch.left + 5, b[0] + 2, g.measureText(term).width + 6, 17); g.globalAlpha = 1;
        ch.text(term, ch.left + 8, b[0] + 11, c.muted);
      });
    });
    this.paintLinks(g, c, half);
    const near = this.near;
    if (near) {
      const [x, y] = this.place(this.panels[near[0]], ...near);
      g.strokeStyle = c.ink; g.lineWidth = 1; g.strokeRect(x - half - 3, y - 4.5, 2 * half + 6, 9);
    }
  }

  /** The value of the group beside its last level on screen, where there is room. */
  labels(p, y, half) {
    const last = new Map(), c = this.chart, used = [];
    for (let k = 0; k < p.xs.length; k++) {
      const v = p.value[k], x = this.X(p.xs[k]), py = y(p.y[k]), old = last.get(v);
      const [a, b] = [y(this.ranges[p.state][1]), y(this.ranges[p.state][0])];
      if (x + half + 4 < c.right && x > c.left && py > a && py < b && (!old || x > old[0])) last.set(v, [x, py]);
    }
    for (const [v, [x, py]] of [...last].sort((a, b) => a[0] - b[0])) {
      const text = this.group === 'e/f' ? (v > 0 ? 'e' : 'f') : String(v);
      if (x + half + 4 + c.g.measureText(text).width > c.right) continue;
      if (used.some(([a, b]) => Math.abs(a - x) < 26 && Math.abs(b - py) < 12)) continue;
      used.push([x, py]);
      c.text(text, x + half + 4, py, this.color(v));
    }
  }

  paintLinks(g, c, half) {
    if (!this.selected) return;
    const find = ([state, label]) => {
      const i = this.panels.findIndex(p => p.state === state), k = this.panels[i]?.at.get(label);
      return k === undefined ? null : this.place(this.panels[i], i, k);
    };
    const from = find(this.selected), ch = this.chart;
    if (!from) return;
    ch.clip(ch.top, ch.bottom, () => {
      const top = Math.max(...this.links.map(l => l.intensity), 1e-300);
      for (const l of this.links) {
        const to = find([l.state, l.label]);
        if (!to) continue;
        g.globalAlpha = 0.25 + 0.75 * Math.sqrt(l.intensity / top);
        ch.line(...from, ...to, c.ink, 1.2);
        g.globalAlpha = 1; g.fillStyle = c.ink;
        g.beginPath(); g.arc(...to, 2.5, 0, 7); g.fill();
      }
      ch.line(from[0] - half, from[1], from[0] + half, from[1], c.ink, 4);
    });
  }

  /** [panel, level] under the point, or null. */
  hit(x, y) {
    if (!this.doc) return null;
    const half = clamp((this.X(1) - this.X(0)) * 0.36, 2, 26) + 4;
    for (let i = 0; i < this.panels.length; i++) {
      const p = this.panels[i], b = this.box(i);
      if (y < b[0] - 3 || y > b[1] + 3) continue;
      const Y = scale(b, this.ranges[p.state]);
      let best = null, d = 7;
      for (let k = 0; k < p.xs.length; k++) {
        if (Math.abs(this.X(p.xs[k]) - x) > half) continue;
        const e = Math.abs(Y(p.y[k]) - y);
        if (e < d) { d = e; best = [i, k]; }
      }
      return best;
    }
    return null;
  }

  hover(x, y) {
    const h = this.near = this.hit(x, y);
    if (!h) return null;
    const p = this.panels[h[0]], k = h[1], names = this.doc.names;
    return [p.label[k], `E = ${p.E[k].toFixed(this.units === 'MHz' ? 2 : 5)} ${this.units}`,
      names.map((n, i) => `${n} ${n === 'e/f' ? (p.qn[k][i] > 0 ? 'e' : 'f') : p.qn[k][i]}`).join('  '),
      ...(p.pop ? [`Population ${(100 * p.pop[k]).toPrecision(3)}% of the largest`] : [])];
  }
  leave() { this.near = null; }

  click(x, y) {
    const h = this.hit(x, y);
    if (!h) { this.selected = null; this.links = []; return; }
    const p = this.panels[h[0]];
    this.selected = [p.state, p.label[h[1]]]; this.links = [];
    this.on.select(p.state, p.qn[h[1]], p.label[h[1]]);
  }
  double(x, y) { if (!this.hit(x, y)) this.reset(); }

  drag(dx, dy) {
    if (!this.doc) return;
    this.fitted = false;
    const c = this.chart, d = dx / (c.right - c.left) * (this.x[1] - this.x[0]);
    this.x = this.x.map(v => v - d);
    const i = this.panels.findIndex((_, k) => { const b = this.box(k); return c.pointer && c.pointer[1] <= b[1] + 13; });
    const p = this.panels[i < 0 ? this.panels.length - 1 : i], b = this.box(0), r = this.ranges[p.state];
    const e = dy / (b[1] - b[0]) * (r[1] - r[0]);
    this.ranges[p.state] = r.map(v => v + e);
  }

  wheel(dx, dy, x, y) { this.zoom(Math.exp(clamp(dy || dx, -240, 240) * 0.002), x, y); }

  /** Zoom about a point; over an axis, only along it. */
  zoom(k, x = null, y = null) {
    if (!this.doc) return;
    this.fitted = false;
    const c = this.chart, both = x === null;
    if (both || x >= c.left) {
      const at = both ? (this.x[0] + this.x[1]) / 2 : this.x[0] + (x - c.left) / (c.right - c.left) * (this.x[1] - this.x[0]);
      if (k > 1 || this.x[1] - this.x[0] > 1) this.x = this.x.map(v => at + (v - at) * k);
    }
    this.panels.forEach((p, i) => {
      const b = this.box(i), r = this.ranges[p.state];
      if (!both && (y < b[0] || y > b[1] + (i < this.panels.length - 1 ? 13 : 0))) return;
      const at = both ? (r[0] + r[1]) / 2 : r[1] - (y - b[0]) / (b[1] - b[0]) * (r[1] - r[0]);
      if (k > 1 || r[1] - r[0] > 1e-9) this.ranges[p.state] = r.map(v => at + (v - at) * k);
    });
    c.draw();
  }

  key(key) {
    const step = { ArrowLeft: [60, 0], ArrowRight: [-60, 0], ArrowUp: [0, 40], ArrowDown: [0, -40] }[key];
    if (step) this.drag(...step);
    else if (key === '+' || key === '=') this.zoom(0.7);
    else if (key === '-' || key === '_') this.zoom(1 / 0.7);
    else if (key === 'Home' || key === '0') this.reset();
    else return false;
    return true;
  }
}

// ---- Fortrat diagram ---------------------------------------------------------------------------

/** J'' against the position of every line, coloured by branch. It shares its range with the plot. */
export class FortratDiagram {
  /** @param on pick(point, x, y, clientX, clientY) */
  constructor(chart, plot, on) {
    this.chart = chart; this.plot = plot; this.on = on; this.doc = null; this.y = [0, 1]; this.marked = null;
  }

  set(doc) {
    this.doc = doc;
    const runs = new Map();
    doc.freq.forEach((_, i) => { const s = doc.series_of[i]; if (!runs.has(s)) runs.set(s, []); runs.get(s).push(i); });
    for (const r of runs.values()) r.sort((a, b) => doc.x[a] - doc.x[b]);
    this.runs = runs;
    if (!this.zoomed) this.y = [-0.7, Math.max(1, ...doc.x) + 1];
    this.chart.draw();
  }
  reset() { this.zoomed = false; if (this.doc) this.set(this.doc); this.plot.showFull(); }

  get box() { const c = this.chart, strip = this.strip ? clamp((c.bottom - c.top) * 0.22, 40, 120) : 0; return [c.top, c.bottom - strip]; }
  get strip() { return this.plot.view?.data.length > 0; }

  paint(g, c) {
    const ch = this.chart, p = this.plot, d = this.doc, X = f => p.x(f), box = this.box;
    ch.axisX(p.lo, p.hi, `Frequency (${p.units})`, ch.bottom, [ch.top, ch.bottom]);
    if (this.strip) this.paintStrip([box[1] + 4, ch.bottom]);
    if (!d) return;
    ch.axisY(...this.y, box, `${d.axis}″ of the lower level`, true);
    ch.line(ch.left, Math.round(box[1]) + 0.5, ch.right, Math.round(box[1]) + 0.5, c.axis);
    const Y = scale(box, this.y);
    ch.clip(...box, () => {
      for (const [s, run] of this.runs) {
        if (run.length < 2) continue;
        const on = this.marked === s;
        g.globalAlpha = on ? 1 : 0.3; g.strokeStyle = on ? c.ink : c[branchColor(d.branch[run[0]])]; g.lineWidth = on ? 1.8 : 1;
        g.beginPath();
        run.forEach((i, k) => k ? g.lineTo(X(d.freq[i]), Y(d.x[i])) : g.moveTo(X(d.freq[i]), Y(d.x[i])));
        g.stroke();
      }
      g.globalAlpha = 1;
      for (let i = d.freq.length - 1; i >= 0; i--) {
        const x = X(d.freq[i]);
        if (x < ch.left - 5 || x > ch.right + 5) continue;
        g.fillStyle = c[branchColor(d.branch[i])];
        g.beginPath(); g.arc(x, Y(d.x[i]), 1.5 + 3 * Math.sqrt(Math.sqrt(d.intensity[i])), 0, 7); g.fill();
      }
      if (this.near !== null && this.near !== undefined) {
        g.strokeStyle = c.ink; g.lineWidth = 1.5;
        g.beginPath(); g.arc(X(d.freq[this.near]), Y(d.x[this.near]), 7, 0, 7); g.stroke();
      }
    });
    if (ch.pointer && ch.pointer[0] >= ch.left && ch.pointer[0] <= ch.right) {
      g.setLineDash([2, 3]); ch.line(ch.pointer[0], ch.top, ch.pointer[0], ch.bottom, c.muted); g.setLineDash([]);
    }
  }

  /** The measured spectrum of the selected tab below the diagram. */
  paintStrip(box) {
    const ch = this.chart, p = this.plot;
    ch.clip(...box, () => {
      for (const d of p.view.data) {
        const a = Math.max(0, lowerBound(d.x, p.lo) - 1), b = Math.min(d.x.length, lowerBound(d.x, p.hi) + 1);
        const y = scale(box, range([...d.min.slice(a, b), ...d.max.slice(a, b)]));
        trace(ch.g, b - a, i => p.x(d.x[a + i]), i => y(d.min[a + i]), i => y(d.max[a + i]), p.seriesColor(d.id));
      }
    });
    ch.rotated('Measured', ...box);
  }

  hit(x, y) {
    const d = this.doc, box = this.box;
    if (!d || y > box[1] + 4) return null;
    const Y = scale(box, this.y), tol = 9 * this.plot.perPixel, f = this.plot.freq(x);
    let best = null, near = 81;
    for (let i = 0; i < d.freq.length; i++) {
      if (Math.abs(d.freq[i] - f) > tol) continue;
      const q = (this.plot.x(d.freq[i]) - x) ** 2 + (Y(d.x[i]) - y) ** 2;
      if (q < near) { near = q; best = i; }
    }
    return best;
  }
  point(i) { const d = this.doc; return { freq: d.freq[i], J: d.x[i], axis: d.axis, series: d.series[d.series_of[i]] ?? null }; }

  hover(x, y) {
    this.near = this.hit(x, y);
    this.marked = this.near === null ? null : this.doc.series_of[this.near];
    if (this.near === null) return x >= this.chart.left && x <= this.chart.right ? [this.plot.freq(x).toFixed(freqDecimals(this.plot.perPixel))] : null;
    const p = this.point(this.near);
    return [p.series?.label ?? 'A weak series', `${p.axis}″ = ${p.J}   ${p.freq.toFixed(freqDecimals(this.plot.perPixel))} ${this.plot.units}`];
  }
  leave() { this.near = null; this.marked = null; }
  click(x, y, cx, cy) { const i = this.hit(x, y); if (i !== null) this.on.pick(this.point(i), cx, cy); }
  menu(x, y, cx, cy) { this.click(x, y, cx, cy); }
  double(x, y) { if (this.hit(x, y) === null) this.reset(); }
  drag(dx, dy) {
    this.plot.pan(-dx / this.plot.width);
    if (this.zoomed) { const b = this.box, e = dy / (b[1] - b[0]) * (this.y[1] - this.y[0]); this.y = this.y.map(v => v + e); }
  }
  wheel(dx, dy, x, y) {
    if (Math.abs(dx) > Math.abs(dy)) { this.plot.pan(clamp(dx / this.plot.width, -0.5, 0.5)); return; }
    const k = Math.exp(clamp(dy, -240, 240) * 0.002);
    if (x < this.chart.left) {
      const b = this.box, at = this.y[1] - (y - b[0]) / (b[1] - b[0]) * (this.y[1] - this.y[0]);
      this.zoomed = true; this.y = this.y.map(v => at + (v - at) * k);
      return;
    }
    this.plot.zoom(k, this.plot.freq(clamp(x, this.chart.left, this.chart.right)), false);
    this.plot.settleSoon();
  }
  key(key, fast) {
    const p = this.plot;
    if (key === 'ArrowLeft') p.pan(fast ? -0.5 : -0.1);
    else if (key === 'ArrowRight') p.pan(fast ? 0.5 : 0.1);
    else if (key === '+' || key === '=') p.zoom(0.7);
    else if (key === '-' || key === '_') p.zoom(1 / 0.7);
    else if (key === 'Home' || key === '0') this.reset();
    else if (key === '[') p.step(-1);
    else if (key === ']') p.step(1);
    else return false;
    return true;
  }
}

// ---- Loomis-Wood plot --------------------------------------------------------------------------

const ROW = 30;                           // smallest height of a row, px

/** One strip of the spectrum per line of a series, centred on the calculated position. */
export class LoomisWood {
  /** @param on rows(): other rows are on screen; width(w); assign(row, position); remove(row, x, y) */
  constructor(chart, plot, on) {
    this.chart = chart; this.plot = plot; this.on = on; this.scrolls = true;
    this.doc = null; this.scroll = 0; this.same = false; this.cursor = null;     // cursor: [row, offset]
  }

  set(doc, color) {
    const other = doc.chosen !== this.doc?.chosen;
    this.doc = doc; this.color = color;
    if (other) { this.scroll = 0; this.cursor = null; }
    if (this.cursor && !(this.cursor[0] < doc.rows.length)) this.cursor = null;
    this.limit();
    this.chart.draw();
  }

  get height() { const c = this.chart, n = Math.max(1, this.doc?.rows.length ?? 1); return Math.max(ROW, Math.min(90, (c.bottom - c.top) / n)); }
  get visible() { return Math.ceil((this.chart.bottom - this.chart.top) / this.height) + 1; }
  /** First row that needs a trace, and how many. */
  get wanted() { return [Math.max(0, Math.floor(this.scroll) - 2), this.visible + 4]; }
  get most() { return Math.max(0, (this.doc?.rows.length ?? 0) - (this.chart.bottom - this.chart.top) / this.height); }
  limit() { this.scroll = clamp(this.scroll, 0, this.most); }
  resized() { this.limit(); this.on.rows(); }
  reset() { this.scroll = 0; this.on.width(null); }

  base(n) { return this.chart.bottom - (n - this.scroll) * this.height; }          // J rises upwards
  X(v) { const c = this.chart, W = this.doc.width; return c.left + (v + W) / (2 * W) * (c.right - c.left); }
  offset(x) { const c = this.chart, W = this.doc.width; return (x - c.left) / (c.right - c.left) * 2 * W - W; }

  paint(g, c) {
    const d = this.doc, ch = this.chart;
    if (!d || !d.rows.length) return;
    const h = this.height, W = d.width;
    ch.axisX(-W, W, `Measured − calculated position (${this.plot.units})`, ch.bottom, [ch.top, ch.bottom]);
    ch.rotated(`${d.rows[0].axis}″ of the lower level`, ch.top, ch.bottom);
    const shown = d.rows.filter(r => r.trace), tops = shown.map(r => Math.max(...r.trace.max)), lows = shown.map(r => Math.min(...r.trace.min));
    const all = [Math.min(...lows), Math.max(...tops)];
    d.rows.forEach((r, n) => {
      const y1 = this.base(n), y0 = y1 - h;
      if (y1 < ch.top || y0 > ch.bottom) return;
      const a = Math.max(ch.top, y0), b = Math.min(ch.bottom, y1);
      if (this.cursor?.[0] === n) { g.fillStyle = c.select; g.fillRect(ch.left, a, ch.right - ch.left, b - a); }
      if (b - a > 11) ch.text(String(r.J), ch.left - 6, (a + b) / 2, r.assigned ? c.ink : c.muted, 'right');
      ch.clip(ch.top, ch.bottom, () => {
        ch.line(ch.left, Math.round(y1) + 0.5, ch.right, Math.round(y1) + 0.5, c.grid);
        const top = Math.max(...(r.lines?.intensity ?? [1]));
        (r.lines?.x ?? []).forEach((x, i) => {
          const px = this.X(x), own = Math.abs(x) < 1e-9 * Math.max(1, Math.abs(r.freq));
          if (!own) ch.line(px, y1, px, y1 - 3 - 0.3 * h * Math.sqrt(r.lines.intensity[i] / top), c.axis, 1.5);
        });
        const t = r.trace;
        if (!t) return;
        const [lo, hi] = this.same ? all : [Math.min(...t.min), Math.max(...t.max)];
        const y = v => y1 - 2 - (hi > lo ? (v - lo) / (hi - lo) : 0) * (h - 5);
        trace(g, t.x.length, i => this.X(t.x[i]), i => y(t.min[i]), i => y(t.max[i]), c[this.color]);
      });
    });
    ch.clip(ch.top, ch.bottom, () => {
      const x0 = Math.round(this.X(0)) + 0.5;
      g.setLineDash([4, 4]); ch.line(x0, ch.top, x0, ch.bottom, c.ink); g.setLineDash([]);
      let last = null;
      d.rows.forEach((r, n) => {
        if (!r.assigned) return;
        const at = [this.X(r.assigned.observed - r.freq), this.base(n) - h / 2];
        if (last && last[2] === n - 1) ch.line(last[0], last[1], at[0], at[1], c.ink);
        last = [...at, n];
        g.beginPath(); g.arc(at[0], at[1], 4, 0, 7); g.fillStyle = r.assigned.active ? c.ink : c.surface; g.fill();
        g.strokeStyle = c.ink; g.lineWidth = 1.2; g.stroke();
      });
      if (this.cursor) {
        const [n, v] = this.cursor, x = this.X(v), y1 = this.base(n);
        ch.line(x, y1 - h, x, y1, c.ink);
        const peak = this.peak(n, v);
        if (peak !== null) { g.strokeStyle = c.ink; g.lineWidth = 2; g.beginPath(); g.arc(this.X(peak), y1 - h + 6, 4, 0, 7); g.stroke(); }
      }
    });
  }

  /** Offset of the highest column of row `n` within 6 px, or null where there is no data. */
  peak(n, v) {
    const t = this.doc.rows[n]?.trace;
    if (!t || !this.snap) return null;
    const tol = 6 * 2 * this.doc.width / (this.chart.right - this.chart.left);
    let best = null, top = -Infinity;
    for (let i = lowerBound(t.x, v - tol); i < t.x.length && t.x[i] <= v + tol; i++) if (t.max[i] > top) { top = t.max[i]; best = t.x[i]; }
    return best;
  }
  get snapWidth() { return this.snap ? 6 * 2 * this.doc.width / (this.chart.right - this.chart.left) : 0; }

  row(x, y) {
    const c = this.chart;
    if (!this.doc || x < c.left || x > c.right || y < c.top || y > c.bottom) return null;
    const n = Math.floor((c.bottom - y) / this.height + this.scroll);
    return n >= 0 && n < this.doc.rows.length ? n : null;
  }

  text([n, v]) {
    const r = this.doc.rows[n], d = freqDecimals(2 * this.doc.width / (this.chart.right - this.chart.left));
    const sign = q => (q > 0 ? '+' : '') + q.toFixed(d).replace('-', '−');
    return [r.label, `${(r.freq + v).toFixed(d)} ${this.plot.units} (${sign(v)})`,
      ...(r.assigned ? [`Assigned at ${r.assigned.observed.toFixed(d)} (${sign(r.assigned.observed - r.freq)})`] : [])];
  }

  hover(x, y) {
    const n = this.row(x, y);
    this.cursor = n === null ? null : [n, this.offset(x)];
    return this.cursor && this.text(this.cursor);
  }
  leave() { this.cursor = null; }
  click(x, y) { const n = this.row(x, y); if (n !== null) this.use(n, this.offset(x)); }
  use(n, v) { this.on.assign(this.doc.rows[n], this.doc.rows[n].freq + v, this.snapWidth); }
  menu(x, y, cx, cy) { const n = this.row(x, y); if (n !== null) this.on.menu(this.doc.rows[n], this.doc.rows[n].freq + this.offset(x), cx, cy); }
  drag(dx, dy) { this.scroll += dy / this.height; this.limit(); this.on.rows(); }

  wheel(dx, dy, x, y, ctrl) {
    if (!this.doc) return;
    if (ctrl || x < this.chart.left || !this.most) { this.zoom(Math.exp(clamp(dy, -240, 240) * 0.002)); return; }
    this.scroll -= dy / this.height / 1.5; this.limit(); this.on.rows();
    this.hover(x, y);
  }
  zoom(k) { if (this.doc) this.on.width(this.doc.width * k); }

  key(key, fast) {
    if (!this.doc?.rows.length) return false;
    const px = 2 * this.doc.width / (this.chart.right - this.chart.left) * (fast ? 10 : 1);
    const [n, v] = this.cursor ?? [Math.floor(this.scroll), 0], last = this.doc.rows.length - 1;
    const move = (m, q) => {
      this.cursor = [clamp(m, 0, last), clamp(q, -this.doc.width, this.doc.width)];
      const top = (this.chart.bottom - this.chart.top) / this.height;
      if (this.cursor[0] < this.scroll) this.scroll = this.cursor[0];
      if (this.cursor[0] + 1 > this.scroll + top) this.scroll = this.cursor[0] + 1 - top;
      this.limit(); this.on.rows();
      this.chart.on.hover(this.text(this.cursor), this.X(this.cursor[1]), clamp(this.base(this.cursor[0]), this.chart.top, this.chart.bottom));
    };
    if (key === 'ArrowUp') move(n + (this.cursor ? 1 : 0), v);
    else if (key === 'ArrowDown') move(n - (this.cursor ? 1 : 0), v);
    else if (key === 'ArrowLeft') move(n, v - px);
    else if (key === 'ArrowRight') move(n, v + px);
    else if (key === 'Enter' && this.cursor) this.use(n, v);
    else if (key === 'Delete' && this.cursor && this.doc.rows[n].assigned) this.on.remove(this.doc.rows[n]);
    else if (key === '+' || key === '=') this.zoom(0.7);
    else if (key === '-' || key === '_') this.zoom(1 / 0.7);
    else if (key === 'Home' || key === '0') this.reset();
    else return false;
    return true;
  }
}
