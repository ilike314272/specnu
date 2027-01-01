// Spectrum plot on a 2D canvas: measured data above, simulation below, sticks and assignments.
// The module knows nothing about the server. It owns the visible range and its history, and
// draws whatever view document it was last given, transformed to the current range.

const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
const GUTTER = 58, RIGHT = 12, TOP = 10, BOTTOM = 40;
const CLICK_PX = 4;                       // pointer travel below this is a click, not a drag
export const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

/** A step of 1, 2 or 5 times a power of ten giving at most `n` intervals. */
export function niceStep(span, n) {
  const raw = span / Math.max(1, n), p = 10 ** Math.floor(Math.log10(raw));
  const m = raw / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p;
}

/** Decimals needed to write multiples of `step` exactly. */
const decimalsFor = step => clamp(-Math.floor(Math.log10(step) + 1e-9), 0, 15);

/** Ticks for [lo, hi]. With many leading digits in common, labels are relative to `offset`. */
export function ticks(lo, hi, count) {
  const step = niceStep(hi - lo, count), dec = decimalsFor(step);
  const digits = Math.floor(Math.log10(Math.max(Math.abs(lo), Math.abs(hi), 1))) + 1 + dec;
  let base = 0, unit = 1;
  if (digits > 7 && dec > 0) {
    unit = Math.round(10 ** Math.ceil(Math.log10(hi - lo) - 1e-9) / step);
    base = Math.floor(Math.round(lo / step) / unit) * unit;       // in steps, so it stays exact
  }
  const out = [];
  for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + step * 1e-9 && out.length < 100; k++)
    out.push({ value: k * step, label: ((k - base) * step).toFixed(dec).replace(/^-/, '−') });
  const offDec = Math.max(0, dec - Math.round(Math.log10(unit)));
  return { list: out, offset: base ? (base * step).toFixed(Math.min(15, offDec + 1)).replace(/\.?0+$/, '') : '' };
}

/** A frequency with just enough decimals to tell neighbouring pixels apart. */
export function freqDecimals(perPixel) {
  return clamp(Math.ceil(-Math.log10(perPixel)) + 1, 0, 12);
}

export class Plot {
  /**
   * @param canvas the canvas element; its parent decides the size
   * @param on callbacks: range(settled), hover(freq|null, x, y), click(freq, x, y),
   *           dblclick(), shift(delta), lock(locked),
   *           menu(freq, x, y, assignment id or null, clientX, clientY) on a right click
   */
  constructor(canvas, on) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.on = on;
    this.lo = 0; this.hi = 1;
    this.full = [0, 1];
    this.hist = []; this.at = -1;
    this.view = null;
    this.assignments = []; this.selected = null; this.highlight = null;
    this.units = ''; this.colors = {}; this.seriesColor = () => '#888';
    this.sticks = true; this.overlay = false; this.locked = false; this.simulation = true;
    this.hasData = false; this.assigning = false; this.snapPx = 0; this.difference = false;
    this.range = { data: [0, 1], sim: [0, 1], stick: 1, diff: [-1, 1] };
    this.cursor = null;                   // frequency under the pointer or keyboard cursor
    this.shift = 0;                       // movement of the simulation not yet in `view` (Alt+drag)
    this.linkShift = 0;                   // the same for `assignments`
    this.box = null;
    this.w = this.h = 0;
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    addEventListener('resize', () => { if (devicePixelRatio !== this.dpr) this.resize(); });    // moved to another screen
    this.bind();
    this.resize();
  }

  // ---- geometry and range ------------------------------------------------------------

  get width() { return Math.max(1, this.w - GUTTER - RIGHT); }
  get perPixel() { return (this.hi - this.lo) / this.width; }
  x(f) { return GUTTER + (f - this.lo) / (this.hi - this.lo) * this.width; }
  freq(x) { return this.lo + (x - GUTTER) * this.perPixel; }

  resize() {
    const r = this.canvas.parentElement.getBoundingClientRect(), d = devicePixelRatio || 1;
    if (!r.width || !r.height) return;
    const changed = r.width !== this.w;
    this.w = r.width; this.h = r.height; this.dpr = d;
    this.canvas.width = Math.round(r.width * d);
    this.canvas.height = Math.round(r.height * d);
    this.paint();                         // at once: setting the size cleared the canvas
    if (changed) this.on.range?.(true);
  }

  /** Change the visible range. `settle` records it in the history. */
  setRange(lo, hi, settle = true) {
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return;
    const fullSpan = this.full[1] - this.full[0];
    let mid = (lo + hi) / 2, span = Math.abs(hi - lo);
    const least = Math.max(Math.abs(mid) * 1e-10, 1e-9);
    span = clamp(span, least, Math.max(fullSpan * 20, least));
    mid = clamp(mid, this.full[0] - 10 * fullSpan, this.full[1] + 10 * fullSpan);
    this.lo = mid - span / 2; this.hi = mid + span / 2;
    if (settle) this.settle();
    this.on.range?.(settle);
    this.draw();
  }

  settle() {
    clearTimeout(this.settling); this.settling = 0;
    const c = this.hist[this.at];
    if (c && c[0] === this.lo && c[1] === this.hi) return;
    this.hist.splice(this.at + 1);
    this.hist.push([this.lo, this.hi]);
    if (this.hist.length > 100) this.hist.shift();
    this.at = this.hist.length - 1;
  }

  settleSoon() {
    clearTimeout(this.settling);
    this.settling = setTimeout(() => { this.settle(); this.on.range?.(true); }, 350);
  }

  canStep(d) { return this.at + d >= 0 && this.at + d < this.hist.length; }

  step(d) {
    if (this.settling) this.settle();
    if (!this.canStep(d)) return;
    this.at += d;
    [this.lo, this.hi] = this.hist[this.at];
    this.on.range?.(true);
    this.draw();
  }

  zoom(factor, at = (this.lo + this.hi) / 2, settle = true) {
    const least = Math.max(Math.abs(at) * 1e-10, 1e-9), span = this.hi - this.lo;
    const k = Math.max(factor, least / span);
    this.setRange(at - (at - this.lo) * k, at + (this.hi - at) * k, settle);
  }

  pan(fraction) {
    const d = (this.hi - this.lo) * fraction;
    this.setRange(this.lo + d, this.hi + d, false);
    this.settleSoon();
  }

  showFull() { this.setRange(...this.full); }

  /** Centre on a frequency, widening only if `spread` would not fit. */
  centre(f, spread = 0) {
    const half = Math.max((this.hi - this.lo) / 2, Math.abs(spread) * 1.3);
    this.setRange(f - half, f + half);
  }

  /** All frequencies were multiplied by `f` (a change of units). */
  rescale(f) {
    this.lo *= f; this.hi *= f;
    this.hist = this.hist.map(([a, b]) => [a * f, b * f]);
    if (this.cursor !== null) this.cursor *= f;
    const v = this.view;
    if (v) this.view = {
      ...v, lo: v.lo * f, hi: v.hi * f,
      lines: { ...v.lines, freq: v.lines.freq.map(q => q * f) },
      data: v.data.map(d => ({ ...d, x: d.x.map(q => q * f) })),
      difference: v.difference && { ...v.difference, x: v.difference.x.map(q => q * f) },
    };
  }

  setView(v) { this.view = v; this.draw(); }

  /** Up to `n` drawn lines within `px` pixels of a frequency, nearest first. */
  nearest(f, px = 8, n = 3) {
    const l = this.view?.lines;
    if (!l) return [];
    const tol = px * this.perPixel, out = [];
    for (let i = 0; i < l.freq.length; i++) {
      const d = Math.abs(l.freq[i] - f);
      if (d <= tol) out.push({ d, freq: l.freq[i], intensity: l.intensity[i], label: l.label[i] });
    }
    return out.sort((a, b) => a.d - b.d || b.intensity - a.intensity).slice(0, n);
  }

  /** Id of the assignment whose marker is at the point (x, y) of the canvas, or null. */
  assignmentAt(x, y) {
    const L = this.L;
    if (!L || y < L.lane[0] - 12 || y > L.lane[1] + 8) return null;
    let best = null, near = 6;
    for (const a of this.assignments) {
      const d = Math.abs(this.x(a.observed) - x);
      if (d <= near) { best = a.id; near = d; }
    }
    return best;
  }

  /** Highest drawn data column within `tol` of `f`, as [frequency, height], or null. */
  peakNear(f, tol) {
    let best = null;
    for (const d of this.view?.data ?? []) {
      for (let i = lowerBound(d.x, f - tol); i < d.x.length && d.x[i] <= f + tol; i++)
        if (!best || d.max[i] > best[1]) best = [d.x[i], d.max[i]];
    }
    return best;
  }

  // ---- drawing -----------------------------------------------------------------------

  draw() {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => { this.frame = 0; this.paint(); });
  }

  /** Whether measured minus simulated is drawn under the plot. */
  get showsDifference() { return this.difference && this.hasData && !!this.view?.difference; }

  layout() {
    const end = this.h - BOTTOM, rest = this.showsDifference ? clamp((end - TOP) * 0.2, 36, 110) : 0;
    const bottom = rest ? end - rest - 6 : end, total = bottom - TOP, diff = [end - rest, end];
    const stick = this.sticks ? clamp(total * 0.13, 16, 56) : 0;
    const lane = this.assignments.length ? 20 : 8;
    const body = total - stick - lane - 6;
    if (this.hasData && !this.overlay && this.simulation) {
      const half = body / 2;
      return { data: [TOP, TOP + half], lane: [TOP + half, TOP + half + lane],
               sim: [TOP + half + lane, TOP + body + lane], stick: [bottom - stick, bottom], split: true, diff, end };
    }
    const main = [TOP, TOP + body];
    return { data: main, sim: main, lane: [main[1], main[1] + lane], stick: [bottom - stick, bottom], split: false, diff, end };
  }

  autoY() {
    const v = this.view;
    if (!v) return;
    let top = 0;
    const [a, b] = this.simColumns();
    for (let i = a; i < b; i++) if (v.max[i] > top) top = v.max[i];
    this.range.sim = top > 0 ? [-0.02 * top, top * 1.06] : [-0.02, 1];   // room for a line at 0
    let lo = Infinity, hi = -Infinity;
    for (const d of v.data) {
      for (let i = lowerBound(d.x, this.lo); i < d.x.length && d.x[i] <= this.hi; i++) {
        if (d.min[i] < lo) lo = d.min[i];
        if (d.max[i] > hi) hi = d.max[i];
      }
    }
    if (hi >= lo) {
      const pad = (hi - lo) * 0.05 || Math.abs(hi) * 0.05 || 1;
      this.range.data = [lo - pad, hi + pad];
    }
    const r = v.difference;
    if (r) {
      let big = 0;
      for (let i = lowerBound(r.x, this.lo); i < r.x.length && r.x[i] <= this.hi; i++) big = Math.max(big, Math.abs(r.min[i]), Math.abs(r.max[i]));
      this.range.diff = big ? [-1.1 * big, 1.1 * big] : [-1, 1];
      // Drawn on top of each other, both have the same scale: that of the difference.
      if (this.difference && this.overlay && r.scale > 0 && hi >= lo) {
        this.range.sim = this.range.data.map(y => (y - r.baseline) / r.scale);
      }
    }
    let s = 0;
    v.lines.freq.forEach((f, i) => {
      if (f >= this.lo && f <= this.hi && v.lines.intensity[i] > s) s = v.lines.intensity[i];
    });
    this.range.stick = s || 1;
  }

  /** Index range of the simulated columns on screen, with one spare on each side. */
  simColumns() {
    const v = this.view, w = (v.hi - v.lo) / v.max.length, n = v.max.length;
    return [clamp(Math.floor((this.lo - this.shift - v.lo) / w) - 1, 0, n),
            clamp(Math.ceil((this.hi - this.shift - v.lo) / w) + 1, 0, n)];
  }

  paint() {
    const { ctx: g, colors: c, w, h } = this;
    if (!w) return;
    g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    g.font = this.font ?? '12px sans-serif';
    if (!this.locked) this.autoY();
    const L = this.layout(), right = GUTTER + this.width, v = this.view;
    this.L = L;

    this.paintFrequencyAxis(L);
    if (L.split) {
      this.paintValueAxis(L.data, this.range.data, 'Measured');
      this.paintValueAxis(L.sim, this.range.sim, 'Simulated');
    } else if (!this.hasData) {
      this.paintValueAxis(L.sim, this.range.sim, 'Simulated');
    } else if (!this.simulation) {
      this.paintValueAxis(L.data, this.range.data, 'Measured');
    } else if (this.showsDifference && v?.difference.scale > 0) {
      this.paintValueAxis(L.data, this.range.data, 'Measured');
    } else {
      this.rotated('Each scaled to fit', L.sim);
    }
    if (this.showsDifference) this.paintValueAxis(L.diff, this.range.diff, 'Meas. − sim.');

    const clip = ([a, b], f) => {
      g.save(); g.beginPath(); g.rect(GUTTER, a, this.width, b - a); g.clip(); f(); g.restore();
    };
    if (this.showsDifference) clip(L.diff, () => {
      const r = v.difference, y = scale(L.diff, this.range.diff);
      const a = Math.max(0, lowerBound(r.x, this.lo) - 1), b = Math.min(r.x.length, lowerBound(r.x, this.hi) + 1);
      trace(g, b - a, i => this.x(r.x[a + i]), i => y(r.min[a + i]), i => y(r.max[a + i]), c.muted);
    });
    if (v) {
      clip(L.data, () => {
        const y = scale(L.data, this.range.data);
        for (const d of v.data) {
          const a = Math.max(0, lowerBound(d.x, this.lo) - 1);
          const b = Math.min(d.x.length, lowerBound(d.x, this.hi) + 1);
          trace(g, b - a, i => this.x(d.x[a + i]), i => y(d.min[a + i]), i => y(d.max[a + i]),
            this.seriesColor(d.id), (b - a) * 7 < this.width);
        }
      });
      if (this.simulation) clip(L.sim, () => {
        const [a, b] = this.simColumns(), dx = (v.hi - v.lo) / v.max.length, y = scale(L.sim, this.range.sim);
        trace(g, b - a, i => this.x(v.lo + (a + i + 0.5) * dx + this.shift),
          i => y(v.min[a + i]), i => y(v.max[a + i]), c.sim);
      });
      if (this.sticks) clip(L.stick, () => {
        g.strokeStyle = c.sim; g.lineWidth = 1.2; g.beginPath();
        const [a, b] = L.stick, l = v.lines;
        for (let i = 0; i < l.freq.length; i++) {
          const x = Math.round(this.x(l.freq[i] + this.shift) * 2) / 2;
          if (x < GUTTER - 1 || x > right + 1) continue;
          g.moveTo(x, a); g.lineTo(x, a + Math.max(2, Math.min(1, l.intensity[i] / this.range.stick) * (b - a - 2)));
        }
        g.stroke();
      });
    }
    if (this.sticks) this.hline(L.stick[0], c.axis);
    clip([TOP, L.stick[1]], () => this.paintAssignments(L));
    clip([TOP, L.end], () => this.paintCursor(L));
  }

  hline(y, color) {
    const g = this.ctx;
    g.strokeStyle = color; g.lineWidth = 1; g.beginPath();
    g.moveTo(GUTTER, Math.round(y) + 0.5); g.lineTo(GUTTER + this.width, Math.round(y) + 0.5); g.stroke();
  }

  paintFrequencyAxis(L) {
    const { ctx: g, colors: c } = this, y = L.end;
    const t = ticks(this.lo, this.hi, clamp(Math.floor(this.width / 95), 2, 12));
    g.textAlign = 'center'; g.textBaseline = 'top'; g.lineWidth = 1;
    for (const k of t.list) {
      const x = Math.round(this.x(k.value)) + 0.5;
      g.strokeStyle = c.grid; g.beginPath(); g.moveTo(x, TOP); g.lineTo(x, y); g.stroke();
      g.strokeStyle = c.axis; g.beginPath(); g.moveTo(x, y); g.lineTo(x, y + 4); g.stroke();
      g.fillStyle = c.muted;
      const half = g.measureText(k.label).width / 2;
      g.fillText(k.label, clamp(x, GUTTER + half - 20, this.w - half - 1), y + 7);
    }
    this.hline(y, c.axis);
    g.fillStyle = c.ink;
    g.fillText(t.offset ? `Frequency − ${t.offset} (${this.units})` : `Frequency (${this.units})`,
      GUTTER + this.width / 2, y + 23);
  }

  rotated(text, [a, b]) {
    const g = this.ctx;
    if (g.measureText(text).width > b - a) return;
    g.save(); g.translate(11, (a + b) / 2); g.rotate(-Math.PI / 2);
    g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillStyle = this.colors.ink;
    g.fillText(text, 0, 0); g.restore();
  }

  paintValueAxis([a, b], [lo, hi], title) {
    const { ctx: g, colors: c } = this, y = scale([a, b], [lo, hi]);
    // One power of ten for the whole axis keeps labels short for values such as 5e-19.
    const e = Math.floor(Math.log10(Math.max(Math.abs(lo), Math.abs(hi)))), p = e > 3 || e < -2 ? e : 0;
    const step = niceStep(hi - lo, clamp(Math.floor((b - a) / 45), 1, 6));
    // decimals of the scaled step: for 5e-16 the step itself would need more than 15
    const dec = clamp(decimalsFor(step / 10 ** p), 0, 8);
    g.textAlign = 'right'; g.textBaseline = 'middle';
    for (let k = Math.ceil(lo / step); k * step <= hi; k++) {
      const py = Math.round(y(k * step)) + 0.5;
      g.strokeStyle = k ? c.grid : c.axis; g.lineWidth = 1;
      g.beginPath(); g.moveTo(GUTTER, py); g.lineTo(GUTTER + this.width, py); g.stroke();
      g.fillStyle = c.muted;
      g.fillText((k * step / 10 ** p).toFixed(dec).replace(/^-/, '−'), GUTTER - 6, clamp(py, a + 5, b - 3));
    }
    const sup = String(p).replace(/./g, ch => SUP[ch]);
    this.rotated(p ? `${title} (10${sup})` : title, [a, b]);
  }

  paintAssignments(L) {
    const { ctx: g, colors: c } = this, [t, b] = L.lane;
    const order = [...this.assignments].sort((p, q) => (p.id === this.selected) - (q.id === this.selected));
    for (const a of order) {
      const xo = this.x(a.observed), xc = a.calc === null ? null : this.x(a.calc + this.linkShift);
      if (Math.max(xo, xc ?? xo) < GUTTER - 20 || Math.min(xo, xc ?? xo) > GUTTER + this.width + 20) continue;
      const on = a.id === this.selected;
      g.strokeStyle = g.fillStyle = on ? c.accent : a.active ? c.ink : c.muted;
      g.lineWidth = on ? 1.5 : 1.2;
      g.globalAlpha = on ? 0.7 : 1;        // the peaks stay visible under the selected line
      g.setLineDash(a.active ? [] : [3, 3]);
      g.beginPath();
      g.moveTo(xo, on ? L.data[0] : t - 7); g.lineTo(xo, t + 3);
      if (xc !== null) { g.lineTo(xc, b - 3); g.lineTo(xc, on || !L.split ? L.stick[0] : b + 4); }
      g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
      g.beginPath(); g.arc(xo, t + 1, on ? 4 : 3, 0, 7);
      if (a.active) g.fill(); else { g.fillStyle = c.surface; g.fill(); g.stroke(); }
      if (on) this.tag(a.label, xo, L.data[0] + 2);
    }
  }

  tag(text, x, y) {
    const { ctx: g, colors: c } = this, w = g.measureText(text).width + 10;
    const left = x + 6 + w > GUTTER + this.width ? x - 6 - w : x + 6;
    g.fillStyle = c.surface; g.fillRect(left, y, w, 18);
    g.strokeStyle = c.axis; g.lineWidth = 1; g.strokeRect(left + 0.5, y + 0.5, w - 1, 17);
    g.fillStyle = c.ink; g.textAlign = 'left'; g.textBaseline = 'middle'; g.fillText(text, left + 5, y + 9.5);
  }

  paintCursor(L) {
    const { ctx: g, colors: c } = this;
    if (this.box) {
      const [a, b] = this.box, x = Math.min(a, b);
      g.fillStyle = c.accent; g.globalAlpha = 0.15; g.fillRect(x, TOP, Math.abs(b - a), L.end - TOP);
      g.globalAlpha = 1; g.strokeStyle = c.accent; g.lineWidth = 1;
      g.strokeRect(x + 0.5, TOP + 0.5, Math.abs(b - a), L.end - TOP - 1);
      return;
    }
    if (this.highlight !== null) {
      const x = this.x(this.highlight + this.shift);
      g.strokeStyle = c.accent; g.lineWidth = 2;
      g.beginPath(); g.moveTo(x, L.sim[0]); g.lineTo(x, L.stick[1]); g.stroke();
    }
    if (this.cursor === null) return;
    const x = Math.round(this.x(this.cursor)) + 0.5;
    g.strokeStyle = this.assigning ? c.accent : c.muted; g.lineWidth = 1;
    g.setLineDash(this.assigning ? [] : [2, 3]);
    g.beginPath(); g.moveTo(x, TOP); g.lineTo(x, L.end); g.stroke(); g.setLineDash([]);
    const peak = this.assigning && this.snapPx ? this.peakNear(this.cursor, this.snapPx * this.perPixel) : null;
    if (peak) {
      const px = this.x(peak[0]), py = scale(L.data, this.range.data)(peak[1]);
      g.strokeStyle = c.accent; g.lineWidth = 2; g.beginPath(); g.arc(px, clamp(py, TOP + 6, L.data[1]), 5, 0, 7); g.stroke();
    }
  }

  // ---- gestures ----------------------------------------------------------------------

  bind() {
    const el = this.canvas;
    const at = e => { const r = el.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    const inPlot = x => x >= GUTTER && x <= GUTTER + this.width;
    let drag = null, pinch = null;
    const touches = new Map();            // pointer id -> x of every finger on the plot

    el.addEventListener('wheel', e => {
      e.preventDefault();
      const [x, y] = at(e), unit = e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1;
      if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
        if (!drag) this.pan(clamp(e.deltaX * unit / this.width, -0.5, 0.5));
        return;
      }
      const k = Math.exp(clamp(e.deltaY * unit, -240, 240) * (e.ctrlKey ? 0.008 : 0.002));
      if (x < GUTTER) return this.scaleY(y, k);
      this.zoom(k, this.freq(clamp(x, GUTTER, GUTTER + this.width)), false);
      this.settleSoon();
      if (drag) { drag.lo = this.lo; drag.hi = this.hi; drag.x = x; }       // keep panning from here
    }, { passive: false });

    el.addEventListener('pointerdown', e => {
      const [x, y] = at(e);
      if (e.pointerType === 'touch') {
        touches.set(e.pointerId, x);
        if (touches.size === 2) {         // two fingers: zoom, and no click when they leave
          this.cancelDrag();
          const [a, b] = touches.values();
          pinch = { f: this.freq((a + b) / 2), gap: Math.max(10, Math.abs(a - b)), span: this.hi - this.lo };
          this.on.dragstart?.();
          return;
        }
      }
      if (e.button !== 0 || drag || pinch) return;
      if (!inPlot(x)) return;
      el.setPointerCapture(e.pointerId);
      drag = { x, y, x0: x, y0: y, lo: this.lo, hi: this.hi, moved: false,
               kind: e.shiftKey ? 'box' : e.altKey ? 'shift' : 'pan' };
      if (drag.kind !== 'pan') e.preventDefault();
    });

    el.addEventListener('pointermove', e => {
      const [x, y] = at(e);
      if (touches.has(e.pointerId)) touches.set(e.pointerId, x);
      if (pinch) {
        if (touches.size < 2) return;
        const [a, b] = touches.values(), span = pinch.span * pinch.gap / Math.max(10, Math.abs(a - b));
        const lo = pinch.f - ((a + b) / 2 - GUTTER) / this.width * span;
        this.setRange(lo, lo + span, false);
        return;
      }
      if (drag && !drag.moved && Math.hypot(x - drag.x0, y - drag.y0) >= CLICK_PX) {
        drag.moved = true;
        el.classList.toggle('panning', drag.kind === 'pan');
        this.on.dragstart?.();
      }
      if (drag?.moved) {
        const d = (x - drag.x) / this.width * (drag.hi - drag.lo);
        if (drag.kind === 'box') this.box = [drag.x0, clamp(x, GUTTER, GUTTER + this.width)];
        else if (drag.kind === 'shift') this.shift = this.linkShift = d;
        else this.setRange(drag.lo - d, drag.hi - d, false);
      }
      this.cursor = inPlot(x) ? this.freq(x) : null;
      this.on.hover?.(drag?.moved && drag.kind !== 'shift' ? null : this.cursor, x, y);
      this.draw();
    });

    const finish = (e, cancelled) => {
      if (!drag) return;
      const d = drag, [x, y] = at(e);
      drag = null;
      el.classList.remove('panning');
      const box = this.box, shift = this.shift;
      this.box = null;
      if (cancelled) {
        this.shift = this.linkShift = 0;
        if (d.kind === 'pan' && d.moved) this.setRange(d.lo, d.hi, false);
      } else if (!d.moved) {
        this.on.click?.(this.freq(d.x0), d.x0, y);
      } else if (d.kind === 'box') {
        if (box && Math.abs(box[1] - box[0]) > CLICK_PX) this.setRange(this.freq(Math.min(...box)), this.freq(Math.max(...box)));
      } else if (d.kind === 'shift') {
        if (shift) this.on.shift?.(shift);      // the caller resets `shift` once it is applied
      } else {
        this.settle(); this.on.range?.(true);
      }
      this.draw();
    };
    const lift = e => {
      if (!touches.delete(e.pointerId) || !pinch) return false;
      if (!touches.size) { pinch = null; this.cursor = null; this.settle(); this.on.range?.(true); }
      return true;
    };
    el.addEventListener('pointerup', e => { if (!lift(e)) finish(e, false); });
    el.addEventListener('pointercancel', e => { if (!lift(e)) finish(e, true); });
    this.cancelDrag = () => {
      if (!drag) return false;
      finish({ clientX: 0, clientY: 0 }, true);
      return true;
    };
    el.addEventListener('pointerleave', () => {
      if (drag) return;
      this.cursor = null; this.on.hover?.(null); this.draw();
    });
    el.addEventListener('dblclick', e => { if (inPlot(at(e)[0])) this.on.dblclick?.(); });
    el.addEventListener('contextmenu', e => {
      e.preventDefault();
      if (drag) return;
      const [x, y] = at(e);
      this.on.menu?.(this.freq(clamp(x, GUTTER, GUTTER + this.width)), x, y, this.assignmentAt(x, y), e.clientX, e.clientY);
    });
    el.addEventListener('keydown', e => this.key(e));
    el.addEventListener('blur', () => { this.cursor = null; this.on.hover?.(null); this.draw(); });
  }

  scaleY(y, k) {
    if (!this.L) return;
    if (!this.locked) { this.locked = true; this.on.lock?.(true); }
    const r = this.range, data = this.hasData && (!this.L.split || y < this.L.lane[1]);
    if (data) r.data = [r.data[0], r.data[0] + (r.data[1] - r.data[0]) * k];
    if (!data || !this.L.split) r.sim = [r.sim[0] * k, r.sim[1] * k];
    this.draw();
  }

  key(e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const fast = e.shiftKey;
    const moveCursor = d => {
      let f = this.cursor ?? (this.lo + this.hi) / 2;
      if (this.assigning) f += d * this.perPixel * (fast ? 10 : 1);
      else {
        const eps = this.perPixel * 0.01, s = (this.view?.lines.freq ?? [])
          .filter(q => q >= this.lo && q <= this.hi && (q - f) * d > eps).sort((a, b) => (a - b) * d);
        if (!s.length) return;
        f = s[0];
      }
      this.cursor = clamp(f, this.lo, this.hi);
      this.on.hover?.(this.cursor, this.x(this.cursor), this.L.sim[0] + 10);
      this.draw();
    };
    const act = {
      ArrowLeft: () => this.pan(fast ? -0.5 : -0.1), ArrowRight: () => this.pan(fast ? 0.5 : 0.1),
      ArrowUp: () => moveCursor(1), ArrowDown: () => moveCursor(-1),
      '+': () => this.zoom(0.7, this.cursor ?? undefined), '=': () => this.zoom(0.7, this.cursor ?? undefined),
      '-': () => this.zoom(1 / 0.7, this.cursor ?? undefined), '_': () => this.zoom(1 / 0.7, this.cursor ?? undefined),
      Home: () => this.showFull(), 0: () => this.showFull(),
      '[': () => this.step(-1), ']': () => this.step(1),
      Enter: () => {
        if (this.cursor !== null) this.on.click?.(this.cursor, this.x(this.cursor), this.L.sim[0] + 10);
      },
    }[e.key];
    if (!act) return;
    e.preventDefault();
    act();
  }
}

/** Draw a curve given by the lowest and highest value of each of `n` columns. */
export function trace(g, n, x, lo, hi, color, dots = false) {
  if (n < 1) return;
  g.strokeStyle = g.fillStyle = color;
  g.lineWidth = 1.4; g.lineJoin = 'round';
  g.beginPath();
  let last = hi(0);
  for (let i = 0; i < n; i++) {
    const px = x(i), a = lo(i), b = hi(i);
    // Enter each column at its nearer end, so a narrow peak is a solid stroke with no hatching.
    const [first, then] = Math.abs(a - last) < Math.abs(b - last) ? [a, b] : [b, a];
    i ? g.lineTo(px, first) : g.moveTo(px, first);
    if (a !== b) g.lineTo(px, then);
    last = then;
  }
  g.stroke();
  if (dots) for (let i = 0; i < n; i++) { g.beginPath(); g.arc(x(i), hi(i), 2, 0, 7); g.fill(); }
}

export const scale = ([a, b], [lo, hi]) => v => b - (v - lo) / (hi - lo) * (b - a);

/** First index with xs[i] >= v. */
export function lowerBound(xs, v) {
  let a = 0, b = xs.length;
  while (a < b) { const m = (a + b) >> 1; if (xs[m] < v) a = m + 1; else b = m; }
  return a;
}
