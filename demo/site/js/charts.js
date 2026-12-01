/* Small dependency-free SVG chart helpers shared by site.js and demo.js. */
(() => {
  const NS = 'http://www.w3.org/2000/svg';
  const MODELS = ['yolov8n', 'yolov8m'];
  const LABEL = { yolov8n: 'YOLOv8n', yolov8m: 'YOLOv8m' };
  const KIND = { yolov8n: 'nano · 3.0M', yolov8m: 'medium · 25.9M' };
  const color = (m) => `var(--m-${m})`;

  function S(tag, attrs = {}, parent) {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
    if (parent) parent.append(e);
    return e;
  }
  function H(tag, attrs = {}, parent, text) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null) continue;
      if (k === 'class') e.className = v; else if (k === 'style') e.style.cssText = v; else e.setAttribute(k, v);
    }
    if (text != null) e.textContent = text;
    if (parent) parent.append(e);
    return e;
  }
  function T(tag, attrs, parent, text) { const e = S(tag, attrs, parent); e.textContent = text; return e; }
  function linear([d0, d1], [r0, r1]) {
    const f = (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
    f.invert = (p) => d0 + ((p - r0) / (r1 - r0)) * (d1 - d0);
    return f;
  }
  const fmt = (v, d = 1) => (v == null || Number.isNaN(Number(v)) ? '—' : Number(v).toFixed(d));

  /* Calls draw(width) when the host's width changes; returns a function that forces a redraw. */
  function onWidth(host, draw) {
    let w = 0;
    let raf = 0;
    const run = (force) => {
      const nw = Math.round(host.clientWidth);
      if (!nw || (!force && nw === w)) return;
      w = nw;
      draw(nw);
    };
    new ResizeObserver(() => { cancelAnimationFrame(raf); raf = requestAnimationFrame(() => run(false)); }).observe(host);
    return () => run(true);
  }

  function tooltip(host) {
    const tip = H('div', { class: 'tip', hidden: '' }, host);
    return {
      show(x, y, lines) {
        tip.replaceChildren();
        for (const l of lines) {
          const row = H('div', { class: l.h ? 'h' : null }, tip);
          if (l.color) H('i', { class: 'sw', style: `background:${l.color}` }, row);
          row.append(document.createTextNode(l.text));
        }
        tip.hidden = false;
        const w = host.clientWidth;
        const tw = tip.offsetWidth;
        let left = x + 14;
        if (left + tw > w) left = x - tw - 14;
        tip.style.left = `${Math.max(0, left)}px`;
        tip.style.top = `${Math.max(0, y)}px`;
      },
      hide() { tip.hidden = true; },
    };
  }

  function measure(svg, texts, cls = 'tick') {
    let m = 0;
    for (const t of texts) { const n = T('text', { class: cls, x: -9999, y: -9999 }, svg, t); m = Math.max(m, n.getComputedTextLength()); n.remove(); }
    return m;
  }

  /*
   * lineChart(host, width, {
   *   label, height, x: {domain, ticks: [[v, label]], snap}, y: {domain, ticks, fmt},
   *   series: [{id, color, points: [[x, y, {wrong}]]}], refs: [{x|y, label}], select: xValue,
   *   tip: (x) => lines, onPick: (x) => void })
   */
  function lineChart(host, width, o) {
    host.replaceChildren();
    const h = o.height || 260;
    const svg = S('svg', { width, height: h, viewBox: `0 0 ${width} ${h}`, role: 'img', 'aria-label': o.label }, host);
    const yLabels = o.y.ticks.map((v) => (o.y.fmt ? o.y.fmt(v) : String(v)));
    const m = { t: 14, r: 18, b: 30, l: Math.ceil(measure(svg, yLabels)) + 14, ...(o.margin || {}) };
    const x = linear(o.x.domain, [m.l, width - m.r]);
    const y = linear(o.y.domain, [h - m.b, m.t]);
    o.y.ticks.forEach((v, i) => {
      S('line', { class: 'grid', x1: m.l, x2: width - m.r, y1: y(v), y2: y(v) }, svg);
      T('text', { class: 'tick', x: m.l - 8, y: y(v), 'text-anchor': 'end', 'dominant-baseline': 'middle' }, svg, yLabels[i]);
    });
    S('line', { class: 'axis', x1: m.l, x2: width - m.r, y1: h - m.b, y2: h - m.b }, svg);
    const step = (width - m.l - m.r) / Math.max(1, o.x.ticks.length - 1);
    const every = step < 34 ? Math.ceil(34 / step) : 1;
    o.x.ticks.forEach(([v, lab], i) => {
      if (i % every && i !== o.x.ticks.length - 1) return;
      T('text', { class: 'tick', x: x(v), y: h - m.b + 18, 'text-anchor': 'middle' }, svg, lab);
    });
    for (const r of o.refs || []) {
      if (r.y != null) {
        S('line', { class: 'ref', x1: m.l, x2: width - m.r, y1: y(r.y), y2: y(r.y) }, svg);
        if (r.label) T('text', { class: 'ref-label', x: width - m.r, y: y(r.y) - 6, 'text-anchor': 'end' }, svg, r.label);
      } else if (r.x != null && r.x >= o.x.domain[0] && r.x <= o.x.domain[1]) {
        S('line', { class: r.cls || 'ref', x1: x(r.x), x2: x(r.x), y1: m.t, y2: h - m.b }, svg);
        if (r.label) {
          const anchor = x(r.x) > width - 120 ? 'end' : 'start';
          T('text', { class: r.cls ? `${r.cls}-label` : 'ref-label', x: x(r.x) + (anchor === 'end' ? -6 : 6), y: m.t + 10, 'text-anchor': anchor }, svg, r.label);
        }
      }
    }
    if (o.select != null) S('line', { class: 'sel', x1: x(o.select), x2: x(o.select), y1: m.t, y2: h - m.b }, svg);
    for (const s of o.series) {
      if (!s.band) continue;  // [[x, lo, hi]]: range across seeds, drawn under every line
      const top = s.band.map((b, i) => `${i ? 'L' : 'M'}${x(b[0]).toFixed(1)},${y(b[2]).toFixed(1)}`).join('');
      const bot = s.band.slice().reverse().map((b) => `L${x(b[0]).toFixed(1)},${y(b[1]).toFixed(1)}`).join('');
      S('path', { class: 'band', d: `${top}${bot}Z`, style: `fill:${s.color}` }, svg);
    }
    for (const s of o.series) {
      const d = s.points.map((p, i) => `${i ? 'L' : 'M'}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join('');
      S('path', { class: 'line', d, style: `stroke:${s.color}` }, svg);
      if (s.dots !== false) {
        for (const p of s.points) {
          S('circle', { class: p[2] && p[2].wrong ? 'pt wrong' : 'pt', cx: x(p[0]), cy: y(p[1]), r: p[2] && p[2].wrong ? 4.5 : 4, style: `fill:${s.color}` }, svg);
        }
      }
      if (s.endLabel) {
        const last = s.points[s.points.length - 1];
        T('text', { class: 'val', x: x(last[0]) + 8, y: y(last[1]), 'dominant-baseline': 'middle' }, svg, s.endLabel);
      }
    }
    if (o.tip) {
      const tip = tooltip(host);
      const guide = S('line', { class: 'guide', y1: m.t, y2: h - m.b, visibility: 'hidden' }, svg);
      const hit = S('rect', { x: m.l, y: 0, width: Math.max(0, width - m.l - m.r), height: h, fill: 'transparent', style: o.onPick ? 'cursor:pointer' : 'cursor:crosshair' }, svg);
      const at = (e) => {
        const box = svg.getBoundingClientRect();
        let v = x.invert(e.clientX - box.left);
        v = Math.max(o.x.domain[0], Math.min(o.x.domain[1], v));
        return o.x.snap ? o.x.snap(v) : v;
      };
      const move = (e) => {
        const v = at(e);
        guide.setAttribute('x1', x(v)); guide.setAttribute('x2', x(v)); guide.setAttribute('visibility', 'visible');
        tip.show(x(v), m.t, o.tip(v));
      };
      hit.addEventListener('pointermove', move);
      hit.addEventListener('pointerdown', move);
      hit.addEventListener('pointerleave', () => { guide.setAttribute('visibility', 'hidden'); tip.hide(); });
      if (o.onPick) hit.addEventListener('click', (e) => o.onPick(at(e)));
    }
    return { svg, x, y, m, h };
  }

  window.NC = { MODELS, LABEL, KIND, color, S, H, T, linear, fmt, onWidth, tooltip, measure, lineChart };
})();
