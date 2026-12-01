/* Page chrome and the interactive results (everything except the live demo). */
(() => {
  const { MODELS, LABEL, color, S, H, T, linear, fmt, onWidth, tooltip, measure, lineChart } = window.NC;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');

  /* ---------- toast ---------- */
  let toastTimer = 0;
  window.ncToast = (msg) => {
    const t = $('#toast');
    t.textContent = msg; t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.hidden = true; }, 2200);
  };

  /* ---------- theme ---------- */
  const themeListeners = [];
  window.ncOnTheme = (fn) => themeListeners.push(fn);
  $('#theme-toggle').addEventListener('click', () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    root.dataset.theme = dark ? 'light' : 'dark';
    try { localStorage.setItem('nc-theme', root.dataset.theme); } catch {}
    themeListeners.forEach((fn) => fn());
  });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => themeListeners.forEach((fn) => fn()));

  /* ---------- guilloché hero ---------- */
  (function guilloche() {
    const c = $('#guilloche');
    if (!c) return;
    const ctx = c.getContext('2d');
    let phase = 0, raf = 0, last = 0, visible = true;
    const size = () => {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      c.width = Math.round(c.clientWidth * dpr); c.height = Math.round(c.clientHeight * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    const draw = () => {
      const w = c.clientWidth, h = c.clientHeight;
      ctx.clearRect(0, 0, w, h);
      ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue('--thread').trim() || '#0d6e55';
      ctx.lineWidth = 0.7;
      const cx = w * (w < 700 ? 0.78 : 0.8), cy = h * 0.3, base = Math.max(220, Math.min(w, h * 1.3) * 0.36);
      const layers = [[1.0, 0.27, 0.58, 0.32], [0.82, 0.21, 0.47, 0.22], [0.62, 0.16, 0.36, 0.16]];
      layers.forEach(([Rk, rk, dk, a], li) => {
        const R = Rk * base, r = rk * base, d = dk * base, k = (R - r) / r;
        ctx.globalAlpha = a;
        ctx.beginPath();
        const steps = 2600, turns = 2 * Math.PI * 27;
        for (let i = 0; i <= steps; i++) {
          const t = (i / steps) * turns;
          const p = phase * (li % 2 ? -1 : 1);
          const x = cx + (R - r) * Math.cos(t + p) + d * Math.cos(k * t - p);
          const y = cy + (R - r) * Math.sin(t + p) - d * Math.sin(k * t - p);
          i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
        }
        ctx.stroke();
      });
      ctx.globalAlpha = 0.18;
      for (let j = 0; j < 12; j++) {
        ctx.beginPath();
        for (let x = 0; x <= w; x += 6) {
          const y = h - 34 + Math.sin(x / 38 + j * 0.42 + phase * 3) * 12 + Math.sin(x / 91 - j * 0.3) * 6 - j * 2.2;
          x ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
        }
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    };
    const loop = (ts) => {
      raf = requestAnimationFrame(loop);
      if (!visible || ts - last < 50) return;
      last = ts; phase += 0.0025; draw();
    };
    const start = () => { cancelAnimationFrame(raf); size(); draw(); if (!reduceMotion.matches) raf = requestAnimationFrame(loop); };
    new ResizeObserver(() => { size(); draw(); }).observe(c);
    new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(c);
    reduceMotion.addEventListener('change', start);
    window.ncOnTheme(draw);
    start();
  })();

  /* ---------- nav highlight ---------- */
  const links = $$('.nav-links a');
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      links.forEach((a) => a.classList.toggle('active', a.getAttribute('href') === `#${e.target.id}`));
    }
  }, { rootMargin: '-45% 0px -50% 0px' });
  $$('main section[id]').forEach((s) => io.observe(s));

  /* ---------- BibTeX ---------- */
  $('#copy-bib').addEventListener('click', async () => {
    const text = $('#bibtex').textContent;
    try { await navigator.clipboard.writeText(text); window.ncToast('BibTeX copied'); }
    catch {
      const r = document.createRange(); r.selectNodeContents($('#bibtex'));
      const sel = getSelection(); sel.removeAllRanges(); sel.addRange(r);
      window.ncToast('Selected. Press Ctrl+C or ⌘C to copy');
    }
  });

  /* ---------- data ---------- */
  fetch('data/site_data.json').then((r) => r.json()).then(init).catch(() => {
    window.ncToast("The results data didn't load, so the charts are empty.");
  });

  function init(D) {
    window.NC_DATA = D;
    const byModel = Object.fromEntries(D.models.map((m) => [m.model, m]));
    bind(D, byModel);
    explorer(D, byModel);
    calibration(D);
    drs(D, byModel);
    perclass(D);
    seeds(D);
    tests(D);
    metrics(D, byModel);
  }

  function bind(D, byModel) {
    for (const el of $$('[data-k]')) {
      const p = el.dataset.k.split(':');
      let v = null, dec = 1;
      if (p[0] === 'm') { v = byModel[p[1]]?.[p[2]]; dec = Number(p[3] ?? 1); }
      else if (p[0] === 'g') { v = D.grid[p[1]]?.[p[2]]?.[Number(p[3])]?.[p[4]]; }
      else if (p[0] === 'r') { v = D.reliability[p[1]]?.[p[2]]?.[p[3]]; }
      else if (p[0] === 'd') { v = { found: D.dataset.found, used: D.dataset.used, test: D.dataset.split.test }[p[1]]; dec = -1; }
      else if (p[0] === 'generated') { el.textContent = D.generated; continue; }
      else if (p[0] === 'ratio') { v = byModel.yolov8m.params_m / byModel.yolov8n.params_m; }
      else if (p[0] === 'pmin') { v = D.p_min; dec = 3; }
      else if (p[0] === 'test') { v = D.tests[Number(p[1])]?.[p[2]]; dec = 3; }
      if (v == null) continue;
      el.textContent = dec < 0 ? Number(v).toLocaleString('en-IN') : fmt(v, dec);
    }
  }

  /* ---------- robustness explorer ---------- */
  function explorer(D) {
    let corr = D.corruptions[0].id, sev = 3, mode = 'abs';
    const tabs = $('#rob-tabs');
    for (const c of D.corruptions) {
      const b = H('button', { type: 'button', role: 'tab', 'aria-selected': String(c.id === corr), 'data-corr': c.id }, tabs, c.label);
      b.addEventListener('click', () => { corr = c.id; update(); });
    }
    $$('#results [data-mode]').forEach((b) => b.addEventListener('click', () => { mode = b.dataset.mode; update(); }));
    $('#rob-sev').addEventListener('input', (e) => { sev = Number(e.target.value); update(); });
    const meta = () => D.corruptions.find((c) => c.id === corr);
    const val = (m, s) => {
      const pts = D.grid[m][corr];
      return mode === 'abs' ? pts[s].map50 : (pts[s].map50 / pts[0].map50) * 100;
    };
    const host = $('#rob-chart');
    const redraw = onWidth(host, (w) => lineChart(host, w, {
      label: `mAP@0.5 by severity under ${meta().label.toLowerCase()} for YOLOv8n and YOLOv8m`,
      height: Math.max(240, Math.min(340, w * 0.55)),
      x: { domain: [0, 5], ticks: [[0, 'Clean'], [1, 'S1'], [2, 'S2'], [3, 'S3'], [4, 'S4'], [5, 'S5']], snap: (v) => Math.round(v) },
      y: { domain: [0, mode === 'abs' ? 100 : 105], ticks: [0, 25, 50, 75, 100], fmt: (v) => (mode === 'abs' ? `${v}` : `${v}%`) },
      series: MODELS.map((m) => {
        const pts = D.grid[m][corr], base = mode === 'abs' ? 1 : 100 / pts[0].map50;
        return { id: m, color: color(m), points: [0, 1, 2, 3, 4, 5].map((s) => [s, val(m, s)]),
          band: pts.map((p) => [p.s, p.lo * base, p.hi * base]) };
      }),
      select: sev,
      tip: (s) => [{ text: s === 0 ? 'Clean photo' : `Severity ${s} · ${meta().params[s - 1]}`, h: true },
        ...MODELS.map((m) => {
          const p = D.grid[m][corr][s];
          return { text: `${LABEL[m]}  ${fmt(val(m, s))}${mode === 'abs' ? `  (runs ${fmt(p.lo)}–${fmt(p.hi)})` : '% of clean'}`, color: color(m) };
        })],
      onPick: (s) => { sev = s; update(); },
    }));
    function update() {
      $$('button', tabs).forEach((b) => b.setAttribute('aria-selected', String(b.dataset.corr === corr)));
      $$('#results [data-mode]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mode === mode)));
      $('#rob-sev').value = sev;
      $('#rob-sev-out').textContent = sev === 0 ? 'clean' : `${sev} · ${meta().params[sev - 1]}`;
      const img = $('#rob-img');
      img.src = sev === 0 ? `${D.gallery.dir}/clean.jpg` : `${D.gallery.dir}/${corr}_${sev}.jpg`;
      img.alt = sev === 0 ? `Clean ₹${D.gallery.note} test note` : `₹${D.gallery.note} test note with ${meta().label.toLowerCase()} at severity ${sev}`;
      $('#rob-cap').textContent = sev === 0 ? `₹${D.gallery.note} test note, clean` : `₹${D.gallery.note} test note · ${meta().technical}, severity ${sev} (${meta().params[sev - 1]})`;
      const tb = $('#rob-table tbody');
      tb.replaceChildren();
      for (const m of MODELS) {
        const p = D.grid[m][corr][sev], clean = D.grid[m][corr][0].map50;
        const tr = H('tr', {}, tb);
        const th = H('td', {}, tr); const nm = H('span', { class: 'mname' }, th);
        H('i', { class: 'sw', style: `background:${color(m)}` }, nm); nm.append(LABEL[m]);
        H('td', {}, tr, fmt(p.map50));
        const d = p.map50 - clean;
        H('td', { class: sev === 0 ? '' : d < -0.05 ? 'neg' : 'pos' }, tr, sev === 0 ? '—' : `${d > 0 ? '+' : ''}${fmt(d)}`);
        H('td', {}, tr, `${fmt(p.wrong)}%`);
      }
      redraw();
    }
    update();
  }

  /* ---------- calibration ---------- */
  function reliability(host, width, rel, col) {
    host.replaceChildren();
    const h = Math.round(Math.min(280, Math.max(200, width * 0.78)));
    const svg = S('svg', { width, height: h, role: 'img', 'aria-label': 'Reliability diagram: accuracy against confidence' }, host);
    const m = { t: 10, r: 10, b: 38, l: 50 };
    const x = linear([0, 1], [m.l, width - m.r]), y = linear([0, 1], [h - m.b, m.t]);
    for (const v of [0, 0.5, 1]) {
      S('line', { class: 'grid', x1: m.l, x2: width - m.r, y1: y(v), y2: y(v) }, svg);
      T('text', { class: 'tick', x: m.l - 8, y: y(v), 'text-anchor': 'end', 'dominant-baseline': 'middle' }, svg, v.toFixed(1));
      T('text', { class: 'tick', x: x(v), y: h - m.b + 16, 'text-anchor': 'middle' }, svg, v.toFixed(1));
    }
    T('text', { x: (m.l + width - m.r) / 2, y: h - 4, 'text-anchor': 'middle' }, svg, 'confidence');
    T('text', { x: 10, y: (m.t + h - m.b) / 2, 'text-anchor': 'middle', transform: `rotate(-90 10 ${(m.t + h - m.b) / 2})` }, svg, 'accuracy');
    const tip = tooltip(host);
    const n = rel.bins.length;
    rel.bins.forEach(([cnt, acc, conf], i) => {
      if (!cnt) return;
      const x0 = x(i / n) + 1, bw = x((i + 1) / n) - x(i / n) - 2;
      const bar = S('rect', { x: x0, y: y(acc), width: bw, height: y(0) - y(acc), rx: 2, style: `fill:${col}` }, svg);
      if (conf > acc) S('rect', { class: 'gap', x: x0, y: y(conf), width: bw, height: y(acc) - y(conf) }, svg);
      const show = () => tip.show(x0 + bw / 2, y(Math.max(acc, conf)) - 70, [
        { text: `Confidence ${(i / n).toFixed(2)}–${((i + 1) / n).toFixed(2)}`, h: true },
        { text: `${cnt} detection${cnt === 1 ? '' : 's'}` },
        { text: `Right ${(acc * 100).toFixed(0)}% of the time` },
        { text: `Mean confidence ${(conf * 100).toFixed(0)}%` }]);
      bar.addEventListener('pointerenter', show); bar.addEventListener('pointerdown', show);
      bar.addEventListener('pointerleave', () => tip.hide());
    });
    S('line', { class: 'diag', x1: x(0), y1: y(0), x2: x(1), y2: y(1) }, svg);
  }

  function calibration(D) {
    const conds = [['clean', 'Clean'], ...D.corruptions.map((c) => [c.id, `${c.label}, S5`])];
    let cond = 'gaussian_noise';
    const bar = $('#cal-conds');
    for (const [id, lab] of conds) {
      const b = H('button', { type: 'button', 'aria-pressed': String(id === cond), 'data-cond': id }, bar, lab);
      b.addEventListener('click', () => { cond = id; update(); });
    }
    const grid = $('#cal-grid');
    const draws = MODELS.map((m) => {
      const card = H('article', { class: 'card cal-card' }, grid);
      const head = H('h3', { class: 'mname' }, card);
      H('i', { class: 'sw', style: `background:${color(m)}` }, head); head.append(LABEL[m]);
      const chart = H('div', { class: 'chart' }, card);
      const stats = H('div', { class: 'cal-stats' }, card);
      const redraw = onWidth(chart, (w) => reliability(chart, w, D.reliability[m][cond], color(m)));
      return () => {
        const r = D.reliability[m][cond];
        stats.replaceChildren();
        const a = H('span', {}, stats); const ab = H('b', {}, a, r.ece.toFixed(3)); H('span', { class: 'pm' }, ab, `± ${r.ece_sd.toFixed(3)}`); a.append('ECE, mean of runs');
        const b = H('span', {}, stats); const bb = H('b', {}, b, `${fmt(r.wrong)}%`); H('span', { class: 'pm' }, bb, `± ${fmt(r.wrong_sd)}`); b.append('sure but wrong');
        const c = H('span', {}, stats); H('b', {}, c, r.n.toLocaleString('en-IN')); c.append('detections ≥ 0.3');
        redraw();
      };
    });
    function update() {
      $$('button', bar).forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.cond === cond)));
      draws.forEach((d) => d());
    }
    update();
  }

  /* ---------- deployment readiness ---------- */
  function scores(D, t, w) {
    const sum = w.a + w.c + w.s || 1;
    return D.models.map((m) => {
      const speed = Math.max(0, Math.min(1, 1 - m.latency_ms / t));
      const acc = (w.a / sum) * (m.mpc / 100), cal = (w.c / sum) * (1 - m[w.cal]), spd = (w.s / sum) * speed;
      return { model: m.model, acc, cal, spd, drs: acc + cal + spd };
    });
  }
  function drs(D) {
    const st = { t: D.drs_default.t_rt, a: D.drs_default.w_acc, c: D.drs_default.w_cal, s: D.drs_default.w_speed, cal: 'ece_blur_s5' };
    $('#drs-cal').addEventListener('change', (e) => { st.cal = e.target.value; update(); });
    const presets = { paper: [33.3, 0.4, 0.35, 0.25], still: [200, 0.4, 0.35, 0.25], safety: [33.3, 0.5, 0.5, 0], speed: [33.3, 0.3, 0.2, 0.5] };
    const inputs = { t: $('#drs-t'), a: $('#drs-wa'), c: $('#drs-wc'), s: $('#drs-ws') };
    for (const [k, el] of Object.entries(inputs)) el.addEventListener('input', () => { st[k] = Number(el.value); update(); });
    $$('[data-preset]').forEach((b) => b.addEventListener('click', () => {
      [st.t, st.a, st.c, st.s] = presets[b.dataset.preset];
      st.cal = 'ece_blur_s5';
      update();
    }));

    const bars = $('#drs-bars');
    const redrawBars = onWidth(bars, (width) => {
      bars.replaceChildren();
      const rows = scores(D, st.t, st);
      const bh = 30, gap = 16, h = rows.length * (bh + gap) + 26;
      const svg = S('svg', { width, height: h, role: 'img', 'aria-label': 'Deployment Readiness Score by detector, split into accuracy, calibration and speed' }, bars);
      const left = Math.ceil(measure(svg, MODELS.map((m) => LABEL[m]), '')) + 14;
      const x = linear([0, 1], [left, Math.max(left + 60, width - 54)]);
      for (const v of [0, 0.25, 0.5, 0.75, 1]) {
        S('line', { class: 'grid', x1: x(v), x2: x(v), y1: 0, y2: h - 24 }, svg);
        T('text', { class: 'tick', x: x(v), y: h - 6, 'text-anchor': 'middle' }, svg, v.toFixed(2));
      }
      const tip = tooltip(bars);
      rows.forEach((r, i) => {
        const y0 = i * (bh + gap) + 4;
        T('text', { x: 0, y: y0 + bh / 2, 'dominant-baseline': 'middle', style: 'fill:var(--ink);font-weight:600' }, svg, LABEL[r.model]);
        let acc0 = 0;
        [['acc', 1, 'Accuracy under damage'], ['cal', 0.6, 'Calibration'], ['spd', 0.3, 'Speed']].forEach(([k, op, name]) => {
          const v = r[k];
          if (v <= 0) return;
          const rect = S('rect', { x: x(acc0) + (acc0 ? 1 : 0), y: y0, width: Math.max(0, x(acc0 + v) - x(acc0) - (acc0 ? 1 : 0)), height: bh, rx: 3, style: `fill:${color(r.model)};opacity:${op}` }, svg);
          const show = () => tip.show(x(acc0 + v / 2), y0 - 64, [{ text: LABEL[r.model], h: true }, { text: `${name}: ${v.toFixed(3)}` }, { text: `Total: ${r.drs.toFixed(3)}` }]);
          rect.addEventListener('pointerenter', show); rect.addEventListener('pointerdown', show);
          rect.addEventListener('pointerleave', () => tip.hide());
          acc0 += v;
        });
        T('text', { class: 'val', x: x(r.drs) + 8, y: y0 + bh / 2, 'dominant-baseline': 'middle' }, svg, r.drs.toFixed(3));
      });
    });

    const curve = $('#drs-curve');
    const redrawCurve = onWidth(curve, (width) => {
      const ts = []; for (let t = 5; t <= 300; t += 1) ts.push(t);
      const series = MODELS.map((m) => ({ id: m, color: color(m), dots: false, points: ts.map((t) => [t, scores(D, t, st).find((r) => r.model === m).drs]) }));
      const all = series.flatMap((s) => s.points.map((p) => p[1]));
      const lo = Math.max(0, Math.floor(Math.min(...all) * 10) / 10), hi = Math.min(1, Math.ceil(Math.max(...all) * 10) / 10);
      const ticks = []; for (let v = lo; v <= hi + 1e-9; v += 0.1) ticks.push(+v.toFixed(1));
      const refs = [{ x: st.t, label: `budget ${fmt(st.t)} ms` }];
      lineChart(curve, width, {
        label: 'Deployment Readiness Score against latency budget for YOLOv8n and YOLOv8m',
        height: 240,
        x: { domain: [5, 300], ticks: [[5, '5 ms'], [50, '50'], [100, '100'], [150, '150'], [200, '200'], [250, '250'], [300, '300 ms']], snap: (v) => Math.round(v) },
        y: { domain: [lo, hi], ticks, fmt: (v) => v.toFixed(1) },
        series, refs,
        tip: (t) => [{ text: `Budget ${t} ms`, h: true }, ...scores(D, t, st).map((r) => ({ text: `${LABEL[r.model]}  ${r.drs.toFixed(3)}`, color: color(r.model) }))],
        onPick: (t) => { st.t = t; update(); },
      });
    });

    function update() {
      inputs.t.value = st.t; inputs.a.value = st.a; inputs.c.value = st.c; inputs.s.value = st.s;
      $('#drs-t-out').textContent = `${fmt(st.t)} ms`;
      $('#drs-wa-out').textContent = st.a.toFixed(2);
      $('#drs-wc-out').textContent = st.c.toFixed(2);
      $('#drs-ws-out').textContent = st.s.toFixed(2);
      $$('[data-preset]').forEach((b) => {
        const p = presets[b.dataset.preset];
        b.classList.toggle('on', p[0] === st.t && p[1] === st.a && p[2] === st.c && p[3] === st.s && st.cal === 'ece_blur_s5');
      });
      $('#drs-cal').value = st.cal;
      const rows = scores(D, st.t, st).sort((a, b) => b.drs - a.drs);
      $('#drs-winner').textContent = LABEL[rows[0].model];
      $('#drs-margin').textContent = `by ${(rows[0].drs - rows[1].drs).toFixed(3)}: ${rows[0].drs.toFixed(3)} against ${rows[1].drs.toFixed(3)} for ${LABEL[rows[1].model]}.`;
      redrawBars(); redrawCurve();
    }
    update();
  }

  /* ---------- detail tables ---------- */
  function perclass(D) {
    const t = $('#perclass');
    const thead = H('thead', {}, t), tr = H('tr', {}, thead);
    H('th', {}, tr, 'Note'); H('th', {}, tr, 'Test photos');
    MODELS.forEach((m) => H('th', {}, tr, LABEL[m]));
    const tb = H('tbody', {}, t);
    for (const d of D.denoms) {
      const row = H('tr', {}, tb);
      const th = H('th', {}, row); const nm = H('span', { class: 'mname' }, th);
      H('i', { class: 'sw', style: `background:var(--d${d});border-radius:3px` }, nm); nm.append(`₹${d}`);
      H('td', {}, row, String(D.dataset.test_per_class[d]));
      for (const m of MODELS) {
        const v = D.perclass[m][d];
        const td = H('td', {}, row, fmt(v));
        const bar = H('span', { class: 'apbar' }, td);
        H('span', { style: `width:${Math.max(2, Math.min(100, ((v - 70) / 30) * 100))}%;background:${color(m)}` }, bar);
      }
    }
  }

  function seeds(D) {
    const host = $('#seed-plots');
    const metricsList = [['mpc', 'Mean mAP@0.5 under damage'], ['blur_s5', 'Hand shake, severity 5'], ['occ_s5', 'Fingers in frame, severity 5']];
    const blocks = metricsList.map(([k, title]) => {
      const wrap = H('div', { style: 'display:grid;gap:4px;margin-top:10px' }, host);
      H('div', { style: 'font-size:0.86rem;font-weight:600' }, wrap, title);
      const chart = H('div', { class: 'chart' }, wrap);
      return onWidth(chart, (width) => {
        chart.replaceChildren();
        const rowH = 26, h = MODELS.length * rowH + 26;
        const svg = S('svg', { width, height: h, role: 'img', 'aria-label': `${title} for each training seed` }, chart);
        const left = Math.ceil(measure(svg, MODELS.map((m) => LABEL[m]), '')) + 14;
        const x = linear([40, 100], [left, width - 10]);
        for (const v of [40, 60, 80, 100]) {
          S('line', { class: 'grid', x1: x(v), x2: x(v), y1: 0, y2: h - 22 }, svg);
          T('text', { class: 'tick', x: x(v), y: h - 6, 'text-anchor': 'middle' }, svg, `${v}%`);
        }
        const tip = tooltip(chart);
        MODELS.forEach((m, i) => {
          const yc = i * rowH + rowH / 2 + 2;
          T('text', { x: 0, y: yc, 'dominant-baseline': 'middle' }, svg, LABEL[m]);
          D.seeds.filter((r) => r.model === m).forEach((r) => {
            const c = S('circle', { cx: x(r[k]), cy: yc, r: r.seed === 0 ? 7 : 5.5, style: `fill:${color(m)};opacity:${r.seed === 0 ? 1 : 0.55};stroke:${r.seed === 0 ? 'var(--ink)' : 'var(--card)'};stroke-width:${r.seed === 0 ? 2 : 1.5};cursor:pointer` }, svg);
            const show = () => tip.show(x(r[k]), yc - 56, [{ text: `${LABEL[m]}, seed ${r.seed}`, h: true }, { text: `${fmt(r[k])}%` }]);
            c.addEventListener('pointerenter', show); c.addEventListener('pointerdown', show);
            c.addEventListener('pointerleave', () => tip.hide());
          });
        });
      });
    });
    blocks.forEach((b) => b());
  }

  function tests(D) {
    const t = $('#tests');
    const tr = H('tr', {}, H('thead', {}, t));
    ['Metric', 'YOLOv8n', 'YOLOv8m', 'U', 'p'].forEach((h) => H('th', {}, tr, h));
    const tb = H('tbody', {}, t);
    for (const r of D.tests) {
      const row = H('tr', {}, tb);
      H('th', {}, row, r.metric);
      for (const [mv, sv] of [r.yn, r.ym]) { const td = H('td', {}, row, fmt(mv, r.dec)); H('span', { class: 'pm' }, td, `± ${fmt(sv, r.dec)}`); }
      H('td', {}, row, String(r.U));
      const p = H('td', {}, row, r.p.toFixed(3));
      if (r.p <= D.p_min + 1e-9) p.style.fontWeight = '700';
    }
  }

  function metrics(D, byModel) {
    const rows = [
      ['Clean mAP@0.5 (%)', 'clean_map50', 1, 'high'], ['Clean mAP@[.5:.95] (%)', 'clean_map5095', 1, 'high'],
      ['Mean mAP under damage, mPC (%)', 'mpc', 1, 'high'], ['mPC as share of clean, rPC (%)', 'rpc', 1, 'high'],
      ['Precision at 0.5 confidence (%)', 'precision', 1, 'high'], ['Recall at 0.5 confidence (%)', 'recall', 1, 'high'],
      ['Top answer correct (%)', 'top1', 1, 'high'], ['False detections at 90% recall (%)', 'fpr90', 1, 'low'],
      ['ECE, clean', 'ece_clean', 3, 'low'], ['ECE, hand shake S5', 'ece_blur_s5', 3, 'low'],
      ['ECE, sensor noise S5', 'ece_noise_s5', 3, 'low'], ['Sure but wrong, sensor noise S5 (%)', 'cw_noise_s5', 1, 'low'],
      ['Points lost, hand shake S5', 'blur_drop', 1, 'low'], ['Points lost, fingers S5', 'occ_drop', 1, 'low'],
      ['Latency, median (ms), seed 0', 'latency_ms', 1, 'low'], ['Latency, 90th percentile (ms), seed 0', 'latency_p90', 1, 'low'],
      ['Box jitter over 30 frames (px), seed 0', 'stability_px', 2, 'low'], ['Parameters (M)', 'params_m', 1, null],
    ];
    const t = $('#metrics');
    const tr = H('tr', {}, H('thead', {}, t));
    H('th', {}, tr, 'Metric');
    MODELS.forEach((m) => { const th = H('th', {}, tr); const s = H('span', { class: 'mname' }, th); H('i', { class: 'sw', style: `background:${color(m)}` }, s); s.append(LABEL[m]); });
    const tb = H('tbody', {}, t);
    for (const [name, k, dec, better] of rows) {
      const row = H('tr', {}, tb);
      H('th', {}, row, name);
      const vals = MODELS.map((m) => byModel[m][k]);
      const best = better === 'high' ? Math.max(...vals) : better === 'low' ? Math.min(...vals) : null;
      MODELS.forEach((m, i) => {
        const td = H('td', {}, row, fmt(vals[i], dec));
        const sdv = byModel[m][`${k}_sd`];
        if (sdv != null) H('span', { class: 'pm' }, td, `± ${fmt(sdv, dec)}`);
        if (best != null && vals[i] === best) td.style.fontWeight = '700';
      });
    }
  }
})();
