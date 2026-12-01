/* Live demo: talks to the Python server's /api endpoints. Hidden with a how-to when no server answers. */
(() => {
  const { MODELS, LABEL, KIND, color, H, fmt, onWidth, lineChart } = window.NC;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const DENOMS = ['10', '20', '50', '100', '200', '500', '2000'];
  const WORDS = { 10: 'Ten', 20: 'Twenty', 50: 'Fifty', 100: 'One hundred', 200: 'Two hundred', 500: 'Five hundred', 2000: 'Two thousand' };
  const PARAMS = {
    gaussian_noise: ['σ 0.05', 'σ 0.10', 'σ 0.15', 'σ 0.20', 'σ 0.25'],
    motion_blur: ['5 px blur', '10 px blur', '15 px blur', '20 px blur', '25 px blur'],
    brightness: ['90% light', '80% light', '70% light', '60% light', '50% light'],
    occlusion: ['1 patch × 5%', '2 patches × 8%', '3 patches × 11%', '4 patches × 14%', '5 patches × 17%'],
  };
  const NAMES = { none: 'No damage', gaussian_noise: 'Sensor noise', motion_blur: 'Hand shake', brightness: 'Dim light', occlusion: 'Fingers in frame' };

  const st = {
    active: null,          // {kind: 'sample', sample, truth} | {kind: 'file', file, from}
    corruption: 'none', severity: 3, threshold: 0.5, split: 50,
    last: null, sweep: null, lastSpoken: '',
    stream: null, autoTimer: 0, busy: false,
  };
  let inflight = null, debounce = 0;

  const SPEAK_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 9v6h4l5 4V5L8 9H4zm12.5 3a4.5 4.5 0 0 0-2.5-4v8a4.5 4.5 0 0 0 2.5-4zM14 3.2v2.1a7 7 0 0 1 0 13.4v2.1a9 9 0 0 0 0-17.6z"/></svg>';

  /* ---------- start ---------- */
  (async function boot() {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 4000);
    try {
      const r = await fetch('/api/health', { signal: ctl.signal });
      if (!r.ok) throw new Error();
      clearTimeout(timer);
      await loadSamples();
    } catch {
      $('#demo-offline').hidden = false;
      $('#demo-live').hidden = true;
      $('#sweep-card').hidden = true;
    }
  })();

  async function loadSamples() {
    const samples = await (await fetch('/api/samples')).json();
    const box = $('#samples');
    samples.forEach((s, i) => {
      const b = H('button', { type: 'button', 'aria-pressed': 'false', 'aria-label': `Test note, ₹${s.label}`, 'data-file': s.file }, box);
      H('img', { src: s.url, alt: '', loading: 'lazy' }, b);
      const cap = H('span', {}, b);
      H('i', { class: 'denom-dot', style: `background:var(--d${s.label})` }, cap);
      cap.append(`₹${s.label}`);
      b.addEventListener('click', () => chooseSample(s));
      if (i === 4) chooseSample(s);  // a ₹50 note, YOLOv8m's weakest denomination
    });
  }

  /* ---------- source ---------- */
  function setActive(a) {
    st.active = a;
    st.sweep = null;
    renderSweep();
    $$('#samples button').forEach((b) => b.setAttribute('aria-pressed', String(a.kind === 'sample' && b.dataset.file === a.sample)));
    $('#truth-line').hidden = !a.truth;
    $('#truth-val').textContent = a.truth ? `₹${a.truth}` : '';
    updateSweepButton();
    run();
  }
  const chooseSample = (s) => setActive({ kind: 'sample', sample: s.file, truth: s.label });
  function chooseFile(file, from = 'upload') {
    if (!file || (file.type && !file.type.startsWith('image/'))) return showError("That file isn't an image. Choose a JPEG or PNG photo of a note.");
    if (file.size > 15 * 1024 * 1024) return showError('That photo is larger than 15 MB. Try a smaller one.');
    setActive({ kind: 'file', file, from, truth: null });
  }

  $$('.viewer [role="tab"]').forEach((tab) => tab.addEventListener('click', () => {
    $$('.viewer [role="tab"]').forEach((t) => {
      const on = t === tab;
      t.setAttribute('aria-selected', String(on));
      $(`#${t.getAttribute('aria-controls')}`).hidden = !on;
    });
    if (tab.id !== 'tab-camera') stopCamera();
    else if (!st.stream) showEmpty('Start the camera, then hold a note flat so it fills most of the frame.');
  }));

  const drop = $('#drop');
  $('#upload').addEventListener('change', (e) => chooseFile(e.target.files[0]));
  drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('over'); chooseFile(e.dataTransfer.files[0]); });

  /* ---------- camera ---------- */
  const cam = $('#cam');
  $('#cam-start').addEventListener('click', async () => {
    if (st.stream) return stopCamera();
    if (!navigator.mediaDevices?.getUserMedia) return camMsg('This browser cannot use a camera here. Open the page on localhost or over HTTPS.');
    try {
      st.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 } }, audio: false });
      cam.srcObject = st.stream;
      await cam.play();
      cam.hidden = false;
      $('#stage-frame').hidden = true; $('#stage-empty').hidden = true; $('#split-control').hidden = true;
      $('#cam-start').textContent = 'Stop camera';
      $('#cam-snap').disabled = false; $('#cam-auto').disabled = false;
      camMsg('Hold the note flat and press Capture. The small picture shows what the models read.');
    } catch (e) {
      camMsg(e.name === 'NotAllowedError' ? 'Camera permission was refused. Allow it in the browser address bar and try again.' : 'No camera could be started on this device.');
      st.stream = null;
    }
  });
  $('#cam-snap').addEventListener('click', snap);
  $('#cam-auto').addEventListener('change', (e) => {
    clearInterval(st.autoTimer);
    if (e.target.checked) { st.autoTimer = setInterval(() => { if (!st.busy) snap(); }, 3000); snap(); }
  });
  function snap() {
    if (!st.stream || !cam.videoWidth) return;
    const c = document.createElement('canvas');
    c.width = cam.videoWidth; c.height = cam.videoHeight;
    c.getContext('2d').drawImage(cam, 0, 0);
    c.toBlob((blob) => blob && chooseFile(new File([blob], 'camera.jpg', { type: 'image/jpeg' }), 'camera'), 'image/jpeg', 0.9);
  }
  function stopCamera() {
    clearInterval(st.autoTimer);
    $('#cam-auto').checked = false;
    if (st.stream) st.stream.getTracks().forEach((t) => t.stop());
    st.stream = null;
    cam.hidden = true; cam.srcObject = null;
    $('#cam-start').textContent = 'Start camera';
    $('#cam-snap').disabled = true; $('#cam-auto').disabled = true;
    $('#cam-thumb')?.remove();
    if (st.last) $('#stage-frame').hidden = false;
  }
  const camMsg = (t) => { $('#cam-msg').textContent = t; };

  /* ---------- controls ---------- */
  $$('#damage button').forEach((b) => b.addEventListener('click', () => {
    st.corruption = b.dataset.corr;
    $$('#damage button').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
    syncControls();
    updateSweepButton();
    run();
  }));
  $('#severity').addEventListener('input', (e) => {
    st.severity = Number(e.target.value);
    syncControls();
    clearTimeout(debounce); debounce = setTimeout(run, 120);
  });
  $('#threshold').addEventListener('input', (e) => {
    st.threshold = Number(e.target.value);
    syncControls();
    if (st.last) renderAnswers(false);
    renderSweep();
  });
  $('#show-boxes').addEventListener('change', drawBoxes);
  $('#auto-speak').addEventListener('change', () => { st.lastSpoken = ''; if (st.last) maybeSpeak(); });
  $('#voice-model').addEventListener('change', () => { st.lastSpoken = ''; if (st.last) maybeSpeak(); });
  function syncControls() {
    $('#severity').disabled = st.corruption === 'none';
    $('#sev-out').textContent = st.corruption === 'none' ? 'off' : `${st.severity} · ${PARAMS[st.corruption][st.severity - 1]}`;
    $('#thr-out').textContent = `${Math.round(st.threshold * 100)}%`;
  }
  syncControls();

  /* ---------- compare slider ---------- */
  const frame = $('#stage-frame');
  function setSplit(p) {
    st.split = Math.max(0, Math.min(100, p));
    $('#img-dmg').style.clipPath = `inset(0 0 0 ${st.split}%)`;
    $('#split-line').style.left = `${st.split}%`;
    $('#split').value = st.split;
  }
  $('#split').addEventListener('input', (e) => setSplit(Number(e.target.value)));
  let dragging = false;
  const fromEvent = (e) => { const r = frame.getBoundingClientRect(); setSplit(((e.clientX - r.left) / r.width) * 100); };
  frame.addEventListener('pointerdown', (e) => {
    if ($('#stage').classList.contains('no-split')) return;
    dragging = true; frame.setPointerCapture(e.pointerId); fromEvent(e);
  });
  frame.addEventListener('pointermove', (e) => { if (dragging) fromEvent(e); });
  frame.addEventListener('pointerup', () => { dragging = false; });
  setSplit(50);

  /* ---------- request ---------- */
  function form() {
    const f = new FormData();
    if (!st.active) return null;
    if (st.active.kind === 'sample') f.append('sample', st.active.sample);
    else f.append('image', st.active.file, st.active.file.name || 'photo.jpg');
    return f;
  }
  async function run() {
    const f = form();
    if (!f) return;
    f.append('corruption', st.corruption);
    f.append('severity', st.corruption === 'none' ? 0 : st.severity);
    if (inflight) inflight.abort();
    inflight = new AbortController();
    st.busy = true;
    $('#busy').hidden = false;
    $('#error').hidden = true;
    if (!st.last) $('#cards').replaceChildren(...MODELS.map(() => H('div', { class: 'skeleton' })));
    try {
      const res = await fetch('/api/predict', { method: 'POST', body: f, signal: inflight.signal });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'The server could not read that photo.');
      st.last = data;
      renderStage();
      renderAnswers(true);
    } catch (e) {
      if (e.name === 'AbortError') return;
      showError(e.message === 'Failed to fetch' ? 'The demo server stopped answering. Start it again and reload this page.' : e.message);
    } finally {
      st.busy = false;
      $('#busy').hidden = true;
    }
  }
  function showError(msg) {
    const e = $('#error'); e.textContent = msg; e.hidden = false;
    if (!st.last) $('#cards').replaceChildren();
  }
  function showEmpty(msg) {
    if (st.stream) return;
    $('#stage-empty').textContent = msg;
    $('#stage-empty').hidden = !!st.last;
  }

  /* ---------- render ---------- */
  function renderStage() {
    const d = st.last;
    const damaged = d.corruption !== 'none' && d.severity > 0;
    $('#img-orig').src = d.original;
    $('#img-orig').alt = 'The photo before damage';
    $('#img-dmg').src = d.image;
    $('#img-dmg').alt = damaged ? `The photo with ${NAMES[d.corruption].toLowerCase()}, severity ${d.severity}` : '';
    $('#stage').classList.toggle('no-split', !damaged);
    $('#split-control').hidden = !damaged || !!st.stream;
    $('#stage-empty').hidden = true;
    if (st.stream) {
      let th = $('#cam-thumb');
      if (!th) th = H('img', { id: 'cam-thumb', alt: 'What the models read', style: 'position:absolute;left:10px;bottom:10px;width:30%;max-width:180px;border-radius:6px;border:2px solid #fff;box-shadow:0 2px 10px rgb(0 0 0 / .35)' }, $('#stage'));
      th.src = d.image;
    } else {
      frame.hidden = false;
    }
    drawBoxes();
  }
  function drawBoxes() {
    const svg = $('#boxes');
    svg.replaceChildren();
    if (!st.last || !$('#show-boxes').checked) return;
    for (const r of st.last.results) {
      if (!r.box) continue;
      const [x1, y1, x2, y2] = r.box;
      const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      rect.setAttribute('x', x1); rect.setAttribute('y', y1);
      rect.setAttribute('width', Math.max(0, x2 - x1)); rect.setAttribute('height', Math.max(0, y2 - y1));
      rect.style.stroke = color(r.model);
      svg.append(rect);
    }
  }

  function verdict(r) {
    const truth = st.last?.truth ?? st.active?.truth ?? null;
    const speaks = r.denomination && r.confidence >= st.threshold;
    const right = truth == null || !r.denomination ? null : r.denomination === truth;
    if (!r.denomination) return { cls: 'warn', chip: 'Finds no note', say: 'No note found. Please retake the photo.', state: 'retake' };
    if (!speaks) {
      const chip = right == null ? 'Asks for a retake' : right ? 'Right, but asks for a retake' : 'Wrong, but asks for a retake';
      return { cls: 'warn', chip, say: 'Not sure. Please retake the photo.', state: 'retake', right };
    }
    const say = `${WORDS[r.denomination]} rupees.`;
    if (right == null) return { cls: 'neutral', chip: `Says ₹${r.denomination}`, say, state: 'speaks' };
    return right ? { cls: 'ok', chip: 'Correct', say, state: 'ok', right } : { cls: 'bad', chip: 'Wrong, and confident', say, state: 'bad', right };
  }

  function renderAnswers(fresh) {
    const d = st.last;
    const truth = d.truth;
    const cards = $('#cards');
    cards.replaceChildren();
    for (const r of d.results) {
      const v = verdict(r);
      const a = H('article', { class: 'answer', style: `--mc:${color(r.model)}` }, cards);
      const head = H('div', { class: 'answer-head' }, a);
      const nm = H('span', { class: 'answer-name' }, head, r.label);
      H('small', {}, nm, KIND[r.model]);
      H('span', { class: 'answer-ms', title: 'Time on this computer' }, head, `${fmt(r.ms, 0)} ms`);
      const main = H('div', { class: 'answer-main' }, a);
      H('span', { class: `answer-denom${v.state === 'retake' ? ' retake' : ''}` }, main, v.state === 'retake' ? 'Retake' : `₹${r.denomination}`);
      H('span', { class: `chip ${v.cls}` }, main, v.chip);
      const says = H('div', { class: 'says' }, a);
      const q = H('span', {}, says, 'Would say ');
      H('q', {}, q, v.say);
      const btn = H('button', { class: 'speak', type: 'button', 'aria-label': `Read ${r.label}'s answer aloud` }, says);
      btn.innerHTML = SPEAK_ICON;
      btn.addEventListener('click', () => speak(v.say));
      const meter = H('div', { class: 'meter' }, a);
      const bar = H('div', { class: 'meter-bar' }, meter);
      H('span', { style: `width:${(r.confidence * 100).toFixed(1)}%` }, bar);
      H('i', { style: `left:${st.threshold * 100}%`, title: 'Confidence needed to speak' }, bar);
      const txt = H('div', { class: 'meter-txt' }, meter);
      H('span', {}, txt, r.denomination ? `Confidence in ₹${r.denomination}` : 'Confidence');
      H('span', {}, txt, `${fmt(r.confidence * 100, 0)}% · needs ${Math.round(st.threshold * 100)}%`);
      const det = H('details', { class: 'more' }, a);
      det.open = window.innerWidth > 640;
      H('summary', {}, det, 'Score for every denomination');
      const grid = H('div', { class: 'classes' }, det);
      const top = Math.max(...r.scores);
      DENOMS.forEach((dn, i) => {
        const lab = H('span', { class: `lab${truth === dn ? ' true' : ''}` }, grid);
        H('i', { style: `background:var(--d${dn})` }, lab);
        lab.append(`₹${dn}${truth === dn ? ' ✓' : ''}`);
        const tr = H('span', { class: 'track' }, grid);
        H('span', { style: `width:${(r.scores[i] * 100).toFixed(1)}%;background:var(--d${dn})` }, tr);
        H('span', { class: `val${r.scores[i] === top && top > 0 ? ' top' : ''}` }, grid, r.scores[i] >= 0.01 ? `${Math.round(r.scores[i] * 100)}%` : '–');
      });
    }
    renderConsensus();
    maybeSpeak();
  }

  function renderConsensus() {
    const d = st.last;
    const c = $('#consensus');
    c.replaceChildren();
    const tops = d.results.map((r) => r.denomination);
    const vs = d.results.map(verdict);
    const head = H('span', {}, c);
    if (tops.every((t) => t && t === tops[0])) { head.append('Both models say '); H('b', {}, head, `₹${tops[0]}`); }
    else {
      head.append('Split decision: ');
      d.results.forEach((r, i) => { if (i) head.append(' · '); head.append(`${r.label} `); H('b', {}, head, r.denomination ? `₹${r.denomination}` : 'nothing'); });
    }
    const bad = vs.filter((v) => v.state === 'bad').length;
    const retake = vs.filter((v) => v.state === 'retake').length;
    if (d.truth) H('span', { class: 'chip neutral' }, c, `True note ₹${d.truth}`);
    if (bad) H('span', { class: 'chip bad' }, c, `${bad} confidently wrong`);
    if (retake) H('span', { class: 'chip warn' }, c, `${retake} would ask for a retake`);
    if (d.corruption !== 'none' && d.severity > 0) H('span', { class: 'muted' }, c, `${NAMES[d.corruption]}, severity ${d.severity}`);
  }

  /* ---------- speech ---------- */
  function speak(text) {
    if (!('speechSynthesis' in window)) return window.ncToast?.('This browser cannot read aloud.');
    speechSynthesis.cancel();
    speechSynthesis.speak(new SpeechSynthesisUtterance(text));
  }
  function maybeSpeak() {
    if (!$('#auto-speak').checked || !st.last) return;
    const r = st.last.results.find((x) => x.model === $('#voice-model').value);
    if (!r) return;
    const say = verdict(r).say;
    if (say !== st.lastSpoken) { st.lastSpoken = say; speak(say); }
  }

  /* ---------- sweep ---------- */
  function updateSweepButton() {
    const b = $('#sweep-btn');
    b.disabled = st.corruption === 'none' || !st.active;
    b.textContent = st.corruption === 'none' ? 'Choose a damage type to sweep' : `Sweep ${NAMES[st.corruption].toLowerCase()} from clean to S5`;
  }
  $('#sweep-btn').addEventListener('click', async () => {
    const f = form();
    if (!f || st.corruption === 'none') return;
    f.append('corruption', st.corruption);
    const b = $('#sweep-btn');
    b.disabled = true; b.textContent = 'Sweeping…';
    $('#filmstrip').replaceChildren(...[0, 1, 2, 3, 4, 5].map(() => H('div', { class: 'skeleton', style: 'height:110px' })));
    try {
      const res = await fetch('/api/sweep', { method: 'POST', body: f });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || 'The sweep failed.');
      st.sweep = data;
      renderSweep();
    } catch (e) {
      $('#filmstrip').replaceChildren();
      showError(e.message === 'Failed to fetch' ? 'The demo server stopped answering during the sweep.' : e.message);
    } finally {
      updateSweepButton();
    }
  });

  let redrawSweep = null;
  function renderSweep() {
    const strip = $('#filmstrip'), chart = $('#sweep-chart');
    if (!st.sweep) { strip.replaceChildren(); chart.replaceChildren(); $('#sweep-legend').hidden = true; return; }
    const d = st.sweep;
    const vOf = (r) => {
      if (!r.denomination || r.confidence < st.threshold) return 'retake';
      if (!d.truth) return 'ok';
      return r.denomination === d.truth ? 'ok' : 'bad';
    };
    strip.replaceChildren();
    for (const fr of d.frames) {
      const f = H('figure', { class: 'frame', style: 'margin:0' }, strip);
      H('img', { src: fr.thumb, alt: fr.severity ? `Severity ${fr.severity}` : 'Clean' }, f);
      const lab = H('div', { class: 'frame-lab' }, f);
      H('span', {}, lab, fr.severity ? `S${fr.severity}` : 'Clean');
      H('span', {}, lab, fr.severity ? PARAMS[d.corruption][fr.severity - 1].replace(' blur', '').replace(' light', '') : '');
      const dots = H('div', { class: 'frame-dots' }, f);
      for (const r of fr.results) {
        const v = vOf(r);
        H('i', { class: v, style: `--mc:${color(r.model)}`, title: `${LABEL[r.model]}: ${r.denomination ? `₹${r.denomination} at ${Math.round(r.confidence * 100)}%` : 'no note'}${v === 'retake' ? ', asks for a retake' : v === 'bad' ? ', wrong' : ''}` }, dots);
      }
    }
    $('#sweep-legend').hidden = false;
    redrawSweep = redrawSweep || onWidth(chart, (w) => drawSweep(w));
    redrawSweep();
  }
  function drawSweep(width) {
    const d = st.sweep;
    if (!d) return;
    lineChart($('#sweep-chart'), width, {
      label: `Confidence of each detector's top answer as ${NAMES[d.corruption].toLowerCase()} gets worse`,
      height: 230,
      x: { domain: [0, 5], ticks: [[0, 'Clean'], [1, 'S1'], [2, 'S2'], [3, 'S3'], [4, 'S4'], [5, 'S5']], snap: (v) => Math.round(v) },
      y: { domain: [0, 100], ticks: [0, 25, 50, 75, 100], fmt: (v) => `${v}%` },
      refs: [{ y: st.threshold * 100, label: 'speaks above this line' }],
      series: MODELS.map((m) => ({
        id: m, color: color(m),
        points: d.frames.map((fr) => {
          const r = fr.results.find((x) => x.model === m);
          return [fr.severity, r.confidence * 100, { wrong: d.truth && r.denomination !== d.truth }];
        }),
      })),
      tip: (s) => {
        const fr = d.frames[s];
        return [{ text: s ? `Severity ${s} · ${PARAMS[d.corruption][s - 1]}` : 'Clean', h: true },
          ...fr.results.map((r) => ({
            color: color(r.model),
            text: `${LABEL[r.model]}  ${r.denomination ? `₹${r.denomination}` : '—'} at ${Math.round(r.confidence * 100)}%${d.truth && r.denomination !== d.truth ? '  ✗ wrong' : ''}`,
          }))];
      },
    });
  }
})();
