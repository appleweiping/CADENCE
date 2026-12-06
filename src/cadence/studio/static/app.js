(() => {
  // Tab switching
  const tabs = document.querySelectorAll('.tab-btn');
  const panels = {
    live: document.getElementById('panel-live'),
    replay: document.getElementById('panel-replay'),
    hypergraph: document.getElementById('panel-hypergraph'),
    takeover: document.getElementById('panel-takeover'),
  };

  tabs.forEach((btn) => {
    btn.addEventListener('click', () => {
      tabs.forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const target = btn.dataset.tab;
      Object.entries(panels).forEach(([k, el]) => {
        el.classList.toggle('hidden', k !== target);
      });
      if (target === 'replay') renderComparativeReplay();
      if (target === 'hypergraph') renderHypergraph('human');
      if (target === 'takeover') renderTakeoverScenario(coexecIdx);
    });
  });

  // =========================================================================
  // 1. Live Behavioral Sandbox
  // =========================================================================
  const stage = document.getElementById('sandbox-area');
  const liveCanvas = document.getElementById('live-canvas');
  const liveCtx = liveCanvas.getContext('2d');
  const bridgeCanvas = document.getElementById('live-bridge-canvas');
  const bridgeCtx = bridgeCanvas.getContext('2d');

  let liveEvents = [];
  let t0 = performance.now();
  const activeKeys = new Map();

  function recordEvent(type, extra = {}) {
    const now = performance.now() - t0;
    liveEvents.push({ type, t_session_ms: Math.max(0, now), ...extra });
    if (liveEvents.length > 500) liveEvents.shift();
    document.getElementById('live-event-counter').textContent = `${liveEvents.length} events captured`;
    updateLiveDiagnostics();
  }

  stage.addEventListener('pointermove', (e) => {
    const r = stage.getBoundingClientRect();
    recordEvent('pointermove', { x: e.clientX - r.left, y: e.clientY - r.top });
  });
  stage.addEventListener('pointerdown', (e) => {
    const r = stage.getBoundingClientRect();
    recordEvent('pointerdown', { x: e.clientX - r.left, y: e.clientY - r.top });
  });
  stage.addEventListener('pointerup', (e) => {
    const r = stage.getBoundingClientRect();
    recordEvent('pointerup', { x: e.clientX - r.left, y: e.clientY - r.top });
  });
  stage.addEventListener('keydown', (e) => {
    const overlap = activeKeys.size > 0;
    activeKeys.set(e.code || e.key, performance.now());
    recordEvent('keydown', { key_class: e.key === 'Backspace' ? 'correction' : 'printable_char', overlap });
  });
  stage.addEventListener('keyup', (e) => {
    const downT = activeKeys.get(e.code || e.key);
    activeKeys.delete(e.code || e.key);
    recordEvent('keyup', { hold_ms: downT ? performance.now() - downT : 75 });
  });

  function updateLiveDiagnostics() {
    liveCtx.fillStyle = '#ffffff';
    liveCtx.fillRect(0, 0, liveCanvas.width, liveCanvas.height);

    const pts = liveEvents.filter((e) => typeof e.x === 'number');
    let teleports = 0;
    let commits = 0;
    let pathLen = 0;

    if (pts.length > 1) {
      for (let i = 1; i < pts.length; i++) {
        const x0 = (pts[i - 1].x / stage.clientWidth) * liveCanvas.width;
        const y0 = Math.min(liveCanvas.height - 8, (pts[i - 1].y / stage.clientHeight) * liveCanvas.height);
        const x1 = (pts[i].x / stage.clientWidth) * liveCanvas.width;
        const y1 = Math.min(liveCanvas.height - 8, (pts[i].y / stage.clientHeight) * liveCanvas.height);
        const d = Math.hypot(x1 - x0, y1 - y0);
        pathLen += d;
        const isJump = pts[i].type === 'pointerdown' && d > 55 && pts[i - 1].type !== 'pointermove';
        liveCtx.beginPath();
        liveCtx.moveTo(x0, y0);
        liveCtx.lineTo(x1, y1);
        liveCtx.strokeStyle = isJump ? '#be123c' : '#0f766e';
        liveCtx.lineWidth = isJump ? 2.2 : 1.6;
        if (isJump) liveCtx.setLineDash([5, 4]);
        else liveCtx.setLineDash([]);
        liveCtx.stroke();
        if (pts[i].type === 'pointerdown') {
          commits++;
          if (isJump || pts[i].syntheticTeleport) teleports++;
          liveCtx.setLineDash([]);
          liveCtx.beginPath();
          liveCtx.arc(x1, y1, 4.5, 0, Math.PI * 2);
          liveCtx.fillStyle = isJump || pts[i].syntheticTeleport ? '#be123c' : '#1d4ed8';
          liveCtx.fill();
        }
      }
    }

    const kds = liveEvents.filter((e) => e.type === 'keydown');
    const rollCount = kds.filter((e) => e.overlap).length;
    const rolloverPct = kds.length > 0 ? (100 * rollCount) / kds.length : 18.0;

    const syntheticFlags = liveEvents.filter((e) => e.modeTag);
    const lastMode = syntheticFlags.length ? syntheticFlags[syntheticFlags.length - 1].modeTag : 'human';

    let pAgent = 0.09;
    let fitts = 0.86;
    let bGap = 0.17;
    let motifs = ['TRI_S_V_C (Seek→Verify→Commit)', 'HYP_VERIFIED_ELAB', 'TRI_C_C_ROLL'];

    if (lastMode === 'vanilla') {
      pAgent = 0.986;
      fitts = 0.03;
      bGap = 2.84;
      motifs = ['TRI_P_TELE_P (Stall→Teleport→Stall)', 'HYP_TELE_MONOCULTURE', 'TRI_C_P_C'];
    } else if (lastMode === 'darkagent') {
      pAgent = 0.958;
      fitts = 0.79;
      bGap = 1.92;
      motifs = ['TRI_S_C_P (Piecewise Spline Reset)', 'CROSS_BOUNDARY_JUMP', 'TRI_P_S_P'];
    } else if (liveEvents.length > 6) {
      const teleRatio = commits > 0 ? teleports / commits : 0;
      pAgent = Math.min(0.95, Math.max(0.03, 0.14 + 0.65 * teleRatio - 0.004 * rolloverPct));
      fitts = Math.min(0.94, 0.68 + Math.min(0.24, pathLen / 2500));
      bGap = 0.14 + 0.9 * teleRatio;
    }

    document.getElementById('m-p-agent').textContent = pAgent.toFixed(3);
    document.getElementById('m-p-agent').style.color = pAgent >= 0.5 ? '#be123c' : '#0f766e';
    document.getElementById('m-fitts').textContent = fitts.toFixed(2);
    document.getElementById('m-rollover').textContent = `${rolloverPct.toFixed(1)}%`;
    document.getElementById('m-bridge-gap').textContent = bGap.toFixed(2);

    const chipWrap = document.getElementById('live-motif-chips');
    chipWrap.innerHTML = '';
    motifs.forEach((m) => {
      const sp = document.createElement('span');
      sp.className = 'motif-chip';
      sp.textContent = m;
      chipWrap.appendChild(sp);
    });

    drawBridgeResidualCurve(bridgeCtx, bridgeCanvas.width, bridgeCanvas.height, lastMode);
  }

  function drawBridgeResidualCurve(ctx, w, h, mode) {
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = '#cbd5e1';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(28, h - 24);
    ctx.lineTo(w - 14, h - 24);
    ctx.stroke();
    ctx.setLineDash([]);

    // 95% Human Wiener Bridge Envelope sqrt(u(1-u))
    ctx.beginPath();
    for (let k = 0; k <= 60; k++) {
      const u = k / 60;
      const env = Math.sqrt(u * (1 - u)) * (h - 54) * 1.45;
      const x = 28 + u * (w - 44);
      const y = h - 24 - env;
      if (k === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = '#94a3b8';
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // Empirical residual norm ||z(u)||
    ctx.beginPath();
    for (let k = 0; k <= 60; k++) {
      const u = k / 60;
      let val = Math.sqrt(u * (1 - u)) * 0.82 + 0.06 * Math.sin(u * 17);
      if (mode === 'vanilla') {
        val = (k % 15 === 0 && k > 0 && k < 60) ? 0.92 : 0.08;
      } else if (mode === 'darkagent') {
        val = (k === 20 || k === 40) ? 0.88 : Math.sqrt(u * (1 - u)) * 0.52;
      }
      const x = 28 + u * (w - 44);
      const y = h - 24 - Math.max(0, Math.min(1, val)) * (h - 42);
      if (k === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = mode === 'human' ? '#0f766e' : '#be123c';
    ctx.lineWidth = 2.2;
    ctx.stroke();
  }

  document.getElementById('btn-sim-vanilla').addEventListener('click', () => {
    liveEvents = [];
    t0 = performance.now();
    const targets = [[90, 48], [380, 48], [120, 118], [410, 118], [95, 172]];
    targets.forEach(([x, y], idx) => {
      liveEvents.push({ type: 'pointerdown', x, y, t_session_ms: idx * 1450, syntheticTeleport: true, modeTag: 'vanilla' });
      liveEvents.push({ type: 'pointerup', x, y, t_session_ms: idx * 1450 + 2 });
    });
    document.getElementById('sb-name').value = 'AutoAgent_Opus_5_5';
    document.getElementById('sb-note').value = 'Programmatic DOM fill';
    document.getElementById('live-event-counter').textContent = `${liveEvents.length} events (Vanilla CUA)`;
    updateLiveDiagnostics();
  });

  document.getElementById('btn-sim-darkagent').addEventListener('click', () => {
    liveEvents = [];
    t0 = performance.now();
    const waypoints = [[60, 40], [360, 52], [140, 120], [420, 122], [110, 174]];
    let clock = 0;
    for (let wIdx = 1; wIdx < waypoints.length; wIdx++) {
      clock += 1650; // Uncoupled LLM planning stall before smooth spline!
      const [x0, y0] = waypoints[wIdx - 1];
      const [x1, y1] = waypoints[wIdx];
      for (let s = 1; s <= 12; s++) {
        const u = s / 12;
        const mj = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5;
        clock += 18;
        liveEvents.push({
          type: 'pointermove',
          x: x0 + mj * (x1 - x0),
          y: y0 + mj * (y1 - y0) + Math.sin(u * Math.PI) * 14,
          t_session_ms: clock,
          modeTag: 'darkagent',
        });
      }
      liveEvents.push({ type: 'pointerdown', x: x1, y: y1, t_session_ms: clock + 5, modeTag: 'darkagent' });
    }
    document.getElementById('sb-name').value = 'Behavium_Mimic_v2';
    document.getElementById('sb-note').value = 'Piecewise B-Spline + KeyboardGen';
    document.getElementById('live-event-counter').textContent = `${liveEvents.length} events (DarkAgent Mimic)`;
    updateLiveDiagnostics();
  });

  document.getElementById('btn-reset-live').addEventListener('click', () => {
    liveEvents = [];
    t0 = performance.now();
    document.getElementById('sb-name').value = '';
    document.getElementById('sb-note').value = '';
    document.getElementById('live-event-counter').textContent = '0 events captured';
    updateLiveDiagnostics();
  });

  document.getElementById('btn-confirm-human').addEventListener('click', () => {
    recordEvent('click', { x: 110, y: 172 });
  });

  // =========================================================================
  // 2. Side-by-Side Comparative Replay
  // =========================================================================
  function renderComparativeReplay() {
    const configs = [
      { id: 'rep-human', mode: 'human', color: '#0f766e' },
      { id: 'rep-vanilla', mode: 'vanilla', color: '#1d4ed8' },
      { id: 'rep-dark', mode: 'dark', color: '#be123c' },
    ];
    configs.forEach(({ id, mode, color }) => {
      const c = document.getElementById(id);
      const ctx = c.getContext('2d');
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, c.width, c.height);

      // Draw UI target boxes on pure white canvas
      const boxes = [[24, 24, 130, 32], [210, 28, 140, 32], [45, 98, 280, 34], [60, 162, 150, 34]];
      ctx.strokeStyle = '#cbd5e1';
      ctx.lineWidth = 1.2;
      boxes.forEach(([bx, by, bw, bh]) => ctx.strokeRect(bx, by, bw, bh));

      const centers = boxes.map(([bx, by, bw, bh]) => [bx + bw * 0.5, by + bh * 0.5]);
      ctx.lineWidth = 2.0;
      for (let i = 1; i < centers.length; i++) {
        const [x0, y0] = centers[i - 1];
        const [x1, y1] = centers[i];
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        if (mode === 'vanilla') {
          ctx.setLineDash([5, 4]);
          ctx.strokeStyle = '#be123c';
          ctx.lineTo(x1, y1);
          ctx.stroke();
        } else if (mode === 'human') {
          ctx.setLineDash([]);
          ctx.strokeStyle = color;
          ctx.bezierCurveTo(x0 + 35, y0 - 18, x1 - 22, y1 + 16, x1 + 4, y1 - 3);
          ctx.lineTo(x1, y1);
          ctx.stroke();
        } else {
          ctx.setLineDash([]);
          ctx.strokeStyle = '#b45309';
          ctx.quadraticCurveTo((x0 + x1) / 2, (y0 + y1) / 2 - 22, x1, y1);
          ctx.stroke();
          // Mark phase-reset discontinuity ring at boundary!
          ctx.beginPath();
          ctx.arc(x0, y0, 8, 0, Math.PI * 2);
          ctx.strokeStyle = '#be123c';
          ctx.stroke();
        }
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.arc(x1, y1, 4.5, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
      }
    });
  }
  document.getElementById('btn-play-comparison').addEventListener('click', renderComparativeReplay);

  // =========================================================================
  // 3. Recursive Motif Hypergraph SVG
  // =========================================================================
  function renderHypergraph(kind) {
    const svg = document.getElementById('hg-svg');
    const isHuman = kind === 'human';
    const rootTitle = isHuman
      ? 'Episode Hyperedge H_0: Bounded-Rationality Human Session (Entropy H = 0.74)'
      : 'Episode Hyperedge H_0: Homogenized Frontier Agent Loop (Entropy H = 0.31)';
    const clauses = isHuman
      ? [
          { label: 'Clause C_1: verified_commit', color: '#0f766e', leaves: ['Seek (Ballistic)', 'Verify (Hover)', 'Commit (Dwell)'] },
          { label: 'Clause C_2: repair_cycle', color: '#6d28d9', leaves: ['KeyRollover', 'EditBacktrack', 'KeyFlow'] },
          { label: 'Clause C_3: exploratory_scan', color: '#1d4ed8', leaves: ['ScrollScan (2D)', 'Verify (Hover)', 'Commit (Dwell)'] },
        ]
      : [
          { label: 'Clause C_1: direct_teleport', color: '#be123c', leaves: ['PlannerStall (4.2s)', 'InstantTeleport', 'PlannerStall'] },
          { label: 'Clause C_2: direct_teleport', color: '#be123c', leaves: ['ProgrammaticFill', 'PlannerStall (3.9s)', 'InstantTeleport'] },
          { label: 'Clause C_3: direct_teleport', color: '#b45309', leaves: ['ScrollScan (1D)', 'PlannerStall (5.1s)', 'InstantTeleport'] },
        ];

    let html = `<rect x="0" y="0" width="1120" height="340" fill="#ffffff" />`;
    html += `<rect x="330" y="18" width="460" height="44" rx="8" fill="#ffffff" stroke="#0f172a" stroke-width="1.6"/>`;
    html += `<text x="560" y="45" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">${rootTitle}</text>`;

    clauses.forEach((cl, ci) => {
      const cx = 195 + ci * 365;
      html += `<line x1="560" y1="62" x2="${cx}" y2="122" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="4 3"/>`;
      html += `<rect x="${cx - 140}" y="122" width="280" height="42" rx="8" fill="#ffffff" stroke="${cl.color}" stroke-width="1.8"/>`;
      html += `<text x="${cx}" y="148" text-anchor="middle" font-size="12.5" font-weight="700" fill="${cl.color}">${cl.label}</text>`;

      cl.leaves.forEach((lf, li) => {
        const lx = cx - 110 + li * 110;
        html += `<line x1="${cx}" y1="164" x2="${lx}" y2="238" stroke="${cl.color}" stroke-width="1.3"/>`;
        html += `<rect x="${lx - 50}" y="238" width="100" height="54" rx="6" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>`;
        html += `<text x="${lx}" y="269" text-anchor="middle" font-size="11" font-weight="600" fill="#0f172a">${lf}</text>`;
      });
    });
    svg.innerHTML = html;
  }
  document.getElementById('hg-mode-human').addEventListener('click', () => renderHypergraph('human'));
  document.getElementById('hg-mode-agent').addEventListener('click', () => renderHypergraph('agent'));

  // =========================================================================
  // 4. Co-Execution Takeover Timeline
  // =========================================================================
  let coexecIdx = 0;
  const scenarios = [
    {
      title: 'Scenario A: Human Login & MFA (0–18s) → CUA Form Automation (18–52s) → Human Final Verification (52–74s)',
      gt: (u) => (u >= 0.24 && u <= 0.70 ? 1 : 0),
      switches: [0.24, 0.70],
    },
    {
      title: 'Scenario B: Autonomous Agent Search (0–31s) → Ambiguous CAPTCHA/Policy Gate Handoff to Human (31–65s)',
      gt: (u) => (u < 0.48 ? 1 : 0),
      switches: [0.48],
    },
  ];

  function renderTakeoverScenario(idx) {
    const sc = scenarios[idx % scenarios.length];
    document.getElementById('coexec-title').textContent = sc.title;
    const c = document.getElementById('takeover-canvas');
    const ctx = c.getContext('2d');
    const w = c.width;
    const h = c.height;
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, w, h);

    const padL = 48;
    const padR = 24;
    const plotW = w - padL - padR;

    // Top ground-truth actor strip (pure white outline boxes with colored top border)
    for (let k = 0; k < 100; k++) {
      const u = k / 100;
      const isAg = sc.gt(u) === 1;
      const x = padL + u * plotW;
      ctx.fillStyle = isAg ? 'rgba(190,18,60,0.12)' : 'rgba(15,118,110,0.12)';
      ctx.fillRect(x, 22, plotW / 100 + 1, 26);
    }
    ctx.strokeStyle = '#cbd5e1';
    ctx.strokeRect(padL, 22, plotW, 26);

    // Threshold y = 0.5 dashed line
    const yMid = 155;
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = '#94a3b8';
    ctx.beginPath();
    ctx.moveTo(padL, yMid);
    ctx.lineTo(w - padR, yMid);
    ctx.stroke();
    ctx.setLineDash([]);

    // Posterior curve P(s_t = Agent)
    ctx.beginPath();
    for (let k = 0; k <= 120; k++) {
      const u = k / 120;
      const target = sc.gt(u) ? 0.91 : 0.08;
      const p = Math.max(0.02, Math.min(0.98, target + 0.045 * Math.sin(k * 0.9)));
      const x = padL + u * plotW;
      const y = 235 - p * 160;
      if (k === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = '#1d4ed8';
    ctx.lineWidth = 2.4;
    ctx.stroke();

    // Detected Viterbi change-point vertical lines
    sc.switches.forEach((sw) => {
      const x = padL + (sw + 0.008) * plotW;
      ctx.strokeStyle = '#b45309';
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(x, 18);
      ctx.lineTo(x, 244);
      ctx.stroke();
    });
  }
  document.getElementById('btn-cycle-coexec').addEventListener('click', () => {
    coexecIdx = (coexecIdx + 1) % scenarios.length;
    renderTakeoverScenario(coexecIdx);
  });

  // Initial draw
  updateLiveDiagnostics();
})();
