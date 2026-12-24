/* DK snake draft ranker: static frontend.
 * Reads data/index.json, then per slate meta.json, players.json, sims.bin, thresholds.bin.
 * sims.bin: Int16 LE, points x 10, row-major [S][N]; column j = players[j].
 */
'use strict';

const DATA = (window.DK_DATA_BASE || 'data/').replace(/\/?$/, '/');
const EVAL_K = 40;          // live: candidates evaluated per re-rank (top by pre_rank, plus search hits)
const AVAIL_MC = 300;       // live: Monte Carlo drafts for P(available at my next pick)
const $ = (s) => document.querySelector(s);
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const pct = (x, d = 1) => (100 * x).toFixed(d) + '%';

const st = {
  index: null, dir: null, meta: null, players: [], N: 0, S: 0, sims: null, thr: null,
  view: 'pre', posPre: 'ALL', posLive: 'ALL', q: '', sel: null,
  draft: null, lastMs: null, evalCache: null,
};

// ------------------------------------------------------------------ storage
const store = {
  get(k) { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : null; } catch (e) { return null; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* private mode / quota */ } },
  del(k) { try { localStorage.removeItem(k); } catch (e) { /* ignore */ } },
};

// ------------------------------------------------------------------ contest helpers
function contest() { return st.meta.contest; }
function allSlots() {
  const c = contest();
  const bench = Array.from({ length: c.bench }, () => ({ name: 'BN', eligible: c.positions, multiplier: 0 }));
  return c.slots.concat(bench);
}
function slotOrder() {
  return contest().slots.map((s, j) => j).sort((a, b) => {
    const A = contest().slots[a], B = contest().slots[b];
    return (A.eligible.length - B.eligible.length) || (B.multiplier - A.multiplier) || (a - b);
  });
}
const feasCache = new Map();
function countsFeasible(counts) {          // counts: {pos: n}
  const key = contest().positions.map((p) => counts[p] || 0).join(',');
  if (feasCache.has(key)) return feasCache.get(key);
  const players = [];
  for (const p of contest().positions) for (let i = 0; i < (counts[p] || 0); i++) players.push(p);
  const slots = allSlots();
  let ok = players.length <= slots.length && players.every((p) => contest().positions.includes(p));
  if (ok) {
    const owner = new Array(slots.length).fill(-1);
    const aug = (i, seen) => {
      for (let j = 0; j < slots.length; j++) {
        if (seen[j] || !slots[j].eligible.includes(players[i])) continue;
        seen[j] = true;
        if (owner[j] < 0 || aug(owner[j], seen)) { owner[j] = i; return true; }
      }
      return false;
    };
    let m = 0;
    for (let i = 0; i < players.length; i++) if (aug(i, new Array(slots.length).fill(false))) m++;
    ok = m === players.length;
  }
  feasCache.set(key, ok);
  return ok;
}
function canAdd(rosterIdx, j) {
  const c = contest(), P = st.players;
  const counts = {};
  for (const i of rosterIdx) counts[P[i].position] = (counts[P[i].position] || 0) + 1;
  if (!c.positions.includes(P[j].position)) return false;
  counts[P[j].position] = (counts[P[j].position] || 0) + 1;
  if (!countsFeasible(counts)) return false;
  const teams = new Set(rosterIdx.map((i) => P[i].team)); teams.add(P[j].team);
  const n = rosterIdx.length + 1;
  const roster = c.slots.length + c.bench;
  return roster - n >= (c.min_teams || 1) - teams.size;
}

// ------------------------------------------------------------------ snake
function myPicks(slot, pod, rounds) {
  const out = [];
  for (let r = 0; r < rounds; r++) out.push(r * pod + (r % 2 === 0 ? slot - 1 : pod - slot) + 1);
  return out;
}
function pickOwner(k, pod) {               // 1-based slot of overall pick k
  const r = Math.floor((k - 1) / pod), i = (k - 1) % pod;
  return r % 2 === 0 ? i + 1 : pod - i;
}

// ------------------------------------------------------------------ lineup / hit rate
// Greedy slot fill (exact for laminar slot configs; the Python side verifies the config).
// Returns per-sim lineup totals x10. Hot path: flat typed arrays, no allocation per sim.
function lineupTotals(cols, out) {
  const S = st.S, N = st.N, sims = st.sims, slots = contest().slots, order = slotOrder();
  const R = cols.length, O = order.length;
  out = out || new Float64Array(S);
  const elig = new Uint8Array(O * R), mult = new Float64Array(O);
  for (let o = 0; o < O; o++) {
    mult[o] = slots[order[o]].multiplier;
    for (let r = 0; r < R; r++) elig[o * R + r] = slots[order[o]].eligible.includes(st.players[cols[r]].position) ? 1 : 0;
  }
  const mixed = new Set(slots.map((s) => s.multiplier)).size > 1;
  const v = new Float64Array(R), used = new Uint8Array(R), got = new Float64Array(O);
  for (let s = 0; s < S; s++) {
    const base = s * N;
    for (let r = 0; r < R; r++) { v[r] = sims[base + cols[r]]; used[r] = 0; }
    let tot = 0;
    for (let o = 0; o < O; o++) {
      let best = -1, bv = -Infinity;
      const eo = o * R;
      for (let r = 0; r < R; r++) if (elig[eo + r] && !used[r] && v[r] > bv) { bv = v[r]; best = r; }
      if (best >= 0) { used[best] = 1; tot += mult[o] * bv; got[o] = bv; } else got[o] = NaN;
    }
    out[s] = mixed ? rearrange(got, order, slots) : tot;
  }
  return out;
}
function rearrange(got, order, slots) {   // multipliers: positives to largest, negatives to smallest
  const groups = new Map();
  order.forEach((j, o) => { const k = slots[j].eligible.slice().sort().join(); if (!groups.has(k)) groups.set(k, []); groups.get(k).push(o); });
  let tot = 0;
  for (const os of groups.values()) {
    const m = os.map((o) => slots[order[o]].multiplier).sort((a, b) => b - a);
    const vals = os.map((o) => got[o]).filter((x) => !Number.isNaN(x));
    const pos = vals.filter((x) => x >= 0).sort((a, b) => b - a), neg = vals.filter((x) => x < 0).sort((a, b) => a - b);
    pos.forEach((x, i) => { tot += m[i] * x; });
    neg.forEach((x, i) => { tot += m[m.length - 1 - i] * x; });
  }
  return tot;
}
// P(best lineup >= threshold). Sims whose upper bound (max multiplier x sum of positive scores)
// is below the threshold are skipped without solving the lineup: most sims, at a top-1% threshold.
function hitRate(cols) {
  const R = cols.length;
  if (!R) return 0;
  const S = st.S, N = st.N, sims = st.sims, thr = st.thr, slots = contest().slots, order = slotOrder(), O = order.length;
  const elig = new Uint8Array(O * R), mult = new Float64Array(O);
  for (let o = 0; o < O; o++) {
    mult[o] = slots[order[o]].multiplier;
    for (let r = 0; r < R; r++) elig[o * R + r] = slots[order[o]].eligible.includes(st.players[cols[r]].position) ? 1 : 0;
  }
  const mmax = Math.max(...mult), mixed = new Set(mult).size > 1;
  const v = new Float64Array(R), used = new Uint8Array(R), got = new Float64Array(O);
  let h = 0;
  for (let s = 0; s < S; s++) {
    const base = s * N;
    let ub = 0;
    for (let r = 0; r < R; r++) { const x = sims[base + cols[r]]; v[r] = x; if (x > 0) ub += x; }
    if (mmax * ub < thr[s]) continue;
    for (let r = 0; r < R; r++) used[r] = 0;
    let tot = 0;
    for (let o = 0; o < O; o++) {
      let best = -1, bv = -Infinity;
      const eo = o * R;
      for (let r = 0; r < R; r++) if (elig[eo + r] && !used[r] && v[r] > bv) { bv = v[r]; best = r; }
      if (best >= 0) { used[best] = 1; tot += mult[o] * bv; got[o] = bv; } else got[o] = NaN;
    }
    if (mixed) tot = rearrange(got, order, slots);
    if (tot >= thr[s]) h++;
  }
  return h / S;
}

// ------------------------------------------------------------------ draft state
function draftKey() { return 'dkr:' + st.dir; }
function loadDraft() {
  const c = st.meta.contest;
  const d = store.get(draftKey()) || {};
  st.draft = { mine: d.mine || [], taken: d.taken || [], hist: d.hist || [], slot: d.slot || 1, pod: d.pod || c.pod_size };
}
function saveDraft() { store.set(draftKey(), st.draft); }
function colOf(id) { return st.idToCol.get(id); }
function act(kind, id) {
  const d = st.draft;
  if (d.mine.includes(id) || d.taken.includes(id)) return;
  if (kind === 'mine') d.mine.push(id); else d.taken.push(id);
  d.hist.push([kind, id]);
  st.sel = null; saveDraft(); renderLive();
}
function undo() {
  const d = st.draft, last = d.hist.pop();
  if (!last) return;
  const arr = last[0] === 'mine' ? d.mine : d.taken;
  const i = arr.lastIndexOf(last[1]); if (i >= 0) arr.splice(i, 1);
  saveDraft(); renderLive();
}

// ------------------------------------------------------------------ live evaluation
function liveEval() {
  const t0 = performance.now();
  const d = st.draft, P = st.players, c = contest();
  const rounds = c.rounds, pod = d.pod;
  const picksMade = d.mine.length + d.taken.length;
  const cur = picksMade + 1;
  const mine = myPicks(d.slot, pod, rounds);
  const nextMine = mine.find((k) => k >= cur);               // pick the candidate would use
  const after = mine.filter((k) => k > (nextMine ?? Infinity));
  const gone = new Set([...d.mine, ...d.taken]);
  const rosterCols = d.mine.map(colOf).filter((x) => x != null);
  const avail = [];
  for (let j = 0; j < st.N; j++) if (!gone.has(P[j].id)) avail.push(j);

  // fillers: for each later pick k, best pre_rank player the field likely leaves (field_adp > k) that fits
  const fill = (cols, exclude) => {
    const out = cols.slice(), used = new Set(exclude);
    for (const k of after) {
      for (const j of avail) {
        if (used.has(j) || P[j].field_adp <= k || P[j].p_play <= 0) continue;
        if (!canAdd(out, j)) continue;
        out.push(j); used.add(j); break;
      }
    }
    return out;
  };

  const res = new Map();
  let baseline = null;
  const done = nextMine == null || d.mine.length >= c.slots.length + c.bench;
  if (!done && st.sims) {
    // baseline: my next pick also goes to a filler at that pick
    const bcols = rosterCols.slice();
    for (const j of avail) { if (P[j].p_play > 0 && canAdd(bcols, j)) { bcols.push(j); break; } }
    baseline = hitRate(fill(bcols, bcols));
    const q = st.q.trim().toLowerCase();
    const cand = [];
    for (const j of avail) {
      if (!canAdd(rosterCols, j)) { res.set(j, { illegal: true }); continue; }
      if (cand.length < EVAL_K || (q && P[j].name.toLowerCase().includes(q))) cand.push(j);
    }
    for (const j of cand) {
      const cols = rosterCols.concat([j]);
      const p = P[j].p_play > 0 ? hitRate(fill(cols, cols)) : 0;
      res.set(j, { p, delta: p - baseline });
    }
  }
  const ta = performance.now();
  const av = availability(avail, cur, nextMine, after[0]);
  st.availMs = performance.now() - ta;
  st.lastMs = performance.now() - t0;
  return { res, baseline, cur, nextMine, after, av, done, rosterCols, mine };
}

// P(player still there at my next decision). If it's my turn: at my following pick.
function availability(avail, cur, nextMine, following) {
  const P = st.players;
  const target = nextMine === cur ? following : nextMine;
  const out = new Map();
  if (target == null) return out;
  const n = nextMine === cur ? Math.max(0, target - cur - 1) : target - cur;   // opponent picks before target
  const sd = st.meta.field_model.adp_noise_sd;
  if (n <= 0) { avail.forEach((j) => out.set(j, 1)); return out; }
  if (n >= avail.length) { avail.forEach((j) => out.set(j, 0)); return out; }
  // Only players near the pick range can be among the n smallest noisy ADPs. Anyone whose ADP is
  // more than 8 sd past the n-th smallest ADP survives with probability ~1 and is skipped.
  const adps = avail.map((j) => P[j].field_adp).sort((x, y) => x - y);
  const reach = adps[n - 1] + 8 * sd;
  const live = avail.filter((j) => P[j].field_adp <= reach);
  avail.forEach((j) => out.set(j, 1));
  const A = live.length;
  const cnt = new Float64Array(A), keys = new Float64Array(A), sorted = new Float64Array(A), adp = new Float64Array(A);
  for (let a = 0; a < A; a++) adp[a] = P[live[a]].field_adp;
  for (let m = 0; m < AVAIL_MC; m++) {
    for (let a = 0; a < A; a += 2) {         // Box-Muller, both outputs
      let u = 0; while (u === 0) u = Math.random();
      const r = sd * Math.sqrt(-2 * Math.log(u)), th = 2 * Math.PI * Math.random();
      keys[a] = adp[a] + r * Math.cos(th);
      if (a + 1 < A) keys[a + 1] = adp[a + 1] + r * Math.sin(th);
    }
    sorted.set(keys); sorted.sort();
    const cut = sorted[n - 1];               // the n smallest keys go to opponents (roster limits ignored)
    for (let a = 0; a < A; a++) if (keys[a] > cut) cnt[a]++;
  }
  live.forEach((j, a) => out.set(j, cnt[a] / AVAIL_MC));
  return out;
}

// ------------------------------------------------------------------ rendering helpers
function posTag(p) { return `<span class="pos ${esc(p.position)}">${esc(p.position)}</span>`; }
function injTag(p) {
  if (!p.injury_status) return '';
  const pp = p.p_play != null && p.p_play < 0.98 ? ` ${Math.round(p.p_play * 100)}%` : '';
  return `<span class="badge inj-${esc(p.injury_status)}">${esc(p.injury_status)}${pp}</span>`;
}
function game(p) { return `${esc(p.team)} ${p.home === false ? '@' : 'v'} ${esc(p.opp || '')}`; }
// Playoffs: the team's chances instead of this week's game. "in 97%" = makes the playoffs,
// "bye 75%" = first-round bye (scores 0 in the Wild Card round), games = expected playoff games.
function teamLine(p) {
  if (!(p.team_make > 0)) return `${esc(p.team)} out`;
  const bye = p.team_bye >= 0.05 ? ` bye ${Math.round(100 * p.team_bye)}%` : '';
  return `${esc(p.team)} in ${Math.round(100 * p.team_make)}%${bye} ${p.team_games.toFixed(1)}g`;
}
function chg(p) {
  if (p.rank_change == null) return st.meta.previous_build_found && p.newTag !== false ? '<span class="new">new</span>' : '';
  if (p.rank_change > 0) return `<span class="up">&#9650;${p.rank_change}</span>`;
  if (p.rank_change < 0) return `<span class="down">&#9660;${-p.rank_change}</span>`;
  return '';
}
function chips(container, key) {
  const box = document.querySelector(`.chips[data-for="${container}"]`);
  box.innerHTML = '';
  for (const p of ['ALL', ...contest().positions]) {
    const b = el('button', st[key] === p ? 'on' : '', p);
    b.onclick = () => { st[key] = p; container === 'pre' ? renderPre() : renderLive(); };
    box.appendChild(b);
  }
}

// ------------------------------------------------------------------ pre-rank view
function renderPre() {
  chips('pre', 'posPre');
  renderAdp();
  renderSettings();
  const ol = $('#prelist'); ol.innerHTML = '';
  const frag = document.createDocumentFragment();
  const all = st.posPre === 'ALL';
  const rows = st.players.slice().sort((a, b) => a.pre_rank - b.pre_rank).filter((p) => all || p.position === st.posPre);
  const tierOf = (p) => (all ? p.tier : p.pos_tier);
  const lastTier = rows.reduce((m, p) => Math.max(m, tierOf(p) || 0), 0);
  let prevTier = null;
  for (const p of rows) {
    const t = tierOf(p);
    if (t != null && t !== prevTier) {
      const label = (all ? 'Tier ' : `${p.position} tier `) + t + (t === lastTier && prevTier != null ? ': rest (the list rarely gets this far)' : '');
      frag.appendChild(el('li', 'tierline', esc(label)));
      prevTier = t;
    }
    const li = el('li', 'row' + (p.p_play <= 0 || (isPlayoffs() && !(p.team_make > 0)) ? ' dead' : ''));
    li.innerHTML = `<div class="rk">${p.pre_rank}</div>
      <div><div class="nm">${posTag(p)}${esc(p.name)}${injTag(p)}</div>
      <div class="sub">${isPlayoffs() ? teamLine(p) : game(p)} &middot; ${p.pos_tier != null ? `${esc(p.position)} T${p.pos_tier} &middot; ` : ''}ECR ${esc(p.position)}${p.ecr_rank} &middot; ADP ${p.field_adp}${p.my_share >= 0.02 ? ` &middot; auto ${Math.round(100 * p.my_share)}% @${Math.round(p.my_median_pick)}` : ''}</div></div>
      <div class="num"><b>${p.mean.toFixed(1)}</b> <span class="d">p90 ${p.p90.toFixed(0)}</span><br>${chg(p)}</div>`;
    frag.appendChild(li);
  }
  ol.appendChild(frag);
}

// ------------------------------------------------------------------ live view
function renderLive() {
  if (!st.meta) return;
  chips('live', 'posLive');
  const d = st.draft, c = contest(), P = st.players;
  fillSelect($('#myslot'), d.pod, d.slot, (v) => { d.slot = v; saveDraft(); renderLive(); });
  fillSelect($('#podsize'), Math.max(12, c.pod_size), d.pod, (v) => { d.pod = v; d.slot = Math.min(d.slot, v); saveDraft(); renderLive(); }, 2);

  if (!st.sims) { $('#status').textContent = 'Loading simulations...'; }
  const E = liveEval();
  const total = d.pod * c.rounds;

  // status line
  const sEl = $('#status');
  sEl.className = '';
  if (E.done) sEl.textContent = `Draft complete: ${d.mine.length} players.`;
  else if (st.sims) {
    const myTurn = E.nextMine === E.cur;
    const rnd = Math.floor((E.cur - 1) / d.pod) + 1;
    sEl.textContent = myTurn
      ? `Your pick: #${E.cur} (round ${rnd}). Top-1% odds now ${pct(E.baseline)}.`
      : `Pick #${E.cur} of ${total} (round ${rnd}), slot ${pickOwner(E.cur, d.pod)} on the clock. Your next pick #${E.nextMine}, in ${E.nextMine - E.cur}.`;
    if (myTurn) sEl.className = 'myturn';
  }

  // roster with slot assignment by mean
  renderRoster(E.rosterCols);

  // stacks: my QBs' teams, and their opponents if I already hold a QB + teammate
  const myQbTeams = new Set(E.rosterCols.filter((j) => P[j].position === 'QB').map((j) => P[j].team));
  const myTeams = new Set(E.rosterCols.filter((j) => P[j].position !== 'QB').map((j) => P[j].team));
  const stackedOpp = new Set();
  for (const j of E.rosterCols) if (P[j].position === 'QB' && E.rosterCols.some((k) => k !== j && P[k].team === P[j].team)) stackedOpp.add(P[j].opp);

  const q = st.q.trim().toLowerCase();
  const gone = new Set([...d.mine, ...d.taken]);
  const rows = [];
  for (let j = 0; j < st.N; j++) {
    const p = P[j];
    if (gone.has(p.id)) continue;
    if (st.posLive !== 'ALL' && p.position !== st.posLive) continue;
    if (q && !p.name.toLowerCase().includes(q)) continue;
    rows.push(j);
  }
  const r = (j) => E.res.get(j);
  rows.sort((a, b) => {
    const A = r(a), B = r(b);
    const sa = A && !A.illegal ? A.p : -1 - (A && A.illegal ? 1 : 0), sb = B && !B.illegal ? B.p : -1 - (B && B.illegal ? 1 : 0);
    return (sb - sa) || (P[a].pre_rank - P[b].pre_rank);
  });

  const ol = $('#livelist'); ol.innerHTML = '';
  const frag = document.createDocumentFragment();
  let n = 0;
  for (const j of rows) {
    if (n++ > 150 && !q) break;
    const p = P[j], R = r(j), a = E.av.get(j);
    const stk = (p.position !== 'QB' && myQbTeams.has(p.team)) || (p.position === 'QB' && myTeams.has(p.team));
    const bb = stackedOpp.has(p.team);
    const cls = 'row' + (st.sel === p.id ? ' sel' : '') + (p.p_play <= 0 ? ' dead' : '') + (!R || R.illegal ? ' noeval' : '');
    const li = el('li', cls);
    let num;
    if (R && R.illegal) num = '<span class="d">no slot</span>';
    else if (R) num = `<b>${pct(R.p)}</b><br><span class="d">${R.delta >= 0 ? '+' : ''}${(100 * R.delta).toFixed(1)}</span>`;
    else num = `<span class="d">#${p.pre_rank}</span>`;
    const avTxt = a == null ? '' : `<span class="${a < 0.35 ? 'av-lo' : a < 0.7 ? 'av-mid' : 'av-hi'}">avail ${Math.round(a * 100)}%</span> &middot; `;
    li.innerHTML = `<div class="rk">${p.pre_rank}</div>
      <div><div class="nm">${posTag(p)}${esc(p.name)}${injTag(p)}${stk ? '<span class="badge stk">STK</span>' : ''}${bb ? '<span class="badge bb">BB</span>' : ''}</div>
      <div class="sub">${avTxt}${p.pos_tier != null ? `${esc(p.position)} T${p.pos_tier} &middot; ` : ''}${game(p)} &middot; ${p.mean.toFixed(1)} / p90 ${p.p90.toFixed(0)} &middot; ADP ${p.field_adp}</div></div>
      <div class="num">${num}</div>`;
    li.onclick = () => { st.sel = st.sel === p.id ? null : p.id; renderLive(); };
    frag.appendChild(li);
    if (st.sel === p.id) {
      const box = el('li', 'actions');
      const bm = el('button', 'mine', 'Mine'); bm.onclick = (e) => { e.stopPropagation(); act('mine', p.id); };
      const bt = el('button', 'taken', 'Taken'); bt.onclick = (e) => { e.stopPropagation(); act('taken', p.id); };
      box.append(bm, bt); frag.appendChild(box);
    }
  }
  if (!rows.length) frag.appendChild(el('li', 'empty-msg', 'No available players match.'));
  ol.appendChild(frag);

  const tl = $('#takenlist'); tl.innerHTML = '';
  $('#takenbox summary').textContent = `Taken (${d.taken.length})`;
  d.taken.slice().reverse().forEach((id) => {
    const p = P[colOf(id)]; if (!p) return;
    tl.appendChild(el('li', 'row', `<div class="rk"></div><div><div class="nm">${posTag(p)}${esc(p.name)}</div><div class="sub">${game(p)}</div></div><div></div>`));
  });
  $('#foot').textContent = footText();
}

function renderRoster(cols) {
  const box = $('#roster'); box.innerHTML = '';
  const P = st.players, c = contest(), slots = allSlots();
  // assign by mean, most specific slot first
  const order = slots.map((s, j) => j).sort((a, b) => (slots[a].eligible.length - slots[b].eligible.length) || (a - b));
  const assigned = new Array(slots.length).fill(null), used = new Set();
  const byMean = cols.slice().sort((a, b) => P[b].mean - P[a].mean);
  for (const o of order) {
    if (slots[o].name === 'BN') continue;
    const j = byMean.find((x) => !used.has(x) && slots[o].eligible.includes(P[x].position));
    if (j != null) { assigned[o] = j; used.add(j); }
  }
  for (const o of order) if (slots[o].name === 'BN') { const j = byMean.find((x) => !used.has(x)); if (j != null) { assigned[o] = j; used.add(j); } }
  slots.forEach((s, o) => {
    const j = assigned[o];
    const d = el('div', 'slot ' + (j == null ? 'empty' : 'full'));
    d.innerHTML = `<div class="sl">${esc(s.name)}</div>` + (j == null ? '&mdash;' : `${s.eligible.length > 1 ? posTag(P[j]) : ''}${esc(P[j].short_name || P[j].name)}`);
    box.appendChild(d);
  });
  const can = c.positions.filter((p) => {
    const probe = st.players.findIndex((x) => x.position === p);
    return probe >= 0 && canAdd(cols, probe);
  });
  box.appendChild(el('div', 'need', `Can still add: ${can.join(' ') || 'none'}`));
}

function fillSelect(sel, max, val, onchange, min = 1) {
  if (sel.dataset.max !== String(max)) {
    sel.innerHTML = '';
    for (let i = min; i <= max; i++) sel.appendChild(el('option', '', String(i))).value = String(i);
    sel.dataset.max = String(max);
  }
  sel.value = String(val);
  sel.onchange = () => onchange(parseInt(sel.value, 10));
}

function footText() {
  const m = st.meta;
  const parts = [`Built ${new Date(m.built_utc).toLocaleString()}`, `${st.N} players`];
  if (st.S) parts.push(`${st.S} sims`);
  if (st.loadMs != null) parts.push(`sims loaded ${Math.round(st.loadMs)} ms`);
  if (st.lastMs != null && st.view === 'live') parts.push(`re-rank ${Math.round(st.lastMs)} ms`);
  return parts.join(' · ');
}

function fmtWhen(ts) {
  // weekday alone within 6 days; the date too further out (the playoff lock is weeks away)
  const far = Math.abs(ts - Date.now() / 1000) > 6 * 86400;
  return new Date(ts * 1000).toLocaleString([], far
    ? { weekday: 'short', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' }
    : { weekday: 'short', hour: 'numeric', minute: '2-digit' });
}
// Top of the page: only problems that change what you do (locked, stale data).
function renderBanners() {
  const b = $('#banners'); b.innerHTML = '';
  const m = st.meta, now = Date.now() / 1000;
  if (m.slate.lock_ts && now >= m.slate.lock_ts) b.appendChild(el('div', 'b-bad', 'Slate locked: first game has kicked off.'));
  if (m.stale) {
    const w = (m.freshness_warnings || []).slice(-1)[0];
    b.appendChild(el('div', 'b-bad', 'Stale data: ' + esc(w ? w.message : 'last refresh failed')));
  }
  renderUpdated();
  renderInfo();
}
function renderUpdated() {
  if (rb.running || !st.meta) return;
  const m = $('#rebuildMsg');
  m.textContent = 'Updated ' + rbAgo(st.meta.built_utc);
  m.className = rb.lastFailed ? 'bad' : '';
  if (rb.lastFailed) m.textContent += ' (last rebuild failed)';
}
// Info tab: everything else.
function renderInfo() {
  const m = st.meta, ul = $('#infoStatus'), now = Date.now() / 1000;
  if (!m || !ul) return;
  const rows = [`Rankings built ${new Date(m.built_utc).toLocaleString()}`];
  if (m.slate.lock_ts) rows.push((now < m.slate.lock_ts ? 'Locks ' : 'Locked ') + fmtWhen(m.slate.lock_ts));
  const s = rb.status;
  if (s && s.last && s.last.started_utc) rows.push(s.last.ok ? `Last rebuild OK, ${rbAgo(s.last.started_utc)}`
    : `Last rebuild failed (code ${s.last.rc}), ${rbAgo(s.last.started_utc)}; previous rankings kept`);
  if (s && s.cooldown_s > 0) rows.push(`Rebuild available again in ${Math.ceil(s.cooldown_s / 60)} min`);
  if (s && s.bp) rows.push(`BettingPros: ${s.bp.used_24h}/${s.bp.limit} calls in 24 h (a fetch is about 36; lines under 90 min old are reused)`);
  const mk = m.market || {};
  if (mk.lines_fetched_utc) rows.push(`Betting lines from ${rbAgo(mk.lines_fetched_utc)}` + (mk.lines_reused ? ` (reused: ${mk.lines_reused})` : ''));
  const sc = m.scorecard;
  if (isPlayoffs()) rows.push(...playoffInfo(m));
  else if (sc && sc.held_out && sc.held_out[sc.published]) {
    const ho = sc.held_out, pub = ho[sc.published];
    const others = Object.keys(ho).filter((k) => k !== sc.published && k !== 'previous')
      .map((k) => `${k} order ${ho[k].p_top1.toFixed(2)}%`).join(', ');
    const tgt = +(100 * ((m.rank && m.rank.target_percentile) || 0.01)).toFixed(0);
    const qb1 = pub.rosters && pub.rosters.QB ? Math.round(100 * (pub.rosters.QB['1'] || 0)) : null;
    rows.push(`Draft test (held-out drafts): top ${tgt}% in ${pub.p_top1.toFixed(2)}% of drafts (${others})`
      + (qb1 != null ? `; one QB on ${qb1}% of rosters` : ''));
  }
  const vs = sets.variants && sets.variants.build === m.built_utc ? sets.variants : null;
  const vi = vs && !isDefault(curSettings()) && vs.done[setKey(curSettings())];
  if (vi && vi.p_top != null) rows.push(`Selected settings: top ${+(100 * vi.target).toFixed(0)}% in ${vi.p_top.toFixed(2)}% of held-out drafts`);
  if (vi && vi.report && vi.report.expected_return != null) rows.push(`Selected settings: ${playoffReport(vi.report)}`);
  rows.push(variantState().text);
  if (!m.contest.verified) rows.push('Contest settings not verified against the DK contest page');
  for (const w of (m.warnings || []).filter((w) => !/not verified/.test(w))) rows.push(w);
  ul.innerHTML = '';
  for (const r of rows) ul.appendChild(el('li', '', esc(r)));
  renderTeams();
}
const fx = (x) => (x == null ? '?' : x.toFixed(2) + 'x');
function playoffReport(r) {
  const cap = r.expected_return_capped != null && r.expected_return_capped !== r.expected_return ? ` (capped ${fx(r.expected_return_capped)})` : '';
  return `expected return ${fx(r.expected_return)}${cap}; reaches Divisional ${pct(r.p_reach_div)}, `
    + `Conference ${pct(r.p_reach_conf)}, Super Bowl round ${pct(r.p_reach_sb, 2)}`;
}
function playoffInfo(m) {
  const sel = curSettings().tournament;
  const out = [], t = (m.tournaments || []).find((x) => x.id === sel) || m.tournament, sc = m.scorecard;
  if (t) {
    const r = t.rounds.map((x) => x.advance ? `${x.contest_size}/${x.advance}` : `final ${x.contest_size}`).join(', ');
    out.push(`Tournament: ${t.label}: $${t.entry_fee} entry, contests (entries/advancing) ${r}; `
      + `about ${t.entries.toLocaleString()} entries; prizes return ${Math.round(100 * t.return_to_field)}% of entry fees`
      + (t.verified ? '' : ' (sizes and prizes not verified: contests/dk_playoff_best_ball.yaml)'));
  }
  if (sc && sc.held_out && sc.held_out[sc.published]) {
    const ho = sc.held_out, pub = ho[sc.published].report;
    const dflt = m.tournament && t && t.id !== m.tournament.id ? ` (default list, ${m.tournament.label})` : '';
    if (pub) out.push(`Draft test${dflt} (held-out drafts and sims), this list: ${playoffReport(pub)}`
      + (pub.expected_return_capped != null && pub.expected_return_capped !== pub.expected_return
        ? '. Expected return is prize / entry fee. "Capped" counts each prize at most at the top-1%-of-final prize; the list is optimized on it because the full payout is decided by a few simulated outcomes.' : ''));
    for (const k of Object.keys(ho).filter((k) => k !== sc.published && k !== 'previous' && ho[k].report))
      out.push(`${k} order: ${playoffReport(ho[k].report)}`);
    if (sc.field_reach) out.push(`Simulated field: reaches Divisional ${pct(sc.field_reach.div)}, Conference ${pct(sc.field_reach.conf)}, Super Bowl round ${pct(sc.field_reach.sb, 2)}`);
    if (sc.field_check) out.push(`Model check: the simulated field's expected return is ${fx(sc.field_check.field_return)} (prize pool / fees ${fx(sc.field_check.target)})`);
  }
  const f = m.futures || {};
  if (f.fetched_utc) out.push(`Team futures (BettingPros) from ${rbAgo(f.fetched_utc)}` + (f.reused ? ` (reused: ${f.reused})` : ''));
  if (m.bracket && m.bracket.field) out.push(`Playoff field: ${m.bracket.field}`);
  return out;
}
function renderTeams() {
  const box = $('#teams');
  if (!box) return;
  const tm = isPlayoffs() && st.meta.teams;
  box.hidden = !tm;
  if (!tm) return;
  const rows = tm.filter((t) => t.sim_make >= 0.01);
  const p0 = (x) => (x == null ? '' : Math.round(100 * x) + '%');
  $('#teamsBody').innerHTML = rows.map((t) => `<tr><td>${esc(t.team)}</td><td>${t.W}-${t.L}${t.T ? '-' + t.T : ''}</td>`
    + `<td>${p0(t.sim_make)}</td><td>${p0(t.sim_bye)}</td><td>${t.exp_games.toFixed(2)}</td><td>${p0(t.plays_sb)}</td>`
    + `<td>${(100 * t.sim_champ).toFixed(1)}%</td></tr>`).join('');
}

// ------------------------------------------------------------------ loading
async function getJSON(path) {
  const r = await fetch(DATA + path, { cache: 'no-cache' });
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
}
async function getBin(path) {
  const r = await fetch(DATA + path, { cache: 'no-cache' });
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return new Int16Array(await r.arrayBuffer());
}

async function loadSlate(dir) {
  st.dir = dir; st.sims = null; st.thr = null; st.sel = null; feasCache.clear();
  store.set('dkr:lastSlate', dir);
  const [meta, players] = await Promise.all([getJSON(dir + '/meta.json'), getJSON(dir + '/players.json')]);
  st.meta = meta; st.players = players; st.base = players; st.baseSims = null; st.baseThr = null;
  sets.cache.clear(); sets.variants = null;
  st.N = players.length; st.S = 0;
  st.idToCol = new Map(players.map((p, j) => [p.id, j]));
  settingsInit();
  const liveOk = meta.live !== false;
  document.querySelector('#tabs button[data-view="live"]').hidden = !liveOk;
  if (!liveOk && st.view === 'live') document.querySelector('#tabs button[data-view="pre"]').click();
  loadDraft();
  renderBanners(); renderPre(); renderLive();
  $('#foot').textContent = footText();
  const t0 = performance.now();
  const [S, N] = meta.files.sims.shape;
  const [sims, thr] = await Promise.all([getBin(dir + '/' + meta.files.sims.file), getBin(dir + '/' + meta.files.thresholds.file)]);
  if (st.dir !== dir) return;              // slate switched meanwhile
  if (sims.length !== S * N || N !== st.N || thr.length !== S) throw new Error('sims shape mismatch');
  st.sims = sims; st.thr = thr; st.S = S; st.baseSims = sims; st.baseThr = thr;
  st.loadMs = performance.now() - t0;
  await applySettings(false);
  renderLive();
  $('#foot').textContent = footText();
}

async function init() {
  document.querySelectorAll('#tabs button').forEach((b) => {
    b.onclick = () => {
      st.view = b.dataset.view;
      document.querySelectorAll('#tabs button').forEach((x) => x.classList.toggle('on', x === b));
      document.querySelectorAll('.view').forEach((v) => v.classList.toggle('on', v.id === st.view));
      if (st.view === 'live') renderLive();
      $('#foot').textContent = st.meta ? footText() : '';
    };
  });
  $('#undo').onclick = undo;
  $('#reset').onclick = () => { if (confirm('Clear this draft?')) { st.draft.mine = []; st.draft.taken = []; st.draft.hist = []; saveDraft(); renderLive(); } };
  let qt = null;
  $('#q').oninput = (e) => { st.q = e.target.value; clearTimeout(qt); qt = setTimeout(renderLive, 120); };
  $('#adpFile').onchange = (e) => uploadAdp(e.target.files[0]).finally(() => { e.target.value = ''; });
  $('#dkCsv').onclick = () => downloadDkCsv().catch((e) => { $('#dkCsvWhy').textContent = 'Download failed: ' + e.message; });
  $('#copy').onclick = async () => {
    const txt = st.players.slice().sort((a, b) => a.pre_rank - b.pre_rank).filter((p) => st.posPre === 'ALL' || p.position === st.posPre)
      .map((p) => `${p.pre_rank}. ${p.name} ${p.position} ${p.team}`).join('\n');
    try { await navigator.clipboard.writeText(txt); $('#copy').textContent = 'Copied'; } catch (e) { $('#copy').textContent = 'Copy failed'; }
    setTimeout(() => { $('#copy').textContent = 'Copy list'; }, 1500);
  };
  try {
    st.index = await getJSON('index.json');
  } catch (e) {
    $('#banners').appendChild(el('div', 'b-bad', 'Could not load slate index: ' + esc(e.message)));
    return;
  }
  if (!fillSlates()) return;
  const sel = $('#slate');
  sel.onchange = () => loadSlate(sel.value).catch(showErr);
  rebuildInit();
  await loadSlate(sel.value).catch(showErr);
}
function fillSlates(keep) {
  const sel = $('#slate');
  const now = Date.now() / 1000;
  const slates = st.index.slates || [];
  if (!slates.length) { $('#banners').appendChild(el('div', 'b-warn', 'No slates published yet.')); return false; }
  sel.innerHTML = '';
  for (const s of slates) {
    const o = el('option', '', esc(`${s.season} W${s.week} \u00b7 ${s.label}${s.lock_ts && now >= s.lock_ts ? ' (locked)' : ''}${s.stale ? ' (stale)' : ''}`));
    o.value = s.dir; sel.appendChild(o);
  }
  const last = keep || store.get('dkr:lastSlate');
  const firstOpen = slates.find((s) => !s.lock_ts || now < s.lock_ts);
  sel.value = slates.some((s) => s.dir === last) ? last : (firstOpen || slates[0]).dir;
  return true;
}

// ------------------------------------------------------------------ rebuild button
// Backend: ranker/trigger.py behind nginx at /api/. Without it (static preview) the button stays hidden.
const API = (window.DK_API_BASE || 'api/').replace(/\/?$/, '/');
const rb = { timer: null, sawRunning: false, startedAt: null, status: null, running: false, lastFailed: false };
setInterval(() => { renderUpdated(); }, 60000);
async function apiStatus() {
  const r = await fetch(API + 'status', { cache: 'no-store' });
  if (!r.ok || !(r.headers.get('content-type') || '').includes('json')) throw new Error('no rebuild service');
  return r.json();
}
async function rebuildInit() {
  let s;
  try { s = await apiStatus(); } catch (e) { return; }
  $('#rebuildBtn').hidden = false;
  $('#rebuildBtn').onclick = rebuildClick;
  rbShow(s);
  if (s.running) rbPoll(true);
}
function rbAgo(iso) { const m = Math.round((Date.now() - Date.parse(iso)) / 60000); return m < 1 ? 'just now' : m < 120 ? `${m} min ago` : `${Math.round(m / 60)} h ago`; }
function rbShow(s) {
  const b = $('#rebuildBtn'), m = $('#rebuildMsg');
  rb.status = s;
  rb.running = !!s.running;
  rb.lastFailed = !!(s.last && s.last.ok === false);
  b.disabled = s.running || s.cooldown_s > 0;
  if (s.running) {
    const t0 = rb.startedAt || (s.started_utc && Date.parse(s.started_utc)) || Date.now();
    m.textContent = `Building... ${Math.max(0, Math.round((Date.now() - t0) / 1000))} s`;
    m.className = '';
    return;
  }
  renderUpdated();
  renderInfo();
  renderSettings();
  if (s.cooldown_s > 0 && !rb.timer) rb.timer = setTimeout(async () => { rb.timer = null; try { rbShow(await apiStatus()); } catch (e) { /* ignore */ } }, Math.min(60, s.cooldown_s + 1) * 1000);
}
function rbPoll(running) {
  rb.sawRunning = rb.sawRunning || running;
  clearTimeout(rb.timer);
  rb.timer = setTimeout(async () => {
    rb.timer = null;
    let s;
    try { s = await apiStatus(); } catch (e) { rbPoll(rb.sawRunning); return; }
    if (s.running) { rbShow(s); rbPoll(true); return; }
    rb.sawRunning = false; rb.startedAt = null;
    rbShow(s);
    await reloadData();
  }, 3000);
}
async function reloadData() {
  try {
    st.index = await getJSON('index.json');
    const keep = st.dir;
    if (!fillSlates(keep)) return;
    await loadSlate($('#slate').value);
  } catch (e) { showErr(e); }
}
async function rebuildClick() {
  if (!confirm('Rebuild rankings now from fresh data? Takes about 5-8 minutes. Your draft state is kept.')) return;
  const b = $('#rebuildBtn'), m = $('#rebuildMsg');
  b.disabled = true;
  let r, body = {};
  try {
    r = await fetch(API + 'rebuild', { method: 'POST', headers: { 'X-DKR': 'rebuild' }, cache: 'no-store' });
    body = await r.json().catch(() => ({}));
  } catch (e) { m.textContent = 'Rebuild request failed: ' + e.message; b.disabled = false; return; }
  if (r.status === 202) { rb.startedAt = Date.now(); rbShow({ running: true }); rbPoll(true); return; }
  if (r.status === 409) { rbShow({ running: true }); rbPoll(true); return; }
  const msg = body.error || `Rebuild refused (HTTP ${r.status})`;
  try { rbShow(await apiStatus()); } catch (e) { b.disabled = false; }
  m.textContent = msg; m.className = 'bad';
}
// DraftKings pre-draft rankings file (Download on the DK contest page): DK's own ADP for the field.
async function uploadAdp(file) {
  const m = $('#adpMsg');
  if (!file || !st.meta) return;
  const slate = st.meta.slate.id;
  m.textContent = 'Uploading...'; m.className = 'd';
  try {
    const r = await fetch(API + 'adp?slate=' + encodeURIComponent(slate),
      { method: 'POST', headers: { 'X-DKR': 'adp', 'Content-Type': 'text/csv' }, body: await file.text(), cache: 'no-store' });
    const b = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(b.error || `HTTP ${r.status}`);
    m.textContent = `Saved for ${slate}: ${b.with_adp} players with ADP. Rebuild to use it.`;
  } catch (e) { m.textContent = 'Upload failed: ' + e.message; m.className = 'bad'; }
}
// DK pre-draft rankings file in the order of the list shown (selected settings included): DK's own
// file (uploaded with the ADP) with its rows reordered. Upload it to DK by hand.
const csvCell = (v) => (v == null ? '' : /[",\n]/.test(String(v)) ? '"' + String(v).replace(/"/g, '""') + '"' : String(v));
async function downloadDkCsv() {
  const m = st.meta, f = m.files || {};
  let text;
  if (f.dk_template && exportState().ok) {
    const t = await getJSON(st.dir + '/' + f.dk_template);
    const rank = new Map(st.players.map((p) => [p.id, p.pre_rank]));
    const ranked = t.rows.filter((r) => r.pid != null && rank.has(r.pid)).sort((a, b) => rank.get(a.pid) - rank.get(b.pid));
    const rest = t.rows.filter((r) => !(r.pid != null && rank.has(r.pid)));       // DK rows we don't rank: DK's order, after ours
    text = [t.columns.join(',')].concat(ranked.concat(rest).map((r) => t.columns.map((c) => csvCell(r[c])).join(','))).join('\n') + '\n';
  } else {
    text = await (await fetch(DATA + st.dir + '/' + f.dk_rankings, { cache: 'no-cache' })).text();   // builds before the template
  }
  const cur = curSettings();
  const name = `dk-rankings-${m.season}-w${m.week}-${m.slate.id}${exportState().ok && !isDefault(cur) ? '-' + setKey(cur) : ''}.csv`;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type: 'text/csv' }));
  a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
// Which list the DK file will follow: the selected one when it can, else the default, said plainly.
function exportState() {
  const m = st.meta, f = (m && m.files) || {}, cur = curSettings();
  if (isDefault(cur)) return { ok: true, label: 'default settings' };
  const sch = schema();
  const sel = Object.keys(sch).filter((k) => cur[k] !== sch[k].def).map((k) => sch[k].options[cur[k]]).join(' / ');
  if (!f.dk_template) return { ok: false, label: 'default settings', why: `${sel} can't be exported from this build (made before the export followed settings); rebuild once.` };
  if (sets.pending) return { ok: false, label: 'default settings', why: `${sel} isn't computed yet for this build, so the file would be the default list.` };
  return { ok: true, label: sel };
}
function renderAdp() {
  const a = $('#dkCsv'), m = st.meta;
  const f = m && m.files && (m.files.dk_template || m.files.dk_rankings);
  a.hidden = !f;
  const ex = exportState();
  a.textContent = `Download DK rankings CSV (${ex.label})`;
  $('#dkCsvWhy').textContent = f && !ex.ok ? ex.why : '';
  const d = m && m.dk_adp;
  $('#adpMsg').textContent = d ? `DK ADP in use (uploaded ${new Date(d.uploaded_ts * 1000).toLocaleString([], { weekday: 'short', hour: 'numeric', minute: '2-digit' })})`
    : 'Field ADP: model (no DK file uploaded for this slate)';
  $('#adpMsg').className = 'd';
}
// Ranking settings: switch between lists precomputed for every combination (ranker.variants).
// The choice is kept in this browser; nothing is sent to the server.
const SETTINGS = {
  ceiling: { label: 'Optimize for', def: 'top1', options: { top1: 'Top 1% (max ceiling)', top5: 'Top 5%', top20: 'Top 20%', top50: 'Top 50% (projection)' } },
  volatility: { label: 'Volatility (expert disagreement)', def: 'half', options: { off: 'Off', half: 'Half (default)', full: 'Full' } },
  injuries: { label: 'Injuries', def: 'fp', options: { fp: 'FantasyPros play probability', status: 'By status only (Q = 75%)' } },
};
const sets = { cur: null, curFor: null, variants: null, cache: new Map(), timer: null };
// Playoff best ball slates carry their own settings (tournament, volatility) in meta.settings_schema.
const isPlayoffs = () => !!(st.meta && st.meta.kind === 'playoffs');
const schema = () => (st.meta && st.meta.settings_schema) || SETTINGS;
const setStoreKey = () => (isPlayoffs() ? 'dkr:settings:playoffs' : 'dkr:settings');
function curSettings() {
  if (!sets.cur || sets.curFor !== setStoreKey()) {
    const s = store.get(setStoreKey()) || {};
    sets.cur = {}; sets.curFor = setStoreKey();
    for (const [k, d] of Object.entries(schema())) sets.cur[k] = d.options[s[k]] ? s[k] : d.def;
  }
  return sets.cur;
}
const setKey = (s) => Object.keys(schema()).map((k) => s[k]).join('.');
const isDefault = (s) => Object.keys(schema()).every((k) => s[k] === schema()[k].def);
function settingsInit() {
  const form = $('#setForm'); form.innerHTML = '';
  sets.cur = null;
  const cur = curSettings();
  for (const [k, def] of Object.entries(schema())) {
    const sel = document.createElement('select'); sel.dataset.key = k;
    for (const [v, txt] of Object.entries(def.options)) {
      const o = document.createElement('option'); o.value = v; o.textContent = txt; sel.appendChild(o);
    }
    sel.value = cur[k];
    sel.onchange = () => { cur[k] = sel.value; store.set(setStoreKey(), cur); applySettings(true); };
    form.appendChild(el('label', '', esc(def.label))); form.appendChild(sel);
  }
  $('#settings').hidden = false;
  $('#setHintBR').hidden = isPlayoffs(); $('#setHintPO').hidden = !isPlayoffs();
  $('#readBR').hidden = isPlayoffs(); $('#readPO').hidden = !isPlayoffs();
}
async function loadVariantsIndex() {
  try {
    const r = await fetch(DATA + st.dir + '/variants.json', { cache: 'no-cache' });
    sets.variants = r.ok ? await r.json() : null;
  } catch (e) { sets.variants = null; }
}
async function cachedJSON(path) {
  if (!sets.cache.has(path)) sets.cache.set(path, getJSON(path).catch((e) => { sets.cache.delete(path); throw e; }));
  return sets.cache.get(path);
}
async function cachedBin(path) {
  if (!sets.cache.has(path)) sets.cache.set(path, getBin(path).catch((e) => { sets.cache.delete(path); throw e; }));
  return sets.cache.get(path);
}
// Swap the selected list (and, for projection-changing settings, the live tab's sims) into st.
async function applySettings(refetch) {
  if (!st.meta) return;
  const dir = st.dir, cur = curSettings(), key = setKey(cur);
  clearTimeout(sets.timer);
  if (refetch || !sets.variants || sets.variants.build !== st.meta.built_utc) await loadVariantsIndex();
  const v = sets.variants && sets.variants.build === st.meta.built_utc ? sets.variants : null;
  const info = !isDefault(cur) && v && v.done[key];
  let rows = null, sims = st.baseSims, thr = st.baseThr;
  sets.pending = !isDefault(cur) && !info;
  if (info) {
    try {
      rows = await cachedJSON(dir + '/' + info.file);
      if (info.sims && st.baseSims) [sims, thr] = await Promise.all([cachedBin(dir + '/' + info.sims), cachedBin(dir + '/' + info.thresholds)]);
    } catch (e) { rows = null; sims = st.baseSims; thr = st.baseThr; sets.pending = true; }
  }
  if (st.dir !== dir) return;
  if (rows) {
    const by = new Map(rows.map((r) => [r.id, r]));
    const newTag = rows.some((r) => r.rank_change != null);     // no earlier list for this combination: no "new" tags
    st.players = st.base.map((p) => { const r = by.get(p.id); return r ? { ...p, ...r, newTag } : p; });
  } else st.players = st.base;
  if (sims && sims.length === st.S * st.N) { st.sims = sims; st.thr = thr; }
  st.evalCache = null; feasCache.clear();
  if (sets.pending) sets.timer = setTimeout(async () => {
    try { rb.status = await apiStatus(); } catch (e) { /* no rebuild service */ }
    applySettings(true);
  }, 30000);
  renderPre(); renderLive(); renderInfo();
}
// Where the lists for the other settings stand: ready / computing / not started / failed.
function variantState() {
  const v = sets.variants && st.meta && sets.variants.build === st.meta.built_utc ? sets.variants : null;
  const running = !!(rb.status && rb.status.variants_running) || !!(rb.status && rb.status.running);
  const ready = v ? Object.keys(v.done).length : 1, total = v ? v.total : (isPlayoffs() ? 6 : 24);
  const errs = v && v.errors ? Object.values(v.errors) : [];
  let text, canStart = false;
  if (ready >= total) text = `All ${total} setting combinations ready.`;
  else if (running) text = `Computing setting combinations: ${ready} of ${total} ready (about ${isPlayoffs() ? '3-5' : '1-2'} min each).`;
  else if (errs.length) { text = `Computing setting combinations failed (${errs[0]}). ${ready} of ${total} ready.`; canStart = true; }
  else if (!v) { text = 'Setting combinations not computed for this build.'; canStart = true; }
  else { text = `Computing stopped: ${ready} of ${total} ready.`; canStart = true; }
  return { text, canStart: canStart && !!rb.status, running, failed: errs.length > 0 };
}
async function startVariants(btn) {
  btn.disabled = true;
  try {
    const r = await fetch(API + 'variants', { method: 'POST', headers: { 'X-DKR': 'variants' }, cache: 'no-store' });
    const b = await r.json().catch(() => ({}));
    if (!r.ok && r.status !== 409) throw new Error(b.error || `HTTP ${r.status}`);
    rb.status = await apiStatus();
  } catch (e) { btn.textContent = 'Failed: ' + e.message; return; }
  applySettings(true);
}
function renderSettings() {
  const cur = curSettings(), note = $('#setNote');
  const sch = schema();
  const summary = isDefault(cur) ? 'defaults' : Object.keys(sch).filter((k) => cur[k] !== sch[k].def).map((k) => sch[k].options[cur[k]]).join(' / ');
  $('#setActive').textContent = summary;
  const vs = variantState();
  const m = $('#setMsg'); m.innerHTML = '';
  m.appendChild(document.createTextNode(vs.text + ' '));
  if (vs.canStart) { const b = el('button', 'small', 'Compute now'); b.onclick = () => startVariants(b); m.appendChild(b); }
  note.hidden = isDefault(cur);
  note.innerHTML = '';
  note.className = 'setnote' + (sets.pending ? ' warn' : '');
  if (!sets.pending) { note.textContent = summary; return; }
  note.appendChild(document.createTextNode(`${summary}: ` + (vs.running ? 'computing, showing the default list for now. ' : vs.failed ? 'failed, showing the default list. ' : 'not computed for this build, showing the default list. ')));
  if (vs.canStart) { const b = el('button', 'small', 'Compute now'); b.onclick = () => startVariants(b); note.appendChild(b); }
}
function showErr(e) { $('#banners').appendChild(el('div', 'b-bad', esc(e.message || String(e)))); }

window.DKR = { st, myPicks, pickOwner, lineupTotals, hitRate, canAdd, liveEval, act, undo };   // for tests
init();
