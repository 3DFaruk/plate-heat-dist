const $ = (id) => document.getElementById(id);
const EDGES = ["top", "bottom", "left", "right"];
const DEFAULTS = { top: 100, bottom: 0, left: 50, right: 75 };
const METHODS = ["gauss", "jacobi", "seidel"];
const COLORS = { jacobi: "#257de0", seidel: "#f47230" };
// One warm ramp, light (cold) to dark (hot).
const RAMP = [[0, "#fff3dc"], [0.25, "#fdc877"], [0.5, "#f58a3c"], [0.75, "#cc3f2a"], [1, "#6b1020"]];

function readLang() {
  try { if (TEXT[localStorage.lang]) return localStorage.lang; } catch {}
  return navigator.language.startsWith("tr") ? "tr" : "en";
}

const state = { lang: readLang(), edges: { ...DEFAULTS }, method: "gauss", tol: 1e-6, point: 0, iter: 0, gaussStep: 0 };
let model; // system, results and analysis for the current edges
let timer = null;

/* ---------- text and math ---------- */
const t = (key, vars = {}) =>
  Object.entries(vars).reduce((s, [k, v]) => s.replaceAll(`{${k}}`, v), TEXT[state.lang][key]);

function tex(src, display = false) {
  const el = document.createElement(display ? "div" : "span");
  if (window.katex) katex.render(src, el, { displayMode: display, throwOnError: false });
  else el.textContent = src;
  return el;
}

// Text with $math$ parts, as DOM nodes.
function rich(el, str) {
  el.replaceChildren(...str.split("$").map((part, i) => (i % 2 ? tex(part) : document.createTextNode(part))));
  return el;
}
const para = (str) => rich(document.createElement("p"), str);

const fix = (v, d = 2) => {
  const s = v.toFixed(d);
  return Number(s) === 0 ? (0).toFixed(d) : s; // avoid "-0.00"
};
const short = (v) => String(Number(v.toFixed(4)) || 0);
const sci = (v) => (v === 0 ? "0" : v.toExponential(2));

function table(head, rows, className = "") {
  const tb = document.createElement("table");
  tb.className = className;
  const line = (cells, tag, parent) => {
    const tr = parent.insertRow();
    for (const c of cells) {
      const cell = document.createElement(tag);
      if (c instanceof Node) cell.append(c);
      else if (c && typeof c === "object") { cell.append(c.v); cell.className = c.cls || ""; }
      else cell.textContent = c;
      tr.append(cell);
    }
    return tr;
  };
  line(head, "th", tb.createTHead());
  const body = tb.createTBody();
  rows.forEach((r) => line(r, "td", body));
  return tb;
}

/* ---------- model ---------- */
function compute() {
  const sys = Solver.buildSystem(state.edges);
  const opts = { tol: state.tol };
  model = {
    ...sys,
    gauss: Solver.gauss(sys.A, sys.b),
    jacobi: Solver.jacobi(sys.A, sys.b, opts),
    seidel: Solver.gaussSeidel(sys.A, sys.b, opts),
    check: Solver.analyse(sys.A),
  };
  state.iter = model[state.method].iterations ?? 0;
}

const shownX = () => (state.method === "gauss" ? model.gauss.x : model[state.method].history[state.iter].x);

// 5x5 grid of the plate including its edges.
function fullGrid(x) {
  const { top, bottom, left, right } = state.edges;
  const mid = (a, b) => (a + b) / 2;
  const row = (i) => [left, x[3 * i], x[3 * i + 1], x[3 * i + 2], right];
  return [
    [mid(top, left), top, top, top, mid(top, right)],
    row(0), row(1), row(2),
    [mid(bottom, left), bottom, bottom, bottom, mid(bottom, right)],
  ];
}

function range() {
  const v = Object.values(state.edges);
  const lo = Math.min(...v), hi = Math.max(...v);
  return lo === hi ? [lo - 1, hi + 1] : [lo, hi];
}

/* ---------- plate ---------- */
const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
const STOPS = RAMP.map(([p, c]) => [p, rgb(c)]);
function heatColor(f) {
  f = Math.min(1, Math.max(0, f));
  let i = 1;
  while (STOPS[i][0] < f) i++;
  const [p0, c0] = STOPS[i - 1], [p1, c1] = STOPS[i];
  const s = (f - p0) / (p1 - p0);
  return c0.map((c, k) => c + s * (c1[k] - c));
}

function drawPlate() {
  const x = shownX();
  const g = fullGrid(x);
  const [lo, hi] = range();
  const cv = $("heat"), ctx = cv.getContext("2d");
  const size = cv.width, img = ctx.createImageData(size, size);
  for (let py = 0; py < size; py++) {
    for (let px = 0; px < size; px++) {
      const u = (px / (size - 1)) * 4, v = (py / (size - 1)) * 4;
      const j = Math.min(3, Math.floor(u)), i = Math.min(3, Math.floor(v));
      const a = u - j, c = v - i;
      const val = (1 - c) * ((1 - a) * g[i][j] + a * g[i][j + 1]) + c * ((1 - a) * g[i + 1][j] + a * g[i + 1][j + 1]);
      img.data.set([...heatColor((val - lo) / (hi - lo)), 255], 4 * (py * size + px));
    }
  }
  ctx.putImageData(img, 0, 0);
  $("lo").textContent = `${short(lo)} °C`;
  $("hi").textContent = `${short(hi)} °C`;

  $("plate").querySelectorAll("button").forEach((btn, k) => {
    btn.lastChild.textContent = fix(x[k]);
    btn.setAttribute("aria-pressed", k === state.point);
  });
  drawSurface(g, x, lo, hi);
}

const FONT = { family: 'system-ui, -apple-system, "Segoe UI", sans-serif', size: 13, color: "#5a646d" };
const CONFIG = { displayModeBar: false, responsive: true, scrollZoom: false };

function drawSurface(g, x, lo, hi) {
  if (!window.Plotly) { $("surface").textContent = t("noPlot"); return; }
  const pos = [0, 1, 2, 3, 4];
  // Iterations start from 0, so the axis has to include it.
  const all = state.method === "gauss" ? [lo, hi] : [lo, hi, 0];
  const zlo = Math.min(...all), zhi = Math.max(...all), pad = (zhi - zlo) * 0.04;
  const axis = (a, b) => ({ title: "", tickvals: [0, 4], ticktext: [a, b], range: [0, 4], showspikes: false, gridcolor: "#dce1e5" });
  Plotly.react("surface", [
    {
      type: "surface", x: pos, y: [4, 3, 2, 1, 0], z: g, cmin: lo, cmax: hi, colorscale: RAMP, showscale: false,
      contours: { x: { highlight: false }, y: { highlight: false }, z: { highlight: false } },
      hovertemplate: "%{z:.2f} °C<extra></extra>",
    },
    {
      type: "scatter3d", mode: "markers",
      x: x.map((_, k) => (k % 3) + 1), y: x.map((_, k) => 3 - Math.floor(k / 3)),
      z: x.map((v) => v + (zhi - zlo) * 0.03), // lifted slightly so the surface does not hide the markers
      marker: { size: x.map((_, k) => (k === state.point ? 9 : 5)), color: "#191d21", line: { color: "#fff", width: 2 } },
      text: x.map((v, k) => `T${k + 1} = ${fix(v)} °C`), hovertemplate: "%{text}<extra></extra>",
    },
  ], {
    margin: { l: 0, r: 0, t: 0, b: 0 }, font: FONT, showlegend: false, uirevision: "keep",
    paper_bgcolor: "rgba(0,0,0,0)",
    scene: {
      xaxis: axis(t("left"), t("right")), yaxis: axis(t("bottom"), t("top")),
      zaxis: { title: { text: t("temp") }, range: [zlo - pad, zhi + pad], showspikes: false, gridcolor: "#dce1e5" },
      aspectratio: { x: 1, y: 1, z: 0.75 }, camera: { eye: { x: -1.35, y: -1.6, z: 1.35 }, center: { x: 0, y: 0, z: -0.12 } },
    },
  }, CONFIG);
}

/* ---------- grid to matrix ---------- */
function drawMatrix() {
  const k = state.point, i = Math.floor(k / 3), j = k % 3;
  const edgeName = (e) => `T_{\\text{${t(e)}}}`;
  const near = [
    i > 0 ? `T_${k - 2}` : edgeName("top"),
    i < 2 ? `T_${k + 4}` : edgeName("bottom"),
    j > 0 ? `T_${k}` : edgeName("left"),
    j < 2 ? `T_${k + 2}` : edgeName("right"),
  ];
  const touching = model.sides[k];
  const unknown = near.filter((s) => !s.includes("text"));
  const num = (v) => (v < 0 ? `(${short(v)})` : short(v));

  let rhs = "0";
  if (touching.length) {
    rhs = touching.map(edgeName).join(" + ");
    if (touching.length > 1) rhs += ` = ${touching.map((e) => num(state.edges[e])).join(" + ")}`;
    rhs += ` = ${short(model.b[k])}`;
  }
  const parts = [
    para(t("before", { k: k + 1 })),
    tex(`4T_${k + 1} - ${near.join(" - ")} = 0`, true),
    para(t("after", { k: k + 1 })),
    tex(`4T_${k + 1} - ${unknown.join(" - ")} = ${rhs}`, true),
  ];
  if (!touching.length) parts.push(para(t("noEdge")));
  $("derive").replaceChildren(...parts);
  document.querySelectorAll("#points button").forEach((b, n) => b.setAttribute("aria-pressed", n === k));

  const head = ["", ...model.A.map((_, n) => tex(`T_${n + 1}`)), { v: tex("\\mathbf{x}"), cls: "sep" }, { v: tex("\\mathbf{b}"), cls: "sep" }];
  const rows = model.A.map((row, r) => [
    `${t("row")} ${r + 1}`,
    ...row.map((a, c) => ({ v: short(a), cls: a === 0 ? "zero" : r === c ? "diag" : "" })),
    { v: tex(`T_${r + 1}`), cls: "sep" },
    { v: short(model.b[r]), cls: "sep" },
  ]);
  const tb = table(head, rows, "matrix");
  [...tb.tBodies[0].rows].forEach((tr, r) => {
    tr.dataset.row = r;
    tr.classList.toggle("on", r === k);
    tr.onclick = () => selectPoint(r);
  });
  $("system").replaceChildren(tb);
}

function selectPoint(k) {
  state.point = k;
  drawPlate();
  drawMatrix();
}

/* ---------- convergence condition ---------- */
function drawCheck() {
  const c = model.check;
  const sum = "\\sum_{j\\ne i}|a_{ij}|";
  $("dominance").replaceChildren(table(
    [t("row"), tex("|a_{ii}|"), tex(sum), ""],
    c.rows.map((r, i) => [i + 1, short(r.diag), short(r.off), t(r.strict ? "strict" : r.weak ? "equal" : "fails")]),
  ));
  [...$("dominance").querySelectorAll("tbody tr")].forEach((tr, i) => tr.classList.toggle("on", !c.rows[i].strict));

  const weakRows = c.rows.flatMap((r, i) => (r.strict ? [] : [i + 1])).join(", ");
  const rhoOk = c.rhoJacobi < 1 && c.rhoSeidel < 1;
  const items = [
    [c.strictAll, "cStrict", c.strictAll ? t("dStrictYes") : t("dStrictNo", { r: weakRows })],
    [c.irreduciblyDominant, "cIrr", t("dIrr")],
    [c.spd, "cSpd", t("dSpd")],
    [rhoOk, "cRho", t("dRho", { j: c.rhoJacobi.toFixed(4), g: c.rhoSeidel.toFixed(4) })],
  ];
  $("checks").replaceChildren(...items.map(([ok, name, detail]) => {
    const li = document.createElement("li");
    const b = document.createElement("b");
    const mark = document.createElement("span");
    mark.className = ok ? "yes" : "no";
    mark.textContent = ok ? `✓ ${t("yes")}` : `✗ ${t("no")}`;
    b.append(`${t(name)}: `, mark);
    li.append(b, rich(document.createElement("span"), detail));
    return li;
  }));
  rich($("verdict"), t(rhoOk ? "verdictYes" : "verdictNo"));
}

/* ---------- solution steps ---------- */
function drawSolve() {
  const m = state.method, isGauss = m === "gauss";
  $("h-solve").textContent = t("hSolve", { m: t(m) });
  rich($("solve-text"), t(`${m}Text`));
  const formulas = {
    gauss: "m_{ik} = \\frac{a_{ik}}{a_{kk}}, \\qquad R_i \\leftarrow R_i - m_{ik}\\,R_k",
    jacobi: "x_i^{(k+1)} = \\frac{1}{a_{ii}}\\Bigl(b_i - \\sum_{j\\ne i} a_{ij}\\,x_j^{(k)}\\Bigr)",
    seidel: "x_i^{(k+1)} = \\frac{1}{a_{ii}}\\Bigl(b_i - \\sum_{j<i} a_{ij}\\,x_j^{(k+1)} - \\sum_{j>i} a_{ij}\\,x_j^{(k)}\\Bigr)",
  };
  $("solve-formula").replaceChildren(tex(formulas[m], true));
  $("gauss-player").hidden = $("gauss-note").hidden = !isGauss;
  $("solve-table").classList.toggle("tall", !isGauss);
  if (isGauss) drawGauss();
  else drawIterations();
}

function drawGauss() {
  const { steps, x } = model.gauss;
  const last = steps.length - 1;
  const s = steps[state.gaussStep];
  $("gauss-out").textContent = t("stepOf", { k: state.gaussStep, n: last });
  $("prev").disabled = state.gaussStep === 0;
  $("next").disabled = state.gaussStep === last;

  const note = $("gauss-note");
  if (s.k < 0) rich(note, t("g0"));
  else {
    const swap = s.pivotRow === s.k ? t("gNoSwap", { k: s.k + 1 }) : t("gSwap", { k: s.k + 1, p: s.pivotRow + 1 });
    const mult = s.multipliers.map(({ row, m }) => `$m_{${row + 1}${s.k + 1}}=${fix(m, 4)}$`).join(",  ");
    rich(note, `${swap} ${t("gMult")} ${mult}`);
  }

  const cell = (v) => (Math.abs(v) < 1e-12 ? "0" : Number.isInteger(v) ? String(v) : fix(v, 3));
  const out = [table(
    ["", ...s.A.map((_, n) => tex(`T_${n + 1}`)), { v: tex("\\mathbf{b}"), cls: "sep" }],
    s.A.map((row, r) => [
      `${t("row")} ${r + 1}`,
      ...row.map((a, c) => ({ v: cell(a), cls: r === s.k && c === s.k ? "pivot" : Math.abs(a) < 1e-12 ? "zero" : "" })),
      { v: cell(s.b[r]), cls: "sep" },
    ]), "matrix")];
  if (state.gaussStep === last) {
    const p = para(t("gLast"));
    p.style.marginTop = "14px";
    out.push(p, table(x.map((_, n) => tex(`T_${n + 1}`)), [x.map((v) => fix(v, 4))]));
  }
  $("solve-table").replaceChildren(...out);
}

function drawIterations() {
  const { history } = model[state.method];
  $("solve-table").replaceChildren(table(
    [tex("k"), ...history[0].x.map((_, n) => tex(`T_${n + 1}`)), tex("\\|\\mathbf{x}^{(k)}-\\mathbf{x}^{(k-1)}\\|_\\infty")],
    history.map((h, k) => [k, ...h.x.map((v) => fix(v, 4)), h.diff === null ? "–" : sci(h.diff)]),
  ));
  markIteration();
}

function markIteration() {
  const { iterations } = model[state.method];
  $("iter").max = iterations;
  $("iter").value = state.iter;
  $("iter-out").textContent = t("iteration", { k: state.iter, n: iterations });
  $("solve-table").querySelectorAll("tbody tr").forEach((tr, k) => tr.classList.toggle("on", k === state.iter));
}

function setIteration(k) {
  state.iter = k;
  drawPlate();
  markIteration();
}

function stopPlay() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = t("play");
}

function togglePlay() {
  if (timer) return stopPlay();
  const n = model[state.method].iterations;
  if (state.iter >= n) setIteration(0);
  $("play").textContent = t("pause");
  timer = setInterval(() => {
    setIteration(state.iter + 1);
    if (state.iter >= n) stopPlay();
  }, 250);
}

/* ---------- comparison ---------- */
function drawCompare() {
  const { A, b } = model, ref = model.gauss.x;
  $("compare").replaceChildren(table(
    [t("method"), t("thIter"), t("thRes"), t("thDiff")],
    METHODS.map((m) => {
      const r = model[m];
      return [
        t(m),
        m === "gauss" ? t("direct") : r.converged ? r.iterations : t("notConv"),
        sci(Solver.normInf(Solver.residual(A, r.x, b))),
        m === "gauss" ? "–" : sci(Solver.normInf(r.x.map((v, i) => v - ref[i]))),
      ];
    }),
  ));
  $("chart-note").textContent = t("chartNote", {
    tol: $("tol").selectedOptions[0].textContent, j: model.jacobi.iterations, g: model.seidel.iterations,
  });

  if (!window.Plotly) { $("chart").textContent = t("noPlot"); return; }
  const exp = { exponentformat: "power", gridcolor: "#e7e7e7", zeroline: false, linecolor: "#c2c2c2" };
  Plotly.react("chart", ["jacobi", "seidel"].map((m) => {
    const h = model[m].history.slice(1);
    return {
      name: t(m), mode: "lines", line: { color: COLORS[m], width: 2 },
      x: h.map((_, k) => k + 1), y: h.map((e) => e.diff || null), hovertemplate: "%{y:.2e}",
    };
  }), {
    margin: { l: 70, r: 10, t: 36, b: 48 }, font: FONT, hovermode: "x unified",
    legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom" },
    xaxis: { title: { text: t("chartX") }, rangemode: "tozero", gridcolor: "#e7e7e7", zeroline: false, fixedrange: true },
    yaxis: { ...exp, title: { text: t("chartY") }, type: "log", dtick: 2, fixedrange: true },
  }, CONFIG);
}

/* ---------- wiring ---------- */
function drawAll() {
  stopPlay();
  document.documentElement.lang = state.lang;
  document.title = t("title");
  document.querySelectorAll("[data-t]").forEach((el) => rich(el, t(el.dataset.t)));
  document.querySelectorAll("#lang button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.lang === state.lang));
  document.querySelectorAll("#method button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.method === state.method));
  $("iter").setAttribute("aria-label", t("thIter"));
  $("points").setAttribute("aria-label", t("point"));
  $("player").hidden = state.method === "gauss";
  drawPlate();
  drawMatrix();
  drawCheck();
  drawSolve();
  drawCompare();
  showError();
}

const inputsValid = () => EDGES.every((e) => $(e).value !== "" && $(e).checkValidity());
function showError() { $("error").textContent = inputsValid() ? "" : t("invalid"); }

function update() {
  compute();
  drawAll();
}

function init() {
  for (let k = 0; k < 9; k++) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.style.left = `${25 * ((k % 3) + 1)}%`;
    btn.style.top = `${25 * (Math.floor(k / 3) + 1)}%`;
    const name = document.createElement("small");
    name.textContent = `T${k + 1}`;
    btn.append(name, document.createElement("span"));
    btn.onclick = () => selectPoint(k);
    $("plate").append(btn);

    const pick = document.createElement("button");
    pick.type = "button";
    pick.append(tex(`T_${k + 1}`));
    pick.onclick = () => selectPoint(k);
    $("points").append(pick);
  }
  $("ramp").style.background = `linear-gradient(to right, ${RAMP.map(([p, c]) => `${c} ${p * 100}%`).join(", ")})`;
  $("stencil").replaceChildren(tex("4T_{i,j} - T_{i-1,j} - T_{i+1,j} - T_{i,j-1} - T_{i,j+1} = 0", true));

  for (const e of EDGES) {
    $(e).value = state.edges[e];
    $(e).oninput = () => {
      if (!inputsValid()) return showError();
      for (const s of EDGES) state.edges[s] = Number($(s).value);
      update();
    };
  }
  $("reset").onclick = () => {
    state.edges = { ...DEFAULTS };
    for (const e of EDGES) $(e).value = DEFAULTS[e];
    update();
  };
  $("tol").onchange = () => { state.tol = Number($("tol").value); update(); };
  $("method").onclick = (ev) => {
    const b = ev.target.closest("button");
    if (b) { state.method = b.dataset.method; update(); }
  };
  $("lang").onclick = (ev) => {
    const b = ev.target.closest("button");
    if (!b) return;
    state.lang = b.dataset.lang;
    try { localStorage.lang = state.lang; } catch {}
    drawAll();
  };
  $("play").onclick = togglePlay;
  $("iter").oninput = () => { stopPlay(); setIteration(Number($("iter").value)); };
  $("prev").onclick = () => { state.gaussStep--; drawGauss(); };
  $("next").onclick = () => { state.gaussStep++; drawGauss(); };
  state.tol = Number($("tol").value);
  update();
}

init();
