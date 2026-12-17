/*
 * Numerical methods for the 3x3 interior grid (9 unknowns).
 * No library is used here: every method is written out by hand.
 *
 * Unknowns are numbered row by row, from the top-left:
 *
 *            top
 *        T1  T2  T3
 *  left  T4  T5  T6  right
 *        T7  T8  T9
 *           bottom
 */
const Solver = (() => {
  const N = 3;

  const clone = (M) => M.map((row) => row.slice());
  const normInf = (v) => v.reduce((m, x) => Math.max(m, Math.abs(x)), 0);
  const matVec = (A, x) => A.map((row) => row.reduce((s, a, j) => s + a * x[j], 0));
  const residual = (A, x, b) => matVec(A, x).map((v, i) => b[i] - v);

  /* Build Ax = b from 4T(i,j) - (four neighbours) = boundary contribution. */
  function buildSystem({ top, bottom, left, right }) {
    const size = N * N;
    const A = Array.from({ length: size }, () => Array(size).fill(0));
    const b = Array(size).fill(0);
    const sides = []; // which plate edges touch each point

    for (let i = 0; i < N; i++) {
      for (let j = 0; j < N; j++) {
        const k = i * N + j;
        const touching = [];
        A[k][k] = 4;

        // A neighbour is either another unknown (goes into A)
        // or a known boundary temperature (moves to the right, into b).
        if (i > 0) A[k][k - N] = -1;
        else { b[k] += top; touching.push("top"); }
        if (i < N - 1) A[k][k + N] = -1;
        else { b[k] += bottom; touching.push("bottom"); }
        if (j > 0) A[k][k - 1] = -1;
        else { b[k] += left; touching.push("left"); }
        if (j < N - 1) A[k][k + 1] = -1;
        else { b[k] += right; touching.push("right"); }

        sides.push(touching);
      }
    }
    return { A, b, sides };
  }

  /* Gaussian elimination with partial pivoting + back substitution. */
  function gauss(A0, b0) {
    const n = b0.length;
    const A = clone(A0);
    const b = b0.slice();
    const steps = [{ A: clone(A), b: b.slice(), k: -1, pivotRow: -1, multipliers: [] }];
    let swaps = 0;

    for (let k = 0; k < n - 1; k++) {
      // Partial pivoting: largest |entry| in column k, on or below the diagonal.
      let p = k;
      for (let i = k + 1; i < n; i++) {
        if (Math.abs(A[i][k]) > Math.abs(A[p][k])) p = i;
      }
      if (Math.abs(A[p][k]) < 1e-14) throw new Error("Singular matrix");
      if (p !== k) {
        [A[k], A[p]] = [A[p], A[k]];
        [b[k], b[p]] = [b[p], b[k]];
        swaps++;
      }

      const multipliers = [];
      for (let i = k + 1; i < n; i++) {
        const m = A[i][k] / A[k][k];
        if (m === 0) continue;
        multipliers.push({ row: i, m });
        A[i][k] = 0;
        for (let j = k + 1; j < n; j++) A[i][j] -= m * A[k][j];
        b[i] -= m * b[k];
      }
      steps.push({ A: clone(A), b: b.slice(), k, pivotRow: p, multipliers });
    }
    if (Math.abs(A[n - 1][n - 1]) < 1e-14) throw new Error("Singular matrix");

    const x = Array(n).fill(0);
    for (let i = n - 1; i >= 0; i--) {
      let s = b[i];
      for (let j = i + 1; j < n; j++) s -= A[i][j] * x[j];
      x[i] = s / A[i][i];
    }
    return { x, steps, swaps };
  }

  /*
   * Jacobi and Gauss-Seidel differ in one place only:
   * Jacobi reads the previous iterate, Gauss-Seidel reads values already updated.
   * Stops when ||x(k) - x(k-1)||inf < tol.
   */
  function iterate(A, b, { tol = 1e-6, maxIter = 500, seidel = false } = {}) {
    const n = b.length;
    let x = Array(n).fill(0);
    const history = [{ x: x.slice(), diff: null, res: normInf(residual(A, x, b)) }];
    let converged = false;

    for (let k = 1; k <= maxIter && !converged; k++) {
      const old = x.slice();
      const source = seidel ? x : old;
      const next = seidel ? x : Array(n);
      for (let i = 0; i < n; i++) {
        let s = b[i];
        for (let j = 0; j < n; j++) if (j !== i) s -= A[i][j] * source[j];
        next[i] = s / A[i][i];
      }
      x = next;
      const diff = normInf(x.map((v, i) => v - old[i]));
      history.push({ x: x.slice(), diff, res: normInf(residual(A, x, b)) });
      converged = diff < tol;
    }
    return { x: x.slice(), history, converged, iterations: history.length - 1 };
  }

  const jacobi = (A, b, opts = {}) => iterate(A, b, { ...opts, seidel: false });
  const gaussSeidel = (A, b, opts = {}) => iterate(A, b, { ...opts, seidel: true });

  /*
   * Spectral radius of an iteration matrix B, by the power method on B^2.
   * B^2 is used because Jacobi's matrix has eigenvalues in +/- pairs, for which
   * the plain power method oscillates. With b = 0, one sweep maps x to Bx.
   */
  function spectralRadius(A, seidel) {
    const n = A.length;
    const sweep = (v) => {
      const out = v.slice();
      const src = seidel ? out : v;
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let j = 0; j < n; j++) if (j !== i) s -= A[i][j] * src[j];
        out[i] = s / A[i][i];
      }
      return out;
    };
    let v = Array(n).fill(1);
    let rho = 0;
    for (let k = 0; k < 200; k++) {
      const w = sweep(sweep(v));
      const len = normInf(w);
      if (len === 0) return 0;
      rho = Math.sqrt(len / normInf(v));
      v = w.map((t) => t / len);
    }
    return rho;
  }

  /* Examine the actual matrix rather than assuming convergence. */
  function analyse(A) {
    const n = A.length;
    const rows = A.map((row, i) => {
      const diag = Math.abs(row[i]);
      const off = row.reduce((s, a, j) => (j === i ? s : s + Math.abs(a)), 0);
      return { diag, off, strict: diag > off, weak: diag >= off };
    });

    // Irreducible <=> the graph of nonzero entries is strongly connected.
    const reach = (edge) => {
      const seen = new Set([0]);
      const stack = [0];
      while (stack.length) {
        const i = stack.pop();
        for (let j = 0; j < n; j++) {
          if (!seen.has(j) && edge(i, j)) { seen.add(j); stack.push(j); }
        }
      }
      return seen.size === n;
    };
    const irreducible = reach((i, j) => A[i][j] !== 0) && reach((i, j) => A[j][i] !== 0);

    const symmetric = A.every((row, i) => row.every((a, j) => a === A[j][i]));

    // Symmetric + Cholesky succeeds <=> symmetric positive definite.
    let spd = symmetric;
    const L = Array.from({ length: n }, () => Array(n).fill(0));
    for (let i = 0; i < n && spd; i++) {
      for (let j = 0; j <= i; j++) {
        let s = A[i][j];
        for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
        if (i === j) {
          if (s <= 0) { spd = false; break; }
          L[i][i] = Math.sqrt(s);
        } else L[i][j] = s / L[j][j];
      }
    }

    const strictAll = rows.every((r) => r.strict);
    const weakAll = rows.every((r) => r.weak);
    const someStrict = rows.some((r) => r.strict);
    return {
      rows, strictAll, weakAll, someStrict, irreducible, symmetric, spd,
      irreduciblyDominant: weakAll && someStrict && irreducible,
      rhoJacobi: spectralRadius(A, false),
      rhoSeidel: spectralRadius(A, true),
    };
  }

  /*
   * Smooth picture of the plate: thin-plate spline RBF interpolation,
   *   s(p) = sum w_j phi(|p - p_j|) + c0 + c1 x + c2 y,   phi(r) = r^2 ln r,
   * the default kernel of SciPy's RBFInterpolator. It is used for drawing only.
   *
   * Nodes are the 9 computed points plus samples of the known edges. The result is
   * linear in the 13 inputs (9 temperatures, 4 edges), so one basis field per input
   * is computed once and later pictures are just weighted sums of those fields.
   */
  const RES = 61; // drawing grid is RES x RES, over coordinates 0..4
  let basis = null;

  function rbfBasis() {
    const nodes = []; // each node: position and its value in terms of the inputs
    const T = 0, TOP = 9, BOTTOM = 10, LEFT = 11, RIGHT = 12;
    for (let k = 0; k < 9; k++) nodes.push({ x: (k % 3) + 1, y: Math.floor(k / 3) + 1, of: [[T + k, 1]] });
    for (let s = 0.25; s < 4; s += 0.25) {
      nodes.push({ x: s, y: 0, of: [[TOP, 1]] }, { x: s, y: 4, of: [[BOTTOM, 1]] });
      nodes.push({ x: 0, y: s, of: [[LEFT, 1]] }, { x: 4, y: s, of: [[RIGHT, 1]] });
    }
    // A corner is the average of its two edges.
    nodes.push({ x: 0, y: 0, of: [[TOP, 0.5], [LEFT, 0.5]] }, { x: 4, y: 0, of: [[TOP, 0.5], [RIGHT, 0.5]] });
    nodes.push({ x: 0, y: 4, of: [[BOTTOM, 0.5], [LEFT, 0.5]] }, { x: 4, y: 4, of: [[BOTTOM, 0.5], [RIGHT, 0.5]] });

    const n = nodes.length;
    const phi = (r) => (r === 0 ? 0 : r * r * Math.log(r));
    const terms = (x, y) => [...nodes.map((p) => phi(Math.hypot(x - p.x, y - p.y))), 1, x, y];

    // [ Phi  P ] [w]   [values]     The diagonal of Phi is zero, so here
    // [ P^T  0 ] [c] = [  0   ]     partial pivoting really is necessary.
    const M = nodes.map((p) => terms(p.x, p.y));
    for (const row of [() => 1, (p) => p.x, (p) => p.y]) M.push([...nodes.map(row), 0, 0, 0]);

    const weights = Array.from({ length: 13 }, (_, input) => {
      const rhs = Array(n + 3).fill(0);
      nodes.forEach((p, i) => p.of.forEach(([k, share]) => { if (k === input) rhs[i] = share; }));
      return gauss(M, rhs).x;
    });

    const at = (i) => (4 * i) / (RES - 1);
    return Array.from({ length: RES }, (_, i) => Array.from({ length: RES }, (_, j) => {
      const row = terms(at(j), at(i));
      return weights.map((w) => w.reduce((s, v, k) => s + v * row[k], 0));
    }));
  }

  function smoothField(x, { top, bottom, left, right }) {
    basis ??= rbfBasis();
    const input = [...x, top, bottom, left, right];
    // RBF can overshoot the data by a few percent. Steady-state temperatures cannot
    // leave the range of the data (maximum principle), so the picture is clamped.
    const lo = Math.min(...input), hi = Math.max(...input);
    return basis.map((row) => row.map((b) => {
      const v = b.reduce((s, c, k) => s + c * input[k], 0);
      return Math.min(hi, Math.max(lo, v));
    }));
  }

  return { N, smoothField, buildSystem, gauss, jacobi, gaussSeidel, analyse, residual, normInf };
})();

if (typeof module !== "undefined") module.exports = Solver;
