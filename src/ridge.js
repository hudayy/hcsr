/* Ridge regression, small and dependency-free.

   Solves (XᵀWX + λI)β = XᵀWy by Cholesky. The problems here are a few
   hundred rows by a few dozen columns, so there is nothing to gain from
   a library — and a native one would be one more thing to build on a
   box whose Node ABI has already bitten this project once.

   Columns are expected to be on comparable scales (standardise first);
   λ penalises every coefficient equally, and no intercept is fitted —
   callers that want one add a column of ones and accept it being
   penalised, or centre y. */

/** Solve a symmetric positive-definite system A x = b. */
export function solveSPD(A, b) {
  const n = b.length;
  const L = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = A[i][j];
      for (let k = 0; k < j; k++) sum -= L[i][k] * L[j][k];
      if (i === j) {
        if (sum <= 1e-12) throw new Error("matrix is not positive definite");
        L[i][i] = Math.sqrt(sum);
      } else {
        L[i][j] = sum / L[j][j];
      }
    }
  }
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= L[i][k] * y[k];
    y[i] = s / L[i][i];
  }
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let s = y[i];
    for (let k = i + 1; k < n; k++) s -= L[k][i] * x[k];
    x[i] = s / L[i][i];
  }
  return Array.from(x);
}

/** β minimising Σ wᵢ(yᵢ − xᵢ·β)² + λ‖β − prior‖². `prior` defaults to
 *  zero: shrink toward nothing, or toward a vector you already believe. */
export function ridge(X, y, lambda, { weights = null, prior = null } = {}) {
  const n = X.length;
  const p = n ? X[0].length : 0;
  const A = Array.from({ length: p }, () => new Float64Array(p));
  const b = new Float64Array(p);
  for (let i = 0; i < n; i++) {
    const w = weights ? weights[i] : 1;
    const row = X[i];
    for (let a = 0; a < p; a++) {
      const xa = row[a];
      if (xa === 0) continue;
      b[a] += w * xa * y[i];
      for (let c = 0; c <= a; c++) A[a][c] += w * xa * row[c];
    }
  }
  for (let a = 0; a < p; a++) {
    for (let c = 0; c < a; c++) A[c][a] = A[a][c];
    A[a][a] += lambda;
    if (prior) b[a] += lambda * prior[a];
  }
  return solveSPD(A, Array.from(b));
}
