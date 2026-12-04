/* Fit the stat half of HCSR: how many goals of team scoring and conceding
 * one standard deviation of each statistic is worth.
 *
 * Rows are team-games, two per game, one per team's goals SCORED. A team's
 * scoring is its own players' offence minus the opponent's defence, so a
 * row's inputs are [own players' summed z-scores, −opponent's] and one ridge
 * fit returns offence and defence weights together. Goal difference is
 * scoring minus conceding, so offence + defence is exactly what a single
 * goal-difference fit would give: splitting costs nothing. */

import { ridge } from "./ridge.js";
import { FEATURES, regulationFeature, regulationGoals } from "./model.js";

/** Train a model.
 *  `lines`: every player-game line (the standardisation uses all of them).
 *  `games`: [{ homeGoals, awayGoals, duration_sec, overtime, home: [line], away: [line] }];
 *  games with fewer than two players a side are skipped.
 *  Returns { model, heldOutR2, games } — the model in model/hcsr-model.json's shape. */
export function trainModel({ lines, games, lambda = 30, folds = 8, trainedOn = [] }) {
  const names = Object.keys(FEATURES);
  const usable = games.filter((g) => g.home.length >= 2 && g.away.length >= 2);

  /* standardise each statistic over every player-game it was recorded for */
  const mean = {};
  const sd = {};
  for (const name of names) {
    const vals = lines.map((l) => regulationFeature(name, l)).filter((v) => v !== null);
    const mu = vals.reduce((a, b) => a + b, 0) / vals.length;
    mean[name] = mu;
    sd[name] = Math.sqrt(vals.reduce((a, v) => a + (v - mu) ** 2, 0) / vals.length) || 1;
  }
  const z = (l) =>
    names.map((n) => {
      const v = regulationFeature(n, l);
      return v === null ? 0 : (v - mean[n]) / sd[n];
    });
  const F = names.length;
  const side = (ls) => ls.map(z).reduce((acc, v) => acc.map((x, i) => x + v[i]), new Array(F).fill(0));
  const goalsFor = usable.flatMap((g) => [regulationGoals(g.homeGoals, g), regulationGoals(g.awayGoals, g)]);
  const muGF = goalsFor.reduce((a, b) => a + b, 0) / goalsFor.length;

  const X = [];
  const y = [];
  for (const g of usable) {
    const h = side(g.home);
    const a = side(g.away);
    X.push([...h, ...a.map((v) => -v)]);
    y.push(regulationGoals(g.homeGoals, g) - muGF);
    X.push([...a, ...h.map((v) => -v)]);
    y.push(regulationGoals(g.awayGoals, g) - muGF);
  }

  /* how well it predicts games it hasn't seen: a sanity figure, not a goal */
  let sse = 0;
  let sst = 0;
  for (let f = 0; f < folds; f++) {
    const tr = X.map((_, i) => i).filter((i) => Math.floor(i / 2) % folds !== f);
    const te = X.map((_, i) => i).filter((i) => Math.floor(i / 2) % folds === f);
    const b = ridge(tr.map((i) => X[i]), tr.map((i) => y[i]), lambda);
    for (const i of te) {
      const p = X[i].reduce((s, x, k) => s + x * b[k], 0);
      sse += (y[i] - p) ** 2;
      sst += y[i] ** 2;
    }
  }

  const both = ridge(X, y, lambda);
  const betaOff = both.slice(0, F);
  const betaDef = both.slice(F);
  const round = (v) => +v.toFixed(6);
  const model = {
    trainedOn,
    games: usable.length,
    lambda,
    features: names,
    mean: Object.fromEntries(names.map((n) => [n, round(mean[n])])),
    sd: Object.fromEntries(names.map((n) => [n, round(sd[n])])),
    /* goals a game of team scoring per +1 sd of the statistic */
    beta_off: Object.fromEntries(names.map((n, i) => [n, round(betaOff[i])])),
    /* goals a game kept off what the team concedes per +1 sd */
    beta_def: Object.fromEntries(names.map((n, i) => [n, round(betaDef[i])])),
    /* offence + defence: goal difference per +1 sd */
    beta: Object.fromEntries(names.map((n, i) => [n, round(betaOff[i] + betaDef[i])])),
  };
  return { model, heldOutR2: 1 - sse / sst, games: usable.length };
}
