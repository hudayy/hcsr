/* HCSR — how many goals a player is worth, per game, against an average
 * player in their division.
 *
 * Two sources of evidence, blended:
 *
 * 1. What the player does (the stat prior). The trained model (model.js)
 *    says how many goals of team scoring and conceding one standard
 *    deviation of each statistic is worth. Averaged over a player's games
 *    and shrunk toward average by PRIOR_SHRINK pseudo-games, it rates
 *    someone from their first game.
 *
 * 2. What happened when they played. Ridge regression over every game in
 *    the division, two rows a game, one per team's goals scored: a team's
 *    scoring is its players' offence minus the opponent's defence. The
 *    ridge pulls each rating toward the stat prior rather than toward zero,
 *    so results take over as games accumulate.
 *
 * A team's three players almost always play together, so results alone
 * can only tell teams apart; the prior is what separates team-mates.
 * Offensive + defensive = HCSR, exactly. The division's average player
 * is zero by construction. */

import { ridge } from "./ridge.js";
import { MODEL, regulationFeature, regulationGoals, rawLine, playerOf } from "./model.js";

/** Pseudo-games of average play added to a player's own. */
export const PRIOR_SHRINK = 2;
/** How hard ratings are pulled toward the stat prior. */
export const APM_LAMBDA = 16;

const mean = (a) => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : 0);

/* The design matrix for the results: one row per team per game, for the
   goals it SCORED — its own players' offence minus the opponent's defence. */
function resultRows(played, at, U, goalsBase) {
  const X = [];
  const y = [];
  for (const g of played) {
    const home = new Array(2 * U).fill(0);
    const away = new Array(2 * U).fill(0);
    for (const l of g.home) {
      home[at.get(playerOf(l))] += 1;
      away[U + at.get(playerOf(l))] -= 1;
    }
    for (const l of g.away) {
      away[at.get(playerOf(l))] += 1;
      home[U + at.get(playerOf(l))] -= 1;
    }
    X.push(home, away);
    y.push(regulationGoals(g.homeGoals, g) - goalsBase, regulationGoals(g.awayGoals, g) - goalsBase);
  }
  return { X, y };
}

/** The division fit with its parts kept, for the rating and for
 *  walk-throughs. `games`: [{ homeGoals, awayGoals, duration_sec, overtime,
 *  home: [line], away: [line] }]. Returns null when nobody played. */
export function rateDivisionParts(games, { priorShrink = PRIOR_SHRINK, model = MODEL, lambda = APM_LAMBDA } = {}) {
  const F = model.features.length;
  const betaOff = model.features.map((f) => model.beta_off[f]);
  const betaDef = model.features.map((f) => model.beta_def[f]);
  /* player → { n, z, raw, rawN }: games, summed standardised features, and
     the raw feature sums over the games each was recorded for */
  const stat = new Map();
  for (const g of games) {
    for (const l of [...g.home, ...g.away]) {
      const p = playerOf(l);
      const s = stat.get(p) ?? { n: 0, z: new Array(F).fill(0), raw: new Array(F).fill(0), rawN: new Array(F).fill(0) };
      s.n += 1;
      for (let f = 0; f < F; f++) {
        const v = regulationFeature(model.features[f], l);
        if (v !== null) {
          s.raw[f] += v;
          s.rawN[f] += 1;
          s.z[f] += (v - model.mean[model.features[f]]) / (model.sd[model.features[f]] || 1);
        } /* not recorded → an average value → a zero standard figure */
      }
      stat.set(p, s);
    }
  }
  if (stat.size === 0) return null;
  const players = [...stat.keys()];
  const U = players.length;

  /* the style prior: summed contributions, shrunk toward average, then
     centred so the division's average player is exactly zero */
  const shrunk = (beta) =>
    players.map((p) => {
      const s = stat.get(p);
      let sum = 0;
      for (let f = 0; f < F; f++) sum += s.z[f] * beta[f];
      return sum / (s.n + priorShrink);
    });
  const centred = (v) => {
    const c = mean(v);
    return { value: v.map((x) => x - c), offset: c };
  };
  const rawOff = shrunk(betaOff);
  const rawDef = shrunk(betaDef);
  const { value: priorOff, offset: offCentre } = centred(rawOff);
  const { value: priorDef, offset: defCentre } = centred(rawDef);

  const at = new Map(players.map((p, i) => [p, i]));
  const played = games.filter((g) => g.home.length && g.away.length);
  const meanGoals = played.length
    ? mean(played.flatMap((g) => [regulationGoals(g.homeGoals, g), regulationGoals(g.awayGoals, g)]))
    : 0;
  const { X, y } = resultRows(played, at, U, meanGoals);
  const prior = [...priorOff, ...priorDef];
  const rating = X.length ? ridge(X, y, lambda, { prior }) : prior;

  return { players, users: players, at, stat, rawOff, rawDef, priorOff, priorDef, offCentre, defCentre, rating, meanGoals, priorShrink, model };
}

/** Everyone's rating in one division's games:
 *  Map(player → { hcsr, off, def, games }). `off` is goals a game added to
 *  their team's scoring, `def` goals a game kept off what it concedes. */
export function rateDivision(games, options = {}) {
  const fit = rateDivisionParts(games, options);
  if (!fit) return new Map();
  const U = fit.players.length;
  return new Map(
    fit.players.map((p, i) => [
      p,
      { hcsr: fit.rating[i] + fit.rating[U + i], off: fit.rating[i], def: fit.rating[U + i], games: fit.stat.get(p).n },
    ])
  );
}

/** How one player's rating is made, piece by piece, from a
 *  rateDivisionParts() fit: their average figure for every feature and
 *  what it adds to each half, the shrink toward average and the centring,
 *  and how far the results pulled them off their style. */
export function explainFit(fit, player) {
  if (!fit) return null;
  const model = fit.model;
  const i = fit.players.findIndex((p) => String(p) === String(player));
  if (i < 0) return null;
  const s = fit.stat.get(fit.players[i]);
  const U = fit.players.length;
  const features = model.features.map((name, f) => {
    const z = s.z[f] / s.n;
    return {
      name,
      value: s.rawN[f] ? s.raw[f] / s.rawN[f] : null, // their average when recorded
      recorded: s.rawN[f],
      z, // sd above (+) or below (−) the model's average figure
      off: z * model.beta_off[name],
      def: z * model.beta_def[name],
      mean: model.mean[name],
      sd: model.sd[name],
    };
  });
  return {
    player: fit.players[i],
    user: fit.players[i],
    games: s.n,
    divisionPlayers: U,
    avgGoals: fit.meanGoals,
    features,
    style: {
      off: fit.priorOff[i],
      def: fit.priorDef[i],
      offUnshrunk: (fit.rawOff[i] * (s.n + fit.priorShrink)) / s.n,
      defUnshrunk: (fit.rawDef[i] * (s.n + fit.priorShrink)) / s.n,
      offShrunk: fit.rawOff[i] - fit.offCentre,
      defShrunk: fit.rawDef[i] - fit.defCentre,
      offCentre: fit.offCentre,
      defCentre: fit.defCentre,
      shrink: fit.priorShrink,
    },
    /* the ridge rating minus the style: the nudge the results gave */
    results: { off: fit.rating[i] - fit.priorOff[i], def: fit.rating[U + i] - fit.priorDef[i] },
    hcsr: { off: fit.rating[i], def: fit.rating[U + i], total: fit.rating[i] + fit.rating[U + i] },
    model: { trainedOn: model.trainedOn, games: model.games, lambda: model.lambda },
  };
}

/* ------------------------------------------------------------------
   HCSR of one game or one series

   The same calculation on just those games, measured against a division
   baseline (what an average player there looks like). The stat prior is
   how the player played in them (averaged, not shrunk: it describes those
   games); the results nudge it by the same ridge, so one game's evidence
   moves it about a twenty-second of the miss and a series about a tenth.
   ------------------------------------------------------------------ */

/** What an average player looks like in a set of lines and games, so one
 *  game can be measured against it: { off, def, goals }. Use a whole
 *  season of a division; with no baseline, { off: 0, def: 0, goals: 0 }
 *  measures against the model's own average. */
export function baseline(lines, games, { model = MODEL } = {}) {
  let off = 0;
  let def = 0;
  for (const l of lines) {
    const r = rawLine(l, model);
    off += r.off;
    def += r.def;
  }
  let goals = 0;
  let sides = 0;
  for (const g of games) {
    goals += regulationGoals(g.homeGoals, g) + regulationGoals(g.awayGoals, g);
    sides += 2;
  }
  return { off: lines.length ? off / lines.length : 0, def: lines.length ? def / lines.length : 0, goals: sides ? goals / sides : 0 };
}

/** Rate everyone in a set of games (one game, or a series) against a
 *  baseline: Map(player → { hcsr, off, def }). */
export function fitSet(games, base = { off: 0, def: 0, goals: 0 }, { model = MODEL, lambda = APM_LAMBDA } = {}) {
  const played = games.filter((g) => g.home.length && g.away.length);
  const sum = new Map(); // player → { off, def, n }
  for (const g of games) {
    for (const l of [...g.home, ...g.away]) {
      const r = rawLine(l, model);
      const s = sum.get(playerOf(l)) ?? { off: 0, def: 0, n: 0 };
      s.off += r.off - base.off;
      s.def += r.def - base.def;
      s.n += 1;
      sum.set(playerOf(l), s);
    }
  }
  const players = [...sum.keys()];
  const U = players.length;
  if (!U) return new Map();
  const at = new Map(players.map((p, i) => [p, i]));
  const prior = [...players.map((p) => sum.get(p).off / sum.get(p).n), ...players.map((p) => sum.get(p).def / sum.get(p).n)];
  const { X, y } = resultRows(played, at, U, base.goals);
  const rating = X.length ? ridge(X, y, lambda, { prior }) : prior;
  return new Map(players.map((p, i) => [p, { off: rating[i], def: rating[U + i], hcsr: rating[i] + rating[U + i] }]));
}

/** fitSet() with each player's style kept beside the rating, so a caller
 *  (a stream overlay, say) can show style vs the scoreboard's nudge. */
export function scoreGames(games, base = { off: 0, def: 0, goals: 0 }, options = {}) {
  const ratings = fitSet(games, base, options);
  const styleSum = new Map();
  for (const g of games) {
    for (const l of [...g.home, ...g.away]) {
      const r = rawLine(l, options.model ?? MODEL);
      const s = styleSum.get(playerOf(l)) ?? { off: 0, def: 0, n: 0 };
      s.off += r.off - base.off;
      s.def += r.def - base.def;
      s.n += 1;
      styleSum.set(playerOf(l), s);
    }
  }
  const out = new Map();
  for (const [key, r] of ratings) {
    const s = styleSum.get(key);
    const styleOff = s ? s.off / s.n : 0;
    const styleDef = s ? s.def / s.n : 0;
    out.set(key, {
      hcsr: r.hcsr,
      off: r.off,
      def: r.def,
      games: s?.n ?? 0,
      style: { off: styleOff, def: styleDef, total: styleOff + styleDef },
      resultsNudge: { off: r.off - styleOff, def: r.def - styleDef, total: r.hcsr - (styleOff + styleDef) },
    });
  }
  return out;
}
