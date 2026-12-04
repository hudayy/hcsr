/* The statistics HCSR reads, and the trained stat model that weighs them.
 *
 * A "line" is one player's statistics in one game: a plain object with the
 * columns FEATURES reads (ballchasing's names — `boost_bpm`,
 * `positioning_percent_behind_ball`, … — which is also what
 * replay/analysis.js produces), plus `duration_sec` and `overtime` for the
 * game it came from. A missing or null column means "not recorded" and is
 * treated as an average value, never as zero. */

import fs from "node:fs";

/** The model shipped with this package (model/hcsr-model.json). */
export const MODEL = JSON.parse(fs.readFileSync(new URL("../model/hcsr-model.json", import.meta.url), "utf8"));

export const num = (v) => {
  if (v === null || v === undefined || v === "") return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
};

/* ------------------------------------------------------------------
   Overtime: counts are scaled to a five-minute game
   ------------------------------------------------------------------ */

export const REGULATION_SECONDS = 300;
const COUNT_FEATURES = new Set(["shots", "saves", "demos", "demo_taken", "stolen", "overfill", "slides"]);

/** Scale overtime counts to the equivalent of a five-minute game. */
export function regulationFactor(game) {
  const duration = num(game?.duration_sec);
  return game?.overtime && duration > REGULATION_SECONDS ? REGULATION_SECONDS / duration : 1;
}

/** A feature's value for a line, counts scaled for overtime. */
export function regulationFeature(name, line) {
  const value = FEATURES[name](line);
  return value == null || !COUNT_FEATURES.has(name) ? value : value * regulationFactor(line);
}

/** A side's goals, scaled for overtime like the counts. */
export function regulationGoals(goals, game) {
  return goals * regulationFactor(game);
}

/* ------------------------------------------------------------------
   The features
   ------------------------------------------------------------------ */

const airTotal = (r) =>
  (num(r.movement_time_ground) ?? 0) + (num(r.movement_time_low_air) ?? 0) + (num(r.movement_time_high_air) ?? 0) || 1;

/** One entry per feature the model can use, reading a line. null means
 *  "not recorded", which the model treats as an average value.
 *
 *  Goals, assists and score are deliberately absent: a team's goals are
 *  the sum of its players' goals, so a model allowed to see them learns
 *  "impact = goals scored" and gives a defender nothing. Everything here
 *  is something a player does, not something the scoreboard says. */
export const FEATURES = {
  shots: (r) => num(r.shots),
  saves: (r) => num(r.saves),
  /* unknown, not zero, when the parser couldn't read the demolitions */
  demos: (r) => (r.demos_missing ? null : num(r.demos)),
  demo_taken: (r) => num(r.demo_taken),
  bpm: (r) => num(r.boost_bpm),
  bcpm: (r) => num(r.boost_bcpm),
  avg_boost: (r) => num(r.boost_avg_amount),
  stolen: (r) => num(r.boost_amount_stolen),
  overfill: (r) => num(r.boost_amount_overfill),
  speed: (r) => num(r.movement_avg_speed),
  ss_pct: (r) => num(r.movement_percent_supersonic_speed),
  slow_pct: (r) => num(r.movement_percent_slow_speed),
  boostspeed_pct: (r) => num(r.movement_percent_boost_speed),
  ground_pct: (r) =>
    r.movement_time_ground == null || r.movement_time_ground === ""
      ? null
      : (100 * num(r.movement_time_ground)) / airTotal(r),
  high_pct: (r) =>
    r.movement_time_high_air == null || r.movement_time_high_air === ""
      ? null
      : (100 * num(r.movement_time_high_air)) / airTotal(r),
  slides: (r) => num(r.movement_count_powerslide),
  d_ball: (r) => num(r.positioning_avg_distance_to_ball),
  d_mates: (r) => num(r.positioning_avg_distance_to_mates),
  def3: (r) => num(r.positioning_percent_defensive_third),
  off3: (r) => num(r.positioning_percent_offensive_third),
  behind: (r) => num(r.positioning_percent_behind_ball),
  back: (r) => num(r.positioning_percent_most_back),
  fwd: (r) => num(r.positioning_percent_most_forward),
  closest: (r) => num(r.positioning_percent_closest_to_ball),
  farthest: (r) => num(r.positioning_percent_farthest_from_ball),
};

/** The raw columns FEATURES reads, for anyone building lines by hand. */
export const COLUMNS = [
  "shots", "saves", "demos", "demos_missing", "demo_taken",
  "boost_bpm", "boost_bcpm", "boost_avg_amount", "boost_amount_stolen", "boost_amount_overfill",
  "movement_avg_speed", "movement_percent_supersonic_speed", "movement_percent_slow_speed",
  "movement_percent_boost_speed", "movement_time_ground", "movement_time_low_air", "movement_time_high_air",
  "movement_count_powerslide",
  "positioning_avg_distance_to_ball", "positioning_avg_distance_to_mates",
  "positioning_percent_defensive_third", "positioning_percent_offensive_third",
  "positioning_percent_behind_ball", "positioning_percent_most_back", "positioning_percent_most_forward",
  "positioning_percent_closest_to_ball", "positioning_percent_farthest_from_ball",
];

/** Who a line belongs to: `player`, or `user_id` (the name playmcrl.com uses). */
export const playerOf = (line) => line.player ?? line.user_id;

/* ------------------------------------------------------------------
   The stat model
   ------------------------------------------------------------------ */

/** A line's standardised features (z-scores), in the model's order. */
export function zVector(line, model = MODEL) {
  return model.features.map((name) => {
    const v = regulationFeature(name, line);
    if (v === null) return 0; // not recorded → an average value
    const sd = model.sd[name] || 1;
    return (v - model.mean[name]) / sd;
  });
}

const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);

/** One line's model figures, before centring: goals a game its stats are
 *  worth to its team's scoring (`off`) and kept off what it concedes (`def`). */
export function rawLine(line, model = MODEL) {
  const z = zVector(line, model);
  return {
    off: dot(model.features.map((f) => model.beta_off[f]), z),
    def: dot(model.features.map((f) => model.beta_def[f]), z),
  };
}
