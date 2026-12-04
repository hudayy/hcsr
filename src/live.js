/* Turn whatever a caller has (short model names, ballchasing's column
 * names, or the Rocket League Stats API's PascalCase scoreboard keys) into a
 * line the model reads, e.g. for a stream overlay rating a game as it is
 * played. Missing features stay null: an average value, as everywhere. */

import { MODEL, FEATURES } from "./model.js";

const pickNum = (obj, ...keys) => {
  for (const k of keys) {
    const v = obj?.[k];
    if (v === null || v === undefined || v === "") continue;
    const n = Number(v);
    if (Number.isFinite(n)) return n;
  }
  return null;
};

/** Normalize a caller-supplied player object into the shape `FEATURES`
 *  expects, returning both the line and which model features were supplied. */
export function normalizeLiveLine(raw, { key, durationSec, overtime, model = MODEL }) {
  const groundPct = pickNum(raw, "ground_pct", "movement_percent_ground");
  const highPct = pickNum(raw, "high_pct", "movement_percent_high_air");
  let movement_time_ground = pickNum(raw, "movement_time_ground");
  let movement_time_low_air = pickNum(raw, "movement_time_low_air");
  let movement_time_high_air = pickNum(raw, "movement_time_high_air");

  /* model.js derives ground_pct and high_pct from raw air times.
     When the caller passes percentages directly, synthesize compatible
     times that sum to 100 while leaving an omitted one as null. */
  if (movement_time_ground == null && movement_time_low_air == null && movement_time_high_air == null) {
    if (groundPct != null || highPct != null) {
      const g = groundPct ?? 0;
      const h = highPct ?? 0;
      movement_time_ground = groundPct != null ? g : null;
      movement_time_high_air = highPct != null ? h : null;
      movement_time_low_air = Math.max(0, 100 - g - h);
    }
  }

  const line = {
    player: key,
    user_id: key,
    duration_sec: durationSec,
    overtime: Boolean(overtime),
    demos_missing: Boolean(raw.demos_missing),
    shots: pickNum(raw, "shots", "Shots"),
    saves: pickNum(raw, "saves", "Saves"),
    demos: pickNum(raw, "demos", "Demos", "demo_inflicted"),
    demo_taken: pickNum(raw, "demo_taken", "demos_taken", "demosTaken"),
    boost_bpm: pickNum(raw, "bpm", "boost_bpm"),
    boost_bcpm: pickNum(raw, "bcpm", "boost_bcpm"),
    boost_avg_amount: pickNum(raw, "avg_boost", "boost_avg_amount"),
    boost_amount_stolen: pickNum(raw, "stolen", "boost_amount_stolen"),
    boost_amount_overfill: pickNum(raw, "overfill", "boost_amount_overfill"),
    movement_avg_speed: pickNum(raw, "speed", "movement_avg_speed"),
    movement_percent_supersonic_speed: pickNum(raw, "ss_pct", "movement_percent_supersonic_speed"),
    movement_percent_slow_speed: pickNum(raw, "slow_pct", "movement_percent_slow_speed"),
    movement_percent_boost_speed: pickNum(raw, "boostspeed_pct", "movement_percent_boost_speed"),
    movement_time_ground,
    movement_time_low_air,
    movement_time_high_air,
    movement_count_powerslide: pickNum(raw, "slides", "powerslides", "movement_count_powerslide"),
    positioning_avg_distance_to_ball: pickNum(raw, "d_ball", "positioning_avg_distance_to_ball"),
    positioning_avg_distance_to_mates: pickNum(raw, "d_mates", "positioning_avg_distance_to_mates"),
    positioning_percent_defensive_third: pickNum(raw, "def3", "positioning_percent_defensive_third"),
    positioning_percent_offensive_third: pickNum(raw, "off3", "positioning_percent_offensive_third"),
    positioning_percent_behind_ball: pickNum(raw, "behind", "positioning_percent_behind_ball"),
    positioning_percent_most_back: pickNum(raw, "back", "positioning_percent_most_back"),
    positioning_percent_most_forward: pickNum(raw, "fwd", "positioning_percent_most_forward"),
    positioning_percent_closest_to_ball: pickNum(raw, "closest", "positioning_percent_closest_to_ball"),
    positioning_percent_farthest_from_ball: pickNum(raw, "farthest", "positioning_percent_farthest_from_ball"),
  };

  const missingFeatures = [];
  for (const name of model.features) {
    if (FEATURES[name](line) === null) missingFeatures.push(name);
  }
  return { line, missingFeatures };
}
