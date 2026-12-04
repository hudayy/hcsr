/* From .replay files to HCSR lines.
 *
 * Needs rrrocket (https://github.com/nickbabcock/rrrocket) on PATH, or its
 * path in the `rrrocket` option or the RRROCKET environment variable.
 *
 *   import { parseReplay, replayGame } from "hcsr/replay";
 *   const parsed = await parseReplay("game1.replay");
 *   const game = replayGame(parsed);   // { home: [line], away: [line], … }
 *   fitSet([game]);                     // HCSR for that game
 */

import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { normaliseRrrocket } from "./normalise.js";

export { analyseReplay } from "./analysis.js";
export { normaliseRrrocket, identityKey, platformOf } from "./normalise.js";

const run = promisify(execFile);

/** Parse one .replay file with rrrocket. Network frames are read (they are
 *  what demolitions, overtime and the boost/movement/positioning analysis
 *  need); if a new Rocket League patch makes them unreadable, the header is
 *  parsed on its own and `demosUnavailable` is set: every statistic but
 *  demolitions and the analysis is in the header. */
export async function parseReplay(filePath, { rrrocket = process.env.RRROCKET || "rrrocket", network = true } = {}) {
  const attempt = async (withNetwork) => {
    const { stdout } = await run(rrrocket, withNetwork ? ["-n", filePath] : [filePath], {
      maxBuffer: 256 * 1024 * 1024,
      timeout: 60_000,
    });
    return normaliseRrrocket(JSON.parse(stdout));
  };
  if (!network) return attempt(false);
  try {
    return await attempt(true);
  } catch (err) {
    const data = await attempt(false);
    return { ...data, demosUnavailable: true, networkError: String(err.stderr ?? err.message).trim() };
  }
}

/** A parsed replay as one HCSR game: blue is home, orange away, and each
 *  player a line keyed `platform:id` (their name when the replay has no id). */
export function replayGame(parsed) {
  const line = (p) => ({
    player: p.platform && p.platformId ? `${p.platform}:${p.platformId}` : p.name,
    name: p.name,
    goals: p.goals,
    assists: p.assists,
    saves: p.saves,
    shots: p.shots,
    score: p.score,
    demos: p.demos,
    demos_missing: parsed.demosUnavailable ? 1 : 0,
    ...(p.advanced ?? {}),
    duration_sec: parsed.duration,
    overtime: parsed.overtime,
  });
  return {
    id: parsed.ballchasingId,
    date: parsed.date,
    homeGoals: parsed.blue.goals,
    awayGoals: parsed.orange.goals,
    duration_sec: parsed.duration,
    overtime: parsed.overtime,
    home: parsed.blue.players.map(line),
    away: parsed.orange.players.map(line),
  };
}
