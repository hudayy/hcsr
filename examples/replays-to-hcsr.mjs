/* Rate a series straight from its .replay files.
 *
 *   node examples/replays-to-hcsr.mjs path/to/series/*.replay
 *
 * Needs rrrocket (https://github.com/nickbabcock/rrrocket) on PATH or in
 * RRROCKET. Each game and the whole series are rated against the model's own
 * average player; to rate against a particular division, pass a baseline()
 * of that division's season as fitSet's second argument. */

import { fitSet } from "../src/index.js";
import { parseReplay, replayGame } from "../src/replay/index.js";

const files = process.argv.slice(2);
if (!files.length) {
  console.error("usage: node examples/replays-to-hcsr.mjs <file.replay> [...]");
  process.exit(1);
}

const games = [];
for (const file of files) {
  const parsed = await parseReplay(file);
  if (parsed.demosUnavailable) console.warn(`${file}: network frames unreadable, header only (${parsed.networkError})`);
  games.push(replayGame(parsed));
}
/* a series is ordered by when its games were played */
games.sort((a, b) => String(a.date).localeCompare(String(b.date)));

const nameOf = new Map(games.flatMap((g) => [...g.home, ...g.away]).map((l) => [l.player, l.name]));
const fmt = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(2)}`;
const show = (title, ratings) => {
  console.log(title);
  for (const [player, r] of [...ratings].sort((a, b) => b[1].hcsr - a[1].hcsr)) {
    console.log(`  ${String(nameOf.get(player) ?? player).padEnd(24)} ${fmt(r.hcsr)}  (off ${fmt(r.off)}, def ${fmt(r.def)})`);
  }
};

games.forEach((g, i) => show(`Game ${i + 1}: blue ${g.homeGoals} – ${g.awayGoals} orange${g.overtime ? " (OT)" : ""}`, fitSet([g])));
if (games.length > 1) show("\nSeries", fitSet(games));
