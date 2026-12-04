/* Rate a season from a dataset and print each division's table.
 *
 *   node examples/rate-season.mjs data/season4.json
 */

import { loadDataset, rateDivision } from "../src/index.js";

const file = process.argv[2] ?? "data/season4.json";
const { season, divisions } = loadDataset(file);
const fmt = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(2)}`;

console.log(`Season ${season}: HCSR in goals per game against an average player in the division\n`);
for (const [division, games] of [...divisions].sort()) {
  const rows = [...rateDivision(games)].sort((a, b) => b[1].hcsr - a[1].hcsr);
  console.log(`${division} — ${games.length} games, ${rows.length} players`);
  console.log("  player   HCSR    off     def   games");
  for (const [player, r] of rows) {
    console.log(`  ${player.padEnd(7)} ${fmt(r.hcsr)}  ${fmt(r.off)}  ${fmt(r.def)}  ${String(r.games).padStart(4)}`);
  }
  console.log();
}
