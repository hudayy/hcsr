/* Train the stat model from one or more datasets.
 *
 *   node scripts/train.mjs data/season3.json [more.json ...] [--out model/hcsr-model.json] [--lambda 30]
 *
 * Without --out it prints the model and changes nothing. The shipped model
 * is trained on Season 3 alone: its advanced statistics are ballchasing's
 * own, which the replay analysis is calibrated to (see README). */

import fs from "node:fs";
import { loadDataset, trainModel } from "../src/index.js";

const args = process.argv.slice(2);
const flag = (name) => {
  const i = args.indexOf(name);
  return i >= 0 ? args.splice(i, 2)[1] : null;
};
const out = flag("--out");
const lambda = Number(flag("--lambda") ?? 30);
if (!args.length) {
  console.error("usage: node scripts/train.mjs <dataset.json> [...] [--out file] [--lambda n]");
  process.exit(1);
}

let lines = [];
let games = [];
const trainedOn = [];
for (const file of args) {
  const d = loadDataset(file);
  lines = lines.concat(d.lines);
  games = games.concat(d.games);
  trainedOn.push(`Season ${d.season}`);
}

const { model, heldOutR2 } = trainModel({ lines, games, lambda, trainedOn });
console.log(`trained on ${model.games} games from ${trainedOn.join(", ")}`);
console.log(`held-out R² on goals scored per team-game: ${heldOutR2.toFixed(3)}`);
const top = (beta) =>
  Object.entries(beta)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, 8)
    .map(([n, b]) => `${n} ${b.toFixed(2)}`)
    .join(" | ");
console.log("offence (goals scored per +1 sd):\n  " + top(model.beta_off));
console.log("defence (goals kept off per +1 sd):\n  " + top(model.beta_def));
if (out) {
  fs.writeFileSync(out, JSON.stringify(model, null, 2) + "\n");
  console.log(`wrote ${out}`);
}
