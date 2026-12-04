/* node test/test.mjs — no framework, no dependencies. */

import fs from "node:fs";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";
import {
  MODEL,
  ridge,
  loadDataset,
  trainModel,
  rateDivision,
  rateDivisionParts,
  explainFit,
  fitSet,
  baseline,
  normalizeLiveLine,
  regulationFactor,
} from "../src/index.js";
import { normaliseRrrocket, replayGame } from "../src/replay/index.js";

let passed = 0;
const test = (name, fn) => {
  fn();
  passed += 1;
  console.log(`ok  ${name}`);
};
const close = (a, b, tol = 1e-9) => Math.abs(a - b) <= tol;

test("ridge solves a small system, and shrinks toward its prior", () => {
  const X = [[1, 0], [0, 1], [1, 1]];
  const y = [1, 2, 3];
  const [a, b] = ridge(X, y, 1e-9);
  assert.ok(close(a, 1, 1e-6) && close(b, 2, 1e-6));
  const [p, q] = ridge(X, y, 1e9, { prior: [5, -5] });
  assert.ok(close(p, 5, 1e-3) && close(q, -5, 1e-3));
});

test("overtime counts are scaled to a five-minute game", () => {
  assert.equal(regulationFactor({ overtime: true, duration_sec: 400 }), 0.75);
  assert.equal(regulationFactor({ overtime: false, duration_sec: 400 }), 1);
});

const s3 = loadDataset(fileURLToPath(new URL("../data/season3.json", import.meta.url)));
const s4 = loadDataset(fileURLToPath(new URL("../data/season4.json", import.meta.url)));

test("training on data/season3.json reproduces the shipped model exactly", () => {
  const { model } = trainModel({ lines: s3.lines, games: s3.games, trainedOn: ["Season 3"] });
  const shipped = JSON.parse(fs.readFileSync(new URL("../model/hcsr-model.json", import.meta.url), "utf8"));
  assert.deepEqual(model, shipped);
});

test("the datasets carry no names, accounts or real ids", () => {
  for (const d of [s3, s4]) {
    for (const l of d.lines) {
      assert.match(l.player, /^p\d+$/);
      assert.ok(l.team == null || /^t\d+$/.test(l.team));
      for (const key of Object.keys(l)) assert.ok(!/name|discord|steam|epic|platform|school/i.test(key), key);
    }
  }
});

test("offence + defence = HCSR, and the style prior is centred on the division", () => {
  for (const games of s4.divisions.values()) {
    const ratings = rateDivision(games);
    for (const r of ratings.values()) assert.ok(close(r.off + r.def, r.hcsr));
    const fit = rateDivisionParts(games);
    const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
    assert.ok(close(mean(fit.priorOff), 0, 1e-12) && close(mean(fit.priorDef), 0, 1e-12));
  }
});

test("explainFit adds up to the published rating", () => {
  const [, games] = [...s4.divisions][0];
  const fit = rateDivisionParts(games);
  const ratings = rateDivision(games);
  for (const player of fit.players.slice(0, 10)) {
    const e = explainFit(fit, player);
    assert.ok(close(e.hcsr.total, ratings.get(player).hcsr));
    assert.ok(close(e.style.off + e.results.off, e.hcsr.off));
  }
});

test("a single game is rated against a division baseline", () => {
  const [, games] = [...s4.divisions][0];
  const lines = games.flatMap((g) => [...g.home, ...g.away]);
  const base = baseline(lines, games);
  const r = fitSet([games[0]], base);
  assert.equal(r.size, games[0].home.length + games[0].away.length);
  for (const v of r.values()) assert.ok(Number.isFinite(v.hcsr) && close(v.off + v.def, v.hcsr));
});

test("live lines accept the Rocket League Stats API's PascalCase keys", () => {
  const { line, missingFeatures } = normalizeLiveLine({ Shots: 4, Saves: 2, Demos: 1 }, { key: "a", durationSec: 300, overtime: false });
  assert.equal(line.shots, 4);
  assert.equal(line.saves, 2);
  assert.equal(line.demos, 1);
  assert.ok(missingFeatures.includes("bpm") && !missingFeatures.includes("shots"));
});

test("rrrocket header JSON becomes a game: teams, scores, MVP, spectators dropped", () => {
  const p = (name, team, score, id) => ({
    Name: name, Team: team, Score: score, Goals: 1, Assists: 0, Saves: 1, Shots: 2,
    Platform: { kind: "OnlinePlatform", value: "OnlinePlatform_Steam" }, OnlineID: id,
  });
  const parsed = normaliseRrrocket({
    properties: {
      Id: "ABC", Team0Score: 3, TotalSecondsPlayed: 301, NumFrames: 9000, RecordFPS: 30,
      PlayerStats: [p("a", 0, 500, "1"), p("b", 0, 300, "2"), p("c", 1, 400, "3"), p("spec", -1, 0, "4")],
    },
  });
  assert.equal(parsed.blue.goals, 3);
  assert.equal(parsed.orange.goals, 0); // a side that scored nothing has no score property
  assert.equal(parsed.blue.players.length + parsed.orange.players.length, 3);
  assert.equal(parsed.blue.players.find((x) => x.name === "a").mvp, 1);
  const game = replayGame(parsed);
  assert.equal(game.home[0].player, "steam:1");
  assert.ok(fitSet([game]).has("steam:3"));
});

console.log(`\n${passed} passed (model trained on ${MODEL.trainedOn.join(", ")}, ${MODEL.games} games)`);
