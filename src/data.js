/* The datasets in data/: one JSON file per season.
 *
 *   {
 *     "season": 4, "source": "…", "columns": [...],
 *     "games": [{ "id": "g1", "match": "m1", "division": "D1", "stage": "regular",
 *                 "homeGoals": 3, "awayGoals": 1, "durationSec": 305, "overtime": false }],
 *     "lines": [{ "game": "g1", "player": "p1", "team": "t1", "side": "home", ...columns }]
 *   }
 *
 * Players, teams, matches and games are opaque ids, consistent within one
 * file only. `side` is null for a line whose player can't be placed on either
 * side of the match (a cover recorded against a team not in it); such lines
 * still count toward the standardisation, as they did when the model was
 * trained, but not toward results. */

import fs from "node:fs";

/** Load a dataset (a path or the parsed JSON) into what the rating and
 *  training functions take: { lines, games, divisions: Map(division → games) }. */
export function loadDataset(source) {
  const data = typeof source === "string" ? JSON.parse(fs.readFileSync(source, "utf8")) : source;
  const games = new Map();
  for (const g of data.games) {
    games.set(g.id, {
      id: g.id,
      match: g.match,
      division: g.division,
      stage: g.stage ?? null,
      homeGoals: g.homeGoals,
      awayGoals: g.awayGoals,
      y: g.homeGoals - g.awayGoals,
      duration_sec: g.durationSec ?? null,
      overtime: Boolean(g.overtime),
      home: [],
      away: [],
    });
  }
  const lines = data.lines.map((l) => {
    const g = games.get(l.game);
    /* a line carries its game's clock, which the overtime scaling reads */
    const line = { ...l, duration_sec: g?.duration_sec ?? null, overtime: g?.overtime ?? false };
    if (g && l.side === "home") g.home.push(line);
    else if (g && l.side === "away") g.away.push(line);
    return line;
  });
  const divisions = new Map();
  for (const g of games.values()) {
    if (!divisions.has(g.division)) divisions.set(g.division, []);
    divisions.get(g.division).push(g);
  }
  return { season: data.season, lines, games: [...games.values()], divisions };
}
