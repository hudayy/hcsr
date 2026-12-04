# HCSR

**How many goals a game a Rocket League player adds to their team's goal difference, against an average player in their division.**

HCSR is the player rating used by the [Midwest Collegiate Rocket League](https://playmcrl.com). A player at **+0.8** makes their team about eight-tenths of a goal a game better off than an average player in their place would; **−0.5** makes it half a goal worse. The division's average player is exactly zero. It splits into two halves that add up to the whole:

- **Offensive HCSR**: goals a game the player adds to their team's scoring.
- **Defensive HCSR**: goals a game they take off what their team concedes.

This repository is everything needed to compute it: the model, the rating code, the replay feature extractor, and the anonymized league data the model was trained on. Plain JavaScript, no dependencies, MIT licensed. [playmcrl.com](https://playmcrl.com) runs this exact package.

## How it works

HCSR blends two kinds of evidence.

### 1. What the player does: the stat prior

A linear model says how many goals of team **scoring** and **conceding** one standard deviation of each statistic is worth. It reads 25 statistics: shots, saves, demolitions, boost collection and use, speed, time on the ground and in the air, and positioning (distance to the ball and to team-mates, time in each third, behind the ball, closest and farthest). Each is standardised against the training data, so a player's figure for a game is a sum of `z-score × weight`.

A player's style is their average over their games, **shrunk toward average** by adding two pseudo-games of average play (`PRIOR_SHRINK`), so one hot game doesn't read as their level. Then it is centred, so the division's average player is zero.

This half needs no results, so it rates a player from their first game.

**It deliberately ignores goals, assists and score.** A team's goals are the sum of its players' goals, so a model allowed to see them learns "impact = goals scored" and gives a defender nothing. That is an identity, not a skill. Shots and saves are in: they are things a player does.

### 2. What happened when they played: results

Ridge regression over every game in the division, with two rows per game, one for each team's goals **scored**. A team's scoring is its players' offence minus the opponent's defence:

```
goals_scored(team, game) − average = Σ off(team's players) − Σ def(opponent's players)
```

The ridge pulls every rating toward the player's **stat prior** rather than toward zero (`APM_LAMBDA = 16`). With few games, the results barely move anyone; as games accumulate, they take over.

A team's three players almost always play together, so results alone can only tell **teams** apart. The stat prior is what separates team-mates.

Offence plus defence is exactly the rating a single goal-difference fit would give: goal difference is scoring minus conceding, so the split costs nothing.

### Overtime

Overtime games are scaled to a five-minute game: counting statistics and goals are multiplied by `300 / duration`.

### One game, one series

`fitSet()` runs the same calculation on just those games, measured against a division baseline (what an average player there looks like). The prior is how the player played in them, averaged and not shrunk, because it describes those games. The results nudge it by the same ridge, so one game's evidence moves it about a twenty-second of the miss, and a five-game series about a tenth.

### The model

Trained on MCRL Season 3: 384 games, ridge λ = 30. Weights are goals per game per +1 standard deviation of the statistic:

| statistic | offence | defence | total |
|---|---:|---:|---:|
| shots | 0.64 | 0.17 | 0.81 |
| saves | 0.11 | 0.39 | 0.51 |
| behind (% behind the ball) | 0.05 | 0.24 | 0.29 |
| fwd (% most forward) | 0.13 | 0.08 | 0.21 |
| d_mates (distance to team-mates) | 0.04 | 0.14 | 0.18 |
| d_ball (distance to the ball) | −0.02 | −0.15 | −0.17 |
| speed | 0.39 | −0.25 | 0.14 |
| closest (% closest to the ball) | −0.17 | 0.03 | −0.14 |
| bcpm (boost collected per minute) | 0.27 | −0.13 | 0.14 |
| bpm (boost used per minute) | −0.20 | 0.11 | −0.09 |

The other 15 are in [`model/hcsr-model.json`](model/hcsr-model.json). The weights are partial: each one is what that statistic is worth with all the others held fixed, so a negative weight on speed for defence means "for the same shots, saves and positioning, faster play concedes more", not "fast players defend badly".

### What to expect from it

- Single-game goal difference is mostly noise. Rated on other games, every variant tried predicts a held-out game's goal difference with R² of about 0.1–0.3. A season rating is a much steadier quantity than a game's.
- The trainer's held-out R² (0.79) measures something else: how well a game's own statistics explain the goals scored in that same game. It is a check that the model is fitted, not a forecast.
- Ratings are relative to a division. Players in different divisions never meet, so their numbers don't compare directly.
- Season 3's advanced statistics are ballchasing.com's own. Season 4's are computed from the replays by `src/replay/analysis.js`, which is calibrated against ballchasing (most columns within about 1–10%; boost used while supersonic and zero-boost time are the least exact). The model learned from ballchasing's figures.

## Use it

```sh
npm install https://github.com/hudayy/hcsr/archive/refs/tags/v1.0.1.tar.gz
```

Node 18 or newer. ES modules.

### Rate a season from the published data

```js
import { loadDataset, rateDivision } from "hcsr";

const { divisions } = loadDataset("node_modules/hcsr/data/season4.json");
for (const [division, games] of divisions) {
  const ratings = rateDivision(games); // Map(player → { hcsr, off, def, games })
}
```

Or: `npm run rate` prints every division's table.

### Rate your own league

A **line** is one player's statistics in one game. It's a plain object with `player` (any id), the columns in `COLUMNS` (ballchasing's names: `shots`, `saves`, `boost_bpm`, `positioning_percent_behind_ball`, …), and its game's `duration_sec` and `overtime`. A missing column means "not recorded" and counts as average, never as zero.

A **game** is `{ homeGoals, awayGoals, duration_sec, overtime, home: [line], away: [line] }`.

```js
import { rateDivision, rateDivisionParts, explainFit, baseline, fitSet } from "hcsr";

const ratings = rateDivision(games);                       // a season, one division
const why = explainFit(rateDivisionParts(games), "p12");   // every number behind one rating
const base = baseline(allLinesOfTheDivision, games);       // the division's average player
const oneGame = fitSet([game], base);                      // HCSR for a single game
const series = fitSet(seriesGames, base);                  // …or a series
```

Statistics from the Rocket League Stats API or a stream overlay can be turned into lines with `normalizeLiveLine(raw, { key, durationSec, overtime })`. It accepts the short model names, ballchasing's names or the API's PascalCase keys, and reports which features were missing.

### Straight from replay files

`hcsr/replay` reads `.replay` files with [rrrocket](https://github.com/nickbabcock/rrrocket) (put it on `PATH`, or pass `rrrocket` or set `RRROCKET`). It works out each player's statistics and the boost, movement and positioning figures from the network frames:

```js
import { fitSet } from "hcsr";
import { parseReplay, replayGame } from "hcsr/replay";

const games = [];
for (const file of seriesFiles) games.push(replayGame(await parseReplay(file)));
const ratings = fitSet(games); // against the model's own average player
```

`node examples/replays-to-hcsr.mjs path/to/*.replay` does this from the command line. If a new Rocket League patch makes the network frames unreadable to your rrrocket version, the header is parsed on its own (`demosUnavailable`): every count but demolitions survives, and the analysis is missing until rrrocket catches up.

## The data

[`data/season3.json`](data/season3.json) and [`data/season4.json`](data/season4.json) are every player-game line of MCRL Seasons 3 and 4. That covers the regular season, majors, the Season 3 last-chance qualifier and the Season 4 LAN brackets.

| | games | player-game lines | players |
|---|---:|---:|---:|
| Season 3 | 384 | 2,304 | 85 |
| Season 4 | 488 | 2,908 | 72 |

They are **anonymized**: players, teams, matches and games are opaque ids (`p17`, `t4`, `m30`, `g212`), numbered in game order and consistent within one file only. There are no names, accounts, schools or dates. Divisions are `D1`–`D3`. Each line also carries goals, assists and score, which the model doesn't use. The format is documented in [`src/data.js`](src/data.js).

## Reproduce it

```sh
npm test                                                    # includes: retraining reproduces the shipped model exactly
node scripts/train.mjs data/season3.json                    # train and print, change nothing
node scripts/train.mjs data/season3.json --out model/hcsr-model.json
```

Training on `data/season3.json` reproduces `model/hcsr-model.json` byte for byte. Train on other seasons, or your own league's data in the same format, by passing more files.

## Credits

- Replays are decoded by [rrrocket](https://github.com/nickbabcock/rrrocket) / [boxcars](https://github.com/nickbabcock/boxcars).
- The boost, movement and positioning definitions follow [ballchasing.com](https://ballchasing.com)'s and the open-source [carball](https://github.com/SaltieRL/carball)'s they descend from.
- Season 3's advanced statistics are ballchasing.com's.

## License

[MIT](LICENSE), © 2026 Huday Systems LLC.
