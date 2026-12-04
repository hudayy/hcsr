/* The deeper replay analysis: boost, movement and positioning.

   Ballchasing computes these from a replay's network frames, and so
   does this — from the same rrrocket output the demolition count reads.
   The definitions follow ballchasing's (and the open-source carball's
   they descend from): boost on a 0-100 scale, speed in unreal units a
   second, the field in thirds and halves, everything timed over the
   time the ball was live.

   Only "Active" time counts. Countdowns, goal replays and the pause
   after a goal are not play, and a stat that includes them reads as a
   player who is somehow slow and low on boost for a quarter of the game.

   Everything here is an estimate reconstructed from what the game chose
   to replicate — boost is only sent every few frames, pads carry no
   position — so figures land near ballchasing's, not on them. Where a
   choice had to be made it is commented, so a difference can be traced. */

/* Where the game's six big boost pads are. A pickup by a car within
   reach of one of these was a big pad. */
const BIG_PADS = [
  [-3072, -4096], [3072, -4096], [-3072, 4096], [3072, 4096],
  [-3584, 0], [3584, 0],
];
const BIG_PAD_REACH = 450;
const PAD_VALUE = { big: 100, small: 12 };

const SUPERSONIC = 2200;
const BOOST_SPEED = 1400;
const TOP_SPEED = 2300;
/* ballchasing's low/high air boundary. Not the 642 of the crossbar: 850
   reproduces its time-in-air figures to within a few percent. */
const LOW_AIR_CEILING = 850;
const THIRD = 1706.67; // the neutral third is |y| below this
/* a pad counts as stolen once it is this far into the opponent's half —
   ballchasing leaves the midfield pads out, and this matches its counts */
const STEAL_LINE = 600;
const GROUND_Z = 25;

/* round states whose time is counted toward a player's stats */
const COUNTED = new Set(["Active", "Countdown"]);
/* and the first moments after a goal, before the celebration takes over.
   Ballchasing's own totals for a game sit between the two, and this is
   the figure that reproduces them. */
const POST_GOAL_SECONDS = 2.5;

/* Rocket League counts these itself, for replays from the September 2026
   update onwards, as running totals on each player's PRI. Ballchasing's
   "Mechanics" tab is the same numbers, and reading the game's own counter
   reproduces them exactly (checked against ballchasing's figures). */
const MECHANICS = {
  "TAGame.PRI_TA:MatchEpicSaves": "epic_saves",
  "TAGame.PRI_TA:MatchClears": "clears",
  "TAGame.PRI_TA:MatchCenters": "centers",
  "TAGame.PRI_TA:MatchAerialHits": "aerial_hits",
  "TAGame.PRI_TA:MatchFirstTouches": "first_touches",
  "TAGame.PRI_TA:MatchCrossbarHits": "crossbar_hits",
  "TAGame.PRI_TA:MatchBicycleHits": "bicycle_hits",
  "TAGame.PRI_TA:MatchJuggleHits": "juggle_hits",
  "TAGame.PRI_TA:MatchFlipResets": "flip_resets",
};

const dist2 = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const dist3 = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);

/* Whether a car is on the floor. Ballchasing counts only the floor as
   "ground" — a car up a wall is in the low air — and the frames don't
   say whether the wheels are down, so this reads the height. */
function onSurface(p) {
  return p.z <= GROUND_Z;
}

const blank = () => ({
  time: 0, // seconds the player was live on the pitch
  speedSum: 0, speedTime: 0, distance: 0,
  tSlow: 0, tBoostSpeed: 0, tSuper: 0,
  tGround: 0, tLowAir: 0, tHighAir: 0,
  tPowerslide: 0, nPowerslide: 0,
  distBall: 0, distBallPoss: 0, tPoss: 0, distBallNoPoss: 0, tNoPoss: 0, distMates: 0, tMates: 0,
  tDefThird: 0, tNeuThird: 0, tOffThird: 0, tDefHalf: 0, tOffHalf: 0,
  tBehind: 0, tFront: 0, tBack: 0, tForward: 0, tClosest: 0, tFarthest: 0, tRanked: 0,
  boostSum: 0, used: 0, usedSuper: 0,
  collected: 0, stolen: 0, overfill: 0, overfillStolen: 0,
  bigAmt: 0, smallAmt: 0, bigAmtStolen: 0, smallAmtStolen: 0,
  bigN: 0, smallN: 0, bigNStolen: 0, smallNStolen: 0,
  tZero: 0, tFull: 0, t0_25: 0, t25_50: 0, t50_75: 0, t75_100: 0,
  demoTaken: 0, demoInflicted: 0,
  demoInflictedDef: 0, demoInflictedOff: 0, demoTakenDef: 0, demoTakenOff: 0,
});

/** rrrocket JSON -> Map of "platform:id" -> ballchasing-shaped numbers.
 *  `identify` turns a PRI's UniqueId into that key (shared with the
 *  demolition code, so both agree on who is who). */
export function analyseReplay(replay, identify, { include = COUNTED } = {}) {
  /* two passes: the first learns which pads are the big ones from where
     every car stood when it took one, the second measures with that
     settled. Judged as it went, a big pad's first pickup by a car that
     happened to be off to one side would have been booked as small. */
  const first = run(replay, identify, include, null);
  return run(replay, identify, include, first.bigPads).out;
}

function run(replay, identify, include, knownBig) {
  const frames = replay?.network_frames?.frames;
  if (!Array.isArray(frames) || frames.length < 2) return { out: new Map(), bigPads: new Set() };
  const objects = replay.objects ?? [];
  const names = replay.names ?? [];
  const nameOf = (id) => (id >= 0 && id < objects.length ? objects[id] : "");

  const spawn = new Map(); // actor -> archetype name
  const priKey = new Map(); // PRI actor -> "steam:765…"
  const priTeam = new Map(); // PRI actor -> 0 | 1
  const carPri = new Map(); // car actor -> PRI actor
  const boostCar = new Map(); // boost component actor -> car actor
  const carBoost = new Map(); // car actor -> its boost state
  const lastDemo = new Map(); // attacker:victim -> when it was last counted
  const pos = new Map(); // actor -> { x, y, z, vx, vy, vz }
  const handbrake = new Map(); // car actor -> bool
  const padVotes = new Map(); // pad actor -> { big, small } from where cars stood
  const stats = new Map(); // key -> accumulators
  const mech = new Map(); // PRI actor -> { epic_saves: n, … }, the game's own running totals
  const hasMechanics = objects.some((o) => o === "TAGame.PRI_TA:MatchClears");

  /* And the game's own running goals and assists, on every PRI beside
     those counters, ticked the instant it applies its own assist rule —
     so a goal beside which nobody's assists counter ticks was
     unassisted by the game's own verdict, not by a reimplementation of
     its (unstated) rule. */
  const hasScores = objects.some((o) => o === "TAGame.PRI_TA:MatchGoals");
  const counters = new Map(); // PRI actor -> { goals: n, assists: n }
  const goalEvents = []; // every goal, in frame order: { actor, frame, t }
  const assistEvents = []; // every assist the game awarded, in frame order: { actor, frame, t }
  const lastByKey = new Map(); // "key:kind" -> the count that player's last PRI stood at
  function scored(actor, kind, value, frameNo, t) {
    const c = counters.get(actor) ?? {};
    let prev = c[kind];
    c[kind] = value;
    counters.set(actor, c);
    const key = priKey.get(actor);
    /* A zero is never replicated, so a counter's first sighting is
       normally its first tick: the =1 of that player's first goal (read as
       a baseline, every player's first goal and first assist went missing).
       It is a carried tally only when the player already had a PRI this
       game standing at least that high (a rejoin), or when it starts above
       one, which a single fresh tick cannot. */
    if (prev === undefined) {
      const before = key ? lastByKey.get(`${key}:${kind}`) : undefined;
      prev = before !== undefined && value <= before ? value : value > 1 ? value : 0;
    }
    if (key) lastByKey.set(`${key}:${kind}`, value);
    if (value <= prev) return;
    if (kind === "goals") goalEvents.push({ actor, frame: frameNo, t });
    else assistEvents.push({ actor, frame: frameNo, t });
  }

  let ball = null; // current ball actor
  let lastTouchTeam = null;
  let active = true; // ball live; false in countdowns, goal replays
  let counting = true; // this round state's time counts
  let stateName = "";
  let stateSince = 0;
  let sawState = false;
  const teamActorSide = new Map(); // team actor -> 0 | 1

  const acc = (key) => {
    if (!stats.has(key)) stats.set(key, blank());
    return stats.get(key);
  };
  const keyOfCar = (car) => priKey.get(carPri.get(car));
  const teamOfCar = (car) => priTeam.get(carPri.get(car));

  const bs = (car) => {
    if (!carBoost.has(car)) carBoost.set(car, { amount: 33.3, seen: false, grant: null, owedFrame: null, pending: null });
    return carBoost.get(car);
  };

  for (let i = 0; i < frames.length; i++) {
    const frame = frames[i];

    const born = new Set();
    for (const a of frame.new_actors ?? []) {
      const n = nameOf(a.object_id);
      spawn.set(a.actor_id, n);
      born.add(a.actor_id);
      if (/Archetypes\.Teams\.Team[01]$/.test(n)) {
        teamActorSide.set(a.actor_id, n.endsWith("1") ? 1 : 0);
      }
      if (n.startsWith("Archetypes.Ball.")) ball = a.actor_id;
    }

    for (const u of frame.updated_actors ?? []) {
      const attr = u.attribute;
      if (!attr) continue;
      const what = nameOf(u.object_id);

      if (attr.UniqueId) {
        const key = identify(attr.UniqueId);
        if (key) priKey.set(u.actor_id, key);
      } else if (what === "Engine.PlayerReplicationInfo:Team" && attr.ActiveActor) {
        const side = teamActorSide.get(attr.ActiveActor.actor);
        if (side != null) priTeam.set(u.actor_id, side);
      } else if (what === "Engine.Pawn:PlayerReplicationInfo" && attr.ActiveActor) {
        if (attr.ActiveActor.actor >= 0) carPri.set(u.actor_id, attr.ActiveActor.actor);
      } else if (what === "TAGame.CarComponent_TA:Vehicle" && attr.ActiveActor) {
        if (spawn.get(u.actor_id) === "Archetypes.CarComponents.CarComponent_Boost") {
          boostCar.set(u.actor_id, attr.ActiveActor.actor);
        }
      } else if (what === "TAGame.RBActor_TA:ReplicatedRBState" && attr.RigidBody) {
        const rb = attr.RigidBody;
        pos.set(u.actor_id, {
          x: rb.location.x, y: rb.location.y, z: rb.location.z,
          vx: rb.linear_velocity?.x ?? 0, vy: rb.linear_velocity?.y ?? 0, vz: rb.linear_velocity?.z ?? 0,
        });
      } else if (what === "TAGame.Vehicle_TA:bReplicatedHandbrake") {
        const now = Boolean(attr.Boolean);
        const was = handbrake.get(u.actor_id) ?? false;
        handbrake.set(u.actor_id, now);
        if (now && !was && active) {
          const key = keyOfCar(u.actor_id);
          const at = pos.get(u.actor_id);
          /* a powerslide is a handbrake turn on a surface, not a tap in the air */
          if (key && at && onSurface(at)) acc(key).nPowerslide++;
        }
      } else if (what === "TAGame.Ball_TA:HitTeamNum") {
        lastTouchTeam = Number(attr.Byte);
      } else if (what === "TAGame.GameEvent_TA:ReplicatedStateName") {
        sawState = true;
        stateName = names[attr.Int];
        stateSince = frame.time;
        active = stateName === "Active";
        counting = include.has(stateName);
      } else if (what === "TAGame.CarComponent_Boost_TA:ReplicatedBoost" && attr.ReplicatedBoost) {
        const car = boostCar.get(u.actor_id);
        if (car == null) continue;
        const b = bs(car);
        const now = Math.min(100, (attr.ReplicatedBoost.boost_amount / 255) * 100);
        const grant = attr.ReplicatedBoost.grant_count;
        /* grant_count ticks up once per pad. The sample that carries the
           tick already includes the pad, and it can land either side of
           the pad's own event — so pair them, or the pad's value gets
           added twice and the next drop reads as boost spent. */
        const ticked = b.grant != null && grant > b.grant;
        b.grant = grant;
        /* Which side of its pad's event a sample lands on isn't fixed,
           and for some players grant_count never ticks at all — so a
           sample that jumps up in live play counts as carrying a pad
           too. A rise outside play is the kickoff reset. */
        const carriesPad = ticked || (active && now > b.amount + 0.5);
        if (b.owedFrame != null && i - b.owedFrame <= 2) {
          b.owedFrame = null; // the pad came first and already moved the amount
        } else if (carriesPad) {
          b.pending = { frame: i, pre: b.amount };
        }
        /* what dropped since the last thing we knew was spent. A rise
           that no pad explains is the kickoff reset, and isn't anyone's
           boost. */
        const pv = pos.get(car);
        const sp = pv ? Math.hypot(pv.vx, pv.vy, pv.vz) : 0;
        if (now < b.amount && (active || counting) && b.pending?.frame !== i) {
          spend(car, b.amount - now);
          /* Used while supersonic: the car was supersonic at both ends
             of the burn. Boost is only sampled every few frames, so a
             drop is a stretch of boosting between two samples — judged
             on either end alone it lands on the wrong side of a speed
             change and misses ballchasing's figure by 2-3x. The least
             exact column here. */
          if (sp >= SUPERSONIC && (b.lastSpeed ?? 0) >= SUPERSONIC) {
            const k = keyOfCar(car);
            if (k) acc(k).usedSuper += b.amount - now;
          }
        }
        b.lastSpeed = sp;
        b.amount = now;
        b.seen = true;
      } else if (attr.PickupNew && what === "TAGame.VehiclePickup_TA:NewReplicatedPickupData") {
        const car = attr.PickupNew.instigator;
        /* a pad respawns at every kickoff and is announced with the
           last pickup it saw — a memory, not a new pickup */
        if (attr.PickupNew.picked_up && car != null && car >= 0 && active && !born.has(u.actor_id)) {
          pickup(u.actor_id, car, i);
        }
      } else if (MECHANICS[what] && attr.Int != null) {
        const m = mech.get(u.actor_id) ?? {};
        m[MECHANICS[what]] = Number(attr.Int);
        mech.set(u.actor_id, m);
      } else if (hasScores && attr.Int != null
                 && (what === "TAGame.PRI_TA:MatchGoals" || what === "TAGame.PRI_TA:MatchAssists")) {
        scored(u.actor_id, what === "TAGame.PRI_TA:MatchGoals" ? "goals" : "assists", Number(attr.Int), i, frame.time);
      } else if (attr.Demolish || attr.DemolishFx || attr.DemolishExtended) {
        /* Newer builds send DemolishExtended, which names the attacker's
           PlayerReplicationInfo outright; older ones name only the car. */
        const d = attr.Demolish ?? attr.DemolishFx ?? attr.DemolishExtended;
        if (d.self_demolish) continue;
        const car = (v) => (v && typeof v === "object" ? v.actor : v);
        const priActor = d.attacker_pri?.active ? d.attacker_pri.actor : carPri.get(car(d.attacker));
        const by = priKey.get(priActor);
        const to = keyOfCar(car(d.victim));
        /* the game announces each demolition twice, up to ~4s apart */
        const once = `${priActor}:${car(d.victim)}`;
        const seen = lastDemo.get(once);
        if (seen && !seen.paired && frame.time - seen.t < 10) {
          seen.paired = true; // the repeat of one we already counted
          continue;
        }
        lastDemo.set(once, { t: frame.time, paired: false });
        if (by) acc(by).demoInflicted++;
        if (to) acc(to).demoTaken++;
        /* which half of the field it happened in: each side's own half is
           its defensive half (blue defends -y). Ballchasing places a demo
           where the ATTACKER was — a car it hit near midfield can already
           have drifted across, and judging by the victim split one of its
           midfield demos the other way — and splits both the inflicted and
           the taken columns by that one place. */
        const at = pos.get(car(d.attacker)) ?? pos.get(car(d.victim));
        const attackerSide = priTeam.get(priActor);
        const victimSide = priTeam.get(carPri.get(car(d.victim)));
        if (at) {
          const inOwnHalf = (side) => (side === 0 ? at.y < 0 : at.y > 0);
          if (by && attackerSide != null) acc(by)[inOwnHalf(attackerSide) ? "demoInflictedDef" : "demoInflictedOff"]++;
          if (to && victimSide != null) acc(to)[inOwnHalf(victimSide) ? "demoTakenDef" : "demoTakenOff"]++;
        }
      }
    }

    for (const id of frame.deleted_actors ?? []) {
      spawn.delete(id);
      pos.delete(id);
      carBoost.delete(id);
    }

    /* the interval this frame's state holds for */
    const next = frames[i + 1];
    if (!next) break;
    const dt = next.time - frame.time;
    if (!(dt > 0) || dt > 2 || (sawState && !counting && !(stateName === "PostGoalScored" && frame.time - stateSince < POST_GOAL_SECONDS))) continue;
    step(dt);
  }

  function spend(car, spent) {
    const key = keyOfCar(car);
    if (key) acc(key).used += spent;
  }

  function pickup(pad, car, frameNo) {
    const key = keyOfCar(car);
    const team = teamOfCar(car);
    const p = pos.get(car);
    if (!key || team == null || !p) return;
    const nearBig = BIG_PADS.some(([x, y]) => Math.hypot(p.x - x, p.y - y) < BIG_PAD_REACH);
    /* one pad is always the same size; vote across its pickups so a
       single car clipping past a big pad doesn't relabel a small one */
    const padId = spawn.get(pad) ?? pad;
    const v = padVotes.get(padId) ?? { big: 0, small: 0 };
    v[nearBig ? "big" : "small"]++;
    padVotes.set(padId, v);
    const big = knownBig ? knownBig.has(padId) : v.big > v.small;

    const b = bs(car);
    const value = big ? PAD_VALUE.big : PAD_VALUE.small;
    let pre;
    if (b.pending && frameNo - b.pending.frame <= 2) {
      /* the sample carrying this pad came first: its amount is the
         result, the amount before it is where we started */
      pre = b.pending.pre;
      const expected = Math.min(100, pre + value);
      if (expected > b.amount) spend(car, expected - b.amount);
      b.pending = null;
    } else {
      pre = b.amount;
      b.amount = Math.min(100, pre + value);
      b.owedFrame = frameNo;
    }
    const gain = Math.max(0, Math.min(value, 100 - pre));

    /* the opponent's half is where a pad counts as stolen */
    const stolen = team === 0 ? p.y > STEAL_LINE : p.y < -STEAL_LINE;
    const s = acc(key);
    s.collected += gain;
    s.overfill += value - gain;
    if (big) { s.bigAmt += gain; s.bigN++; } else { s.smallAmt += gain; s.smallN++; }
    if (stolen) {
      s.stolen += gain;
      s.overfillStolen += value - gain;
      if (big) { s.bigAmtStolen += gain; s.bigNStolen++; } else { s.smallAmtStolen += gain; s.smallNStolen++; }
    }
  }

  function step(dt) {
    const players = []; // live cars this step
    for (const [car, pri] of carPri) {
      const key = priKey.get(pri);
      const team = priTeam.get(pri);
      const p = pos.get(car);
      if (!key || team == null || !p || !spawn.has(car)) continue;
      players.push({ car, key, team, p });
    }
    const ballPos = ball != null ? pos.get(ball) : null;

    for (const me of players) {
      const s = acc(me.key);
      const { p } = me;
      const speed = Math.hypot(p.vx, p.vy, p.vz);
      s.time += dt;
      s.speedSum += speed * dt;
      if (stateName !== "Countdown") s.speedTime += dt; // standing on the grid isn't driving
      s.distance += speed * dt;
      if (speed >= SUPERSONIC) s.tSuper += dt;
      else if (speed >= BOOST_SPEED) s.tBoostSpeed += dt;
      else s.tSlow += dt;

      const grounded = onSurface(p);
      if (grounded) s.tGround += dt;
      else if (p.z < LOW_AIR_CEILING) s.tLowAir += dt;
      else s.tHighAir += dt;
      if (handbrake.get(me.car) && grounded) s.tPowerslide += dt;

      /* the field from the player's own end: "forward" is toward the
         goal they attack */
      const fwd = me.team === 0 ? p.y : -p.y;
      if (fwd < -THIRD) s.tDefThird += dt;
      else if (fwd > THIRD) s.tOffThird += dt;
      else s.tNeuThird += dt;
      if (fwd < 0) s.tDefHalf += dt;
      else s.tOffHalf += dt;

      const b = bs(me.car);
      /* boost burned while supersonic: held, with something left to burn */
      s.boostSum += b.amount * dt;
      if (b.amount <= 0.01) s.tZero += dt;
      if (b.amount >= 99.5) s.tFull += dt;
      if (b.amount < 25) s.t0_25 += dt;
      else if (b.amount < 50) s.t25_50 += dt;
      else if (b.amount < 75) s.t50_75 += dt;
      else s.t75_100 += dt;

      if (ballPos) {
        const d = dist3(p, ballPos);
        s.distBall += d * dt;
        if (lastTouchTeam === me.team) { s.distBallPoss += d * dt; s.tPoss += dt; }
        else if (lastTouchTeam != null) { s.distBallNoPoss += d * dt; s.tNoPoss += dt; }
        const ballFwd = me.team === 0 ? ballPos.y : -ballPos.y;
        if (fwd < ballFwd) s.tBehind += dt;
        else s.tFront += dt;
      }

      const mates = players.filter((o) => o.team === me.team && o.car !== me.car);
      if (mates.length) {
        s.distMates += (mates.reduce((n, o) => n + dist3(p, o.p), 0) / mates.length) * dt;
        s.tMates += dt;
      }
    }

    /* rank teammates against each other: rearmost, foremost, nearest
       and furthest from the ball. Meaningless alone, so needs two. */
    for (const team of [0, 1]) {
      const side = players.filter((o) => o.team === team);
      if (side.length < 2) continue;
      const fwdOf = (o) => (team === 0 ? o.p.y : -o.p.y);
      const back = side.reduce((a, o) => (fwdOf(o) < fwdOf(a) ? o : a));
      const front = side.reduce((a, o) => (fwdOf(o) > fwdOf(a) ? o : a));
      acc(back.key).tBack += dt;
      acc(front.key).tForward += dt;
      for (const o of side) acc(o.key).tRanked += dt;
      if (ballPos) {
        const near = side.reduce((a, o) => (dist3(o.p, ballPos) < dist3(a.p, ballPos) ? o : a));
        const far = side.reduce((a, o) => (dist3(o.p, ballPos) > dist3(a.p, ballPos) ? o : a));
        acc(near.key).tClosest += dt;
        acc(far.key).tFarthest += dt;
      }
    }
  }

  /* ---- accumulators -> ballchasing's columns ---- */
  const out = new Map();
  /* Which goals went unassisted: the counters tick alongside the goal
     they belong to (the next goal is never under a kickoff, a replay
     and a countdown away), and the game awards at most one assist per
     goal — the last team-mate to touch before it scored. */
  const soloGoals = new Map(); // key -> goals nobody was given an assist on
  if (hasScores && goalEvents.length) {
    const taken = new Set();
    const assisted = new Set();
    for (let gi = 0; gi < goalEvents.length; gi++) {
      let best = -1;
      const scorer = goalEvents[gi].actor;
      const side = priTeam.get(scorer);
      for (let a = 0; a < assistEvents.length; a++) {
        if (taken.has(a)) continue;
        /* the assist is a team-mate's: never the scorer, never the other side */
        const helper = assistEvents[a].actor;
        if (helper === scorer || (side != null && priTeam.get(helper) != null && priTeam.get(helper) !== side)) continue;
        const d = Math.abs(assistEvents[a].t - goalEvents[gi].t);
        if (d <= 5 && (best < 0 || d < Math.abs(assistEvents[best].t - goalEvents[gi].t))) best = a;
      }
      if (best >= 0) {
        taken.add(best);
        assisted.add(gi);
      }
    }
    for (let gi = 0; gi < goalEvents.length; gi++) {
      const key = priKey.get(goalEvents[gi].actor);
      if (!key) continue; // a bot, or a PRI nobody could identify
      if (!assisted.has(gi)) soloGoals.set(key, (soloGoals.get(key) ?? 0) + 1);
    }
  }
  /* a player who rejoined has two PRIs, each with its own running total */
  const mechanicsOf = (key) => {
    if (!hasMechanics) return {};
    const totals = Object.fromEntries(Object.values(MECHANICS).map((n) => [`mechanics_${n}`, 0]));
    for (const [actor, counts] of mech) {
      if (priKey.get(actor) !== key) continue;
      for (const [n, v] of Object.entries(counts)) totals[`mechanics_${n}`] += v;
    }
    return totals;
  };
  const r = (n, d = 2) => Math.round(n * 10 ** d) / 10 ** d;
  for (const [key, s] of stats) {
    if (s.time < 1) continue; // never really on the pitch
    const T = s.time;
    const pc = (t) => r((t / T) * 100, 3);
    const pcR = (t) => (s.tRanked > 0 ? r((t / s.tRanked) * 100, 3) : null);
    const air = s.tGround + s.tLowAir + s.tHighAir || 1;
    out.set(key, {
      boost_bpm: r((s.used / T) * 60),
      boost_bcpm: r((s.collected / T) * 60),
      boost_avg_amount: r(s.boostSum / T),
      boost_amount_collected: r(s.collected, 1),
      boost_amount_stolen: r(s.stolen, 1),
      boost_amount_collected_big: r(s.bigAmt, 1),
      boost_amount_stolen_big: r(s.bigAmtStolen, 1),
      boost_amount_collected_small: r(s.smallAmt, 1),
      boost_amount_stolen_small: r(s.smallAmtStolen, 1),
      boost_count_collected_big: s.bigN,
      boost_count_stolen_big: s.bigNStolen,
      boost_count_collected_small: s.smallN,
      boost_count_stolen_small: s.smallNStolen,
      boost_amount_overfill: r(s.overfill, 1),
      boost_amount_overfill_stolen: r(s.overfillStolen, 1),
      boost_amount_used_while_supersonic: r(s.usedSuper, 1),
      boost_time_zero_boost: r(s.tZero),
      boost_time_full_boost: r(s.tFull),
      boost_time_boost_0_25: r(s.t0_25),
      boost_time_boost_25_50: r(s.t25_50),
      boost_time_boost_50_75: r(s.t50_75),
      boost_time_boost_75_100: r(s.t75_100),

      movement_avg_speed: r(s.speedSum / (s.speedTime || T), 1),
      movement_total_distance: r(s.distance, 0),
      movement_time_supersonic_speed: r(s.tSuper),
      movement_time_boost_speed: r(s.tBoostSpeed),
      movement_time_slow_speed: r(s.tSlow),
      movement_time_ground: r(s.tGround),
      movement_time_low_air: r(s.tLowAir),
      movement_time_high_air: r(s.tHighAir),
      movement_time_powerslide: r(s.tPowerslide),
      movement_count_powerslide: s.nPowerslide,
      movement_avg_powerslide_duration: s.nPowerslide ? r(s.tPowerslide / s.nPowerslide, 3) : 0,
      movement_avg_speed_percentage: r((s.speedSum / (s.speedTime || T) / TOP_SPEED) * 100, 3),
      movement_percent_slow_speed: pc(s.tSlow),
      movement_percent_boost_speed: pc(s.tBoostSpeed),
      movement_percent_supersonic_speed: pc(s.tSuper),

      positioning_avg_distance_to_ball: r(s.distBall / T, 1),
      positioning_avg_distance_to_ball_possession: s.tPoss ? r(s.distBallPoss / s.tPoss, 1) : null,
      positioning_avg_distance_to_ball_no_possession: s.tNoPoss ? r(s.distBallNoPoss / s.tNoPoss, 1) : null,
      positioning_avg_distance_to_mates: s.tMates ? r(s.distMates / s.tMates, 1) : null,
      positioning_time_defensive_third: r(s.tDefThird),
      positioning_time_neutral_third: r(s.tNeuThird),
      positioning_time_offensive_third: r(s.tOffThird),
      positioning_time_defensive_half: r(s.tDefHalf),
      positioning_time_offensive_half: r(s.tOffHalf),
      positioning_time_behind_ball: r(s.tBehind),
      positioning_time_in_front_ball: r(s.tFront),
      positioning_time_most_back: r(s.tBack),
      positioning_time_most_forward: r(s.tForward),
      positioning_time_closest_to_ball: r(s.tClosest),
      positioning_time_farthest_from_ball: r(s.tFarthest),
      positioning_percent_defensive_third: pc(s.tDefThird),
      positioning_percent_offensive_third: pc(s.tOffThird),
      positioning_percent_neutral_third: pc(s.tNeuThird),
      positioning_percent_defensive_half: pc(s.tDefHalf),
      positioning_percent_offensive_half: pc(s.tOffHalf),
      positioning_percent_behind_ball: pc(s.tBehind),
      positioning_percent_in_front_ball: pc(s.tFront),
      positioning_percent_most_back: pcR(s.tBack),
      positioning_percent_most_forward: pcR(s.tForward),
      positioning_percent_closest_to_ball: pcR(s.tClosest),
      positioning_percent_farthest_from_ball: pcR(s.tFarthest),

      demo_inflicted: s.demoInflicted,
      demo_taken: s.demoTaken,
      demo_inflicted_in_defensive_half: s.demoInflictedDef,
      demo_inflicted_in_offensive_half: s.demoInflictedOff,
      demo_taken_in_defensive_half: s.demoTakenDef,
      demo_taken_in_offensive_half: s.demoTakenOff,
      ...mechanicsOf(key),
      /* only where the game kept the counters — older replays say nothing */
      ...(hasScores ? { solo_goals: soloGoals.get(key) ?? 0 } : {}),
      _air: air, // dropped below; keeps the ground/air split honest
    });
    delete out.get(key)._air;
  }
  const bigPads = new Set([...padVotes].filter(([, v]) => v.big > v.small).map(([id]) => id));
  return { out, bigPads };
}
