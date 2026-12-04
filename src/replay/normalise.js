/* rrrocket's JSON -> one game's result and player lines.
 *
 * rrrocket (https://github.com/nickbabcock/rrrocket) decodes a Rocket League
 * .replay into JSON; `rrrocket -n` includes the network frames, which is what
 * demolitions, overtime and the boost/movement/positioning analysis need.
 * Everything here reads that JSON and nothing else. Each surprise in the
 * format found by parsing real replays is commented where it is handled. */

import { analyseReplay } from "./analysis.js";

/* Rocket League numbers its sides 0 and 1; the game and everyone who
   plays it calls them blue and orange. */
const SIDE = { 0: "blue", 1: "orange" };

/** "OnlinePlatform_Steam" -> "steam", and the same for the rest.
 *  Unknown platforms come back null rather than guessed: a wrong
 *  platform silently fails to match a player, which looks like a
 *  missing account rather than a parsing bug. */
export function platformOf(value) {
  const raw =
    typeof value === "string" ? value : value?.value ?? value?.kind ?? "";
  const name = String(raw).replace(/^OnlinePlatform_/, "").toLowerCase();
  if (name === "steam") return "steam";
  if (name === "epic") return "epic";
  if (name === "ps4" || name === "ps5" || name === "psynet" || name === "playstation" || name === "dingo")
    return name === "dingo" ? "xbox" : "psn";
  if (name === "xboxone" || name === "xbox") return "xbox";
  if (name === "switch" || name === "nx") return "switch";
  return null;
}

/** The same, from a PRI's UniqueId, which names the platform as the
 *  key of remote_id: { "Steam": "765..." }. */
function fromUniqueId(uniqueId) {
  const remote = uniqueId?.remote_id;
  if (!remote || typeof remote !== "object") return null;
  const [key, value] = Object.entries(remote)[0] ?? [];
  if (!key) return null;
  const id =
    typeof value === "string" || typeof value === "number"
      ? String(value)
      : /* PlayStation is { online_id, name, … } — and the name is not
           the id, which a first-value read would have taken it for.
           Epic ids arrive as { epic_account_id } on some versions. */
        String(value?.online_id ?? Object.values(value ?? {})[0] ?? "");
  return { platform: platformOf(key), platformId: id || null };
}

/** "steam:765…" for a PRI's UniqueId — the key both the demolition
 *  count and the deeper analysis identify players by. */
export function identityKey(uniqueId) {
  const who = fromUniqueId(uniqueId);
  return who?.platform && who.platformId ? `${who.platform}:${who.platformId}` : null;
}

/** A player's account id from their PlayerStats entry.
 *
 *  OnlineID is only the id for platforms that fit in a number (Steam,
 *  Xbox). An Epic player's OnlineID is "0" — their id is the 32-hex
 *  EpicAccountId inside PlayerID — and reading OnlineID made every Epic
 *  player "epic:0", matched to nobody. That is what stopped the first
 *  report of Season 4. PlayStation's lives in NpId, also not OnlineID. */
function accountIdOf(stat, platform) {
  const f = stat?.PlayerID?.fields ?? {};
  if (platform === "epic") {
    const epic = String(f.EpicAccountId ?? "").trim().toLowerCase();
    return epic || null;
  }
  const online = stat?.OnlineID != null ? String(stat.OnlineID) : "";
  if (online && online !== "0") return online;
  const uid = f.Uid != null ? String(f.Uid) : "";
  if (uid && uid !== "0") return uid;
  const np = f.NpId?.fields?.Handle?.fields?.Data;
  if (np && String(np) !== "0") return String(np);
  return null;
}

/** "2017-08-09 20-58-07" -> an ISO string, because reporting sorts a
 *  series by this to decide which game was game 1.
 *
 *  Two formats, not one. Current replays are "2017-08-09 20-58-07";
 *  older ones are "2016-09-08:19-35" — colon, and no seconds. Left as
 *  it was found, a mixed set sorts by the shape of the string rather
 *  than by time, and the games in a series come out in the wrong
 *  order. */
function replayDate(raw) {
  const m = /^(\d{4})-(\d{2})-(\d{2})[ T:](\d{2})-(\d{2})(?:-(\d{2}))?$/.exec(
    String(raw ?? "").trim()
  );
  if (!m) return typeof raw === "string" ? raw : null;
  const [, y, mo, d, h, mi, s] = m;
  return `${y}-${mo}-${d}T${h}:${mi}:${s ?? "00"}Z`;
}

/* ------------------------------------------------------------------
   Demolitions, from the frames
   ------------------------------------------------------------------ */

/** platform:id -> demolitions inflicted.
 *
 *  Actors appear and disappear through a match — a player who
 *  rejoins gets a new car actor — so the links are followed as the
 *  frames run rather than built once at the end. */
function demolitionsByPlayer(replay) {
  const frames = replay?.network_frames?.frames;
  if (!Array.isArray(frames)) return new Map();

  const objects = replay.objects ?? [];
  const nameOf = (id) => (id >= 0 && id < objects.length ? objects[id] : "");

  const priIdentity = new Map(); // PRI actor  -> "steam:765..."
  const carToPri = new Map(); // car actor  -> PRI actor
  const demos = new Map(); // key         -> count
  const lastDemo = new Map(); // attacker:victim -> when last counted

  for (const frame of frames) {
    for (const update of frame.updated_actors ?? []) {
      const attribute = update.attribute;
      if (!attribute) continue;

      if (attribute.UniqueId) {
        const who = fromUniqueId(attribute.UniqueId);
        if (who?.platform && who.platformId) {
          priIdentity.set(update.actor_id, `${who.platform}:${who.platformId}`);
        }
        continue;
      }

      /* A car naming its PlayerReplicationInfo is what ties a physical
         car on the pitch to a person. */
      if (
        attribute.ActiveActor &&
        nameOf(update.object_id) === "Engine.Pawn:PlayerReplicationInfo"
      ) {
        const pri = attribute.ActiveActor.actor;
        if (typeof pri === "number" && pri >= 0) carToPri.set(update.actor_id, pri);
        continue;
      }

      const demolish = attribute.Demolish ?? attribute.DemolishFx ?? attribute.DemolishExtended;
      if (demolish && !demolish.self_demolish) {
        /* announced twice, up to ~4s apart — count it once */
        const victim = typeof demolish.victim === "object" ? demolish.victim?.actor : demolish.victim;
        const once = `${demolish.attacker_pri?.actor ?? demolish.attacker?.actor ?? demolish.attacker}:${victim}`;
        const seen = lastDemo.get(once);
        if (seen && !seen.paired && frame.time - seen.t < 10) {
          seen.paired = true; // the repeat of one we already counted
          continue;
        }
        lastDemo.set(once, { t: frame.time, paired: false });
        /* The attacker is a car; the demo belongs to whoever was
           driving it. An unattributable demo is dropped rather than
           guessed — a wrong name on a stat is worse than a low one. */
        /* DemolishExtended (newer builds) names the attacker's PRI directly */
        const pri = demolish.attacker_pri?.active ? demolish.attacker_pri.actor : carToPri.get(typeof demolish.attacker === "object" ? demolish.attacker?.actor : demolish.attacker);
        const key = pri != null ? priIdentity.get(pri) : null;
        if (key) demos.set(key, (demos.get(key) ?? 0) + 1);
      }
    }
  }

  return demos;
}

/* ------------------------------------------------------------------ */

/** Whether a game went to overtime. The game announces it itself:
 *  `bOverTime` turns true in the network frames once the clock runs out
 *  level. That is the only reliable signal. Neither frames over fps nor
 *  the header's TotalSecondsPlayed can tell — frames are not recorded at
 *  a steady rate (a 325s game had 264s of them), and regulation games
 *  overrun 300s by up to ~10s of post-goal time while the shortest
 *  overtime seen ran 314s.
 *
 *  Without network frames (the header-only fallback after a patch) it
 *  falls back to the played time, a little past regulation. null means
 *  the replay can't say. */
function overtimeOf(replay) {
  const frames = replay?.network_frames?.frames;
  if (Array.isArray(frames)) {
    const objects = replay.objects ?? [];
    const ids = new Set();
    objects.forEach((name, id) => {
      if (name === "TAGame.GameEvent_Soccar_TA:bOverTime") ids.add(id);
    });
    if (ids.size) {
      for (const frame of frames) {
        for (const update of frame.updated_actors ?? []) {
          if (ids.has(update.object_id) && update.attribute?.Boolean === true) return true;
        }
      }
      return false;
    }
  }
  const played = Number(replay?.properties?.TotalSecondsPlayed);
  if (Number.isFinite(played) && played > 0) return played > 312;
  return null;
}

/** One rrrocket JSON document -> the shape reporting expects. */
export function normaliseRrrocket(replay) {
  const props = replay?.properties ?? {};
  const stats = Array.isArray(props.PlayerStats) ? props.PlayerStats : [];
  const demos = demolitionsByPlayer(replay);
  /* boost, movement and positioning. Best-effort: a replay the analysis
     can't make sense of still gives its result and core stats. */
  let analysis = new Map();
  try {
    analysis = new Map(
      [...analyseReplay(replay, identityKey)].map(([k, v]) => [k.toLowerCase(), v])
    );
  } catch (err) {
    console.warn(`[replay] analysis failed: ${err?.message ?? err}`);
  }

  /* A team that scored nothing has no score property at all rather
     than a zero, so a missing one is 0 — not unknown. */
  const goalsFor = { blue: Number(props.Team0Score ?? 0), orange: Number(props.Team1Score ?? 0) };

  /* Team -1 is somebody in the lobby who wasn't in the game — a
     spectator, or a sub waiting on the bench. They carry all-zero
     stats, and defaulting them onto blue put four or five "players" on
     one side, which is enough to stop a report matching its fixture. */
  const players = stats.filter((p) => p.Team === 0 || p.Team === 1).map((p) => {
    const platform = platformOf(p.Platform);
    const platformId = accountIdOf(p, platform);
    return {
      side: SIDE[p.Team] ?? "blue",
      platform,
      platformId,
      name: p.Name ?? null,
      goals: Number(p.Goals ?? 0),
      assists: Number(p.Assists ?? 0),
      saves: Number(p.Saves ?? 0),
      shots: Number(p.Shots ?? 0),
      score: Number(p.Score ?? 0),
      demos: demos.get(`${platform}:${platformId}`) ?? 0,
      advanced: analysis.get(`${platform}:${platformId}`.toLowerCase()) ?? null,
      bot: Boolean(p.bBot),
    };
  });

  /* Rocket League has no MVP field; it is the highest score on the
     winning side, which is how the game itself awards it. A draw has
     no winner and so no MVP. */
  const winning =
    goalsFor.blue === goalsFor.orange
      ? null
      : goalsFor.blue > goalsFor.orange
        ? "blue"
        : "orange";
  let mvpKey = null;
  if (winning) {
    const best = players
      .filter((p) => p.side === winning)
      .sort((a, b) => b.score - a.score)[0];
    if (best) mvpKey = `${best.platform}:${best.platformId}`;
  }

  const side = (which) => ({
    goals: goalsFor[which],
    players: players
      /* Bots are dropped, not reported. A private match with a bot in
         it would otherwise put a player with no platform and id 0 into
         every replay — and straight onto the staff list of people
         whose stats went unrecorded, forever. */
      .filter((p) => p.side === which && !p.bot)
      .map(({ side: _side, bot: _bot, ...p }) => ({
        ...p,
        mvp: mvpKey && `${p.platform}:${p.platformId}` === mvpKey ? 1 : 0,
      })),
  });

  const frames = Number(props.NumFrames ?? 0);
  const fps = Number(props.RecordFPS ?? 30) || 30;

  return {
    /* The replay's own id, which the games table stores. It used to
       hold a ballchasing id; this is the same idea from the file
       itself, and it still identifies one game uniquely. */
    ballchasingId: props.Id ?? null,
    date: replayDate(props.Date),
    /* the clock the players saw, not frames over fps — frames are not
       recorded at a steady rate and under-count a long game */
    duration: Number(props.TotalSecondsPlayed) > 0
      ? Math.round(Number(props.TotalSecondsPlayed))
      : frames > 0 ? Math.round(frames / fps) : null,
    overtime: overtimeOf(replay) ?? (frames > 0 ? frames / fps > 300 : false),
    blue: side("blue"),
    orange: side("orange"),
  };
}
