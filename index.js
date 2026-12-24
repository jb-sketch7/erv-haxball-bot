const express = require("express");
const createApi = require("node-haxball");

const app = express();
const PORT = Number(process.env.PORT || 10000);
const ROOM_ID = process.env.ROOM_ID || "";
const BOT_NAME = process.env.BOT_NAME || "ERV";
const BOT_AVATAR = process.env.BOT_AVATAR || "17";
const AUTH_KEY = process.env.BOT_AUTH_KEY || "";

let status = "waiting_for_room";
let room = null;
let lastError = null;
let ticks = 0;
let lastRole = "waiting";

app.get("/", (_req, res) => {
  res.type("text").send("ERV Bot is online. Check /health for status.");
});

app.get("/health", (_req, res) => {
  res.json({
    ok: true,
    bot: "ERV Bot",
    status,
    roomConnected: Boolean(room),
    roomConfigured: Boolean(ROOM_ID),
    ticks,
    role: lastRole,
    error: lastError
  });
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(`ERV Bot service listening on ${PORT}`);
  if (!ROOM_ID) {
    console.log("ROOM_ID is missing. Set it in Render environment variables to connect the bot.");
    return;
  }
  startBot().catch((error) => {
    lastError = error?.message || String(error);
    status = "error";
    console.error("ERV startup failed:", lastError);
  });
});

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function pointOf(disc) {
  if (!disc) return null;
  const p = disc.pos || disc;
  if (!Array.isArray(p) || p.length < 2) return null;
  return { x: Number(p[0]), y: Number(p[1]) };
}

function velocityOf(disc) {
  const v = disc?.speed;
  if (!Array.isArray(v) || v.length < 2) return { x: 0, y: 0 };
  return { x: Number(v[0]) || 0, y: Number(v[1]) || 0 };
}

function directionKeys(dx, dy) {
  const threshold = 0.22;
  return {
    x: dx > threshold ? 1 : dx < -threshold ? -1 : 0,
    y: dy > threshold ? 1 : dy < -threshold ? -1 : 0
  };
}

async function startBot() {
  const API = createApi();
  const { Room, Utils } = API;

  let activeRoom = null;
  const config = Object.create(API.RoomConfig.prototype);
  API.RoomConfig.call(config, {
    name: "ERV Bot",
    version: "0.1.0",
    author: "ERV Bot",
    description: "Autonomous team-playing HaxBall client",
    allowFlags: API.AllowFlags.JoinRoom
  });
  config.initialize = function () {};
  config.finalize = function () {};
  config.onGameTick = function () {
    if (!activeRoom) return;
    try {
      think(activeRoom, Utils);
    } catch (error) {
      lastError = error?.message || String(error);
      console.error("Decision loop error:", lastError);
    }
  };

  let authObj;
  if (AUTH_KEY) {
    authObj = await Utils.authFromKey(AUTH_KEY);
  } else {
    const generated = await Utils.generateAuth();
    authObj = generated[1];
    console.warn("No BOT_AUTH_KEY set. This session will use a temporary HaxBall identity.");
  }

  status = "connecting";
  Room.join(
    { id: ROOM_ID, authObj },
    {
      storage: {
        player_name: BOT_NAME,
        avatar: BOT_AVATAR
      },
      config,
      onOpen: (openedRoom) => {
        activeRoom = openedRoom;
        room = openedRoom;
        status = "connected";
        lastError = null;
        console.log(`Connected to room: ${openedRoom.name || ROOM_ID}`);
        console.log(`Player id: ${openedRoom.currentPlayerId}; name: ${BOT_NAME}`);
        openedRoom.sendChat("ERV Bot conectado.");
      },
      onClose: (reason) => {
        activeRoom = null;
        room = null;
        status = "disconnected";
        console.warn("Room connection closed:", reason || "no reason supplied");
      },
      onError: (error) => {
        lastError = error?.message || String(error);
        console.error("HaxBall connection error:", lastError);
      }
    }
  );

}

function think(activeRoom, Utils) {
  ticks += 1;

  const me = activeRoom.currentPlayer;
  if (!me || (me.team !== 1 && me.team !== 2)) {
    lastRole = "spectator";
    activeRoom.setKeyState(Utils.keyState(0, 0, false));
    return;
  }

  const ballDisc = activeRoom.getBall(true) || activeRoom.getBall();
  const ball = pointOf(ballDisc);
  const myDisc = activeRoom.getPlayerDisc(activeRoom.currentPlayerId, true) ||
    activeRoom.getPlayerDisc(activeRoom.currentPlayerId);
  const mine = pointOf(myDisc);

  if (!ball || !mine) {
    activeRoom.setKeyState(Utils.keyState(0, 0, false));
    return;
  }

  const players = Array.isArray(activeRoom.state?.players) ? activeRoom.state.players : [];
  const teammates = [];
  const opponents = [];

  for (const player of players) {
    if (!player || player.id === activeRoom.currentPlayerId || !player.disc) continue;
    const p = pointOf(player.disc);
    if (!p) continue;
    const entry = { player, pos: p, distBall: distance(p, ball) };
    if (player.team === me.team) teammates.push(entry);
    else if (player.team === (me.team === 1 ? 2 : 1)) opponents.push(entry);
  }

  const myBallDistance = distance(mine, ball);
  const nearestMate = teammates.reduce(
    (best, item) => !best || item.distBall < best.distBall ? item : best,
    null
  );
  const isFirstDefender = !nearestMate || myBallDistance <= nearestMate.distBall + 8;

  // Red normally attacks right; blue normally attacks left.
  // The decision layer uses the live team value, so it follows team switches.
  const attackX = me.team === 1 ? 1 : -1;
  const goal = { x: attackX * 430, y: 0 };
  const goalDistance = distance(ball, goal);

  let target;
  let role;

  if (isFirstDefender) {
    target = { x: ball.x - attackX * 8, y: ball.y };
    role = ball.x * attackX < -90 ? "defender" : "midfielder";
  } else {
    // Move into a passing lane instead of following the same ball line.
    const side = mine.y <= ball.y ? -1 : 1;
    const forward = ball.x + attackX * 105;
    const supportX = Math.max(-360, Math.min(360, forward));
    const supportY = Math.max(-170, Math.min(170, ball.y + side * 95));
    target = { x: supportX, y: supportY };
    role = goalDistance < 260 ? "striker" : "support";
  }

  // Prefer a forward pass when a teammate is clearly ahead and not tightly marked.
  let passTarget = null;
  if (myBallDistance < 42 && teammates.length) {
    passTarget = teammates
      .filter((mate) => (mate.pos.x - ball.x) * attackX > 35)
      .map((mate) => ({
        ...mate,
        pressure: opponents.reduce((min, opp) => Math.min(min, distance(opp.pos, mate.pos)), Infinity)
      }))
      .sort((a, b) => b.pressure - a.pressure)[0] || null;
  }

  let kick = false;
  if (myBallDistance < 39) {
    kick = true;
    if (passTarget && goalDistance > 250) {
      target = passTarget.pos;
    } else {
      target = goal;
    }
  }

  // Avoid standing directly on a teammate while supporting.
  for (const mate of teammates) {
    if (distance(target, mate.pos) < 34) {
      target = {
        x: target.x,
        y: Math.max(-185, Math.min(185, target.y + (target.y >= 0 ? -55 : 55)))
      };
    }
  }

  const move = directionKeys(target.x - mine.x, target.y - mine.y);
  activeRoom.setKeyState(Utils.keyState(move.x, move.y, kick));
  lastRole = role;
}
