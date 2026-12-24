const express = require("express");
const createApi = require("node-haxball");

const app = express();
app.use(express.json({ limit: "20kb" }));

const PORT = Number(process.env.PORT || 10000);
const AUTH_KEY = process.env.BOT_AUTH_KEY || "";

let status = "idle";
let room = null;
let lastError = null;
let ticks = 0;
let lastRole = "waiting";
let activeSettings = null;
let connecting = false;

const panel = `<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ERV Bot · Panel</title>
<style>
*{box-sizing:border-box}body{margin:0;min-height:100vh;background:#0b1020;color:#edf2ff;font-family:Inter,system-ui,Segoe UI,Arial,sans-serif;display:grid;place-items:center;padding:22px}
main{width:min(100%,560px);background:#131b30;border:1px solid #293653;border-radius:18px;padding:26px;box-shadow:0 24px 70px #0006}
.brand{display:flex;align-items:center;gap:12px;margin-bottom:24px}.logo{width:44px;height:44px;border-radius:12px;background:#eef2ff;color:#111827;display:grid;place-items:center;font-weight:900;font-size:22px}.sub{color:#9eacc9;font-size:13px;margin-top:3px}
h1{font-size:23px;margin:0}label{display:block;font-size:13px;color:#c6d2eb;margin:17px 0 7px}
input{width:100%;border:1px solid #354565;background:#0c1428;color:#fff;border-radius:10px;padding:13px 14px;font-size:15px;outline:none}input:focus{border-color:#8aa8ff}
.row{display:grid;grid-template-columns:1fr 1fr;gap:12px}button{margin-top:22px;width:100%;border:0;border-radius:10px;padding:14px;background:#dce6ff;color:#111827;font-weight:800;font-size:15px;cursor:pointer}button:disabled{opacity:.55;cursor:wait}
.status{margin-top:18px;padding:13px;border:1px solid #354565;background:#0c1428;border-radius:10px;color:#c6d2eb;font-size:13px;line-height:1.6}.dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#fbbf24;margin-right:7px}.hint{font-size:12px;color:#91a0bf;margin-top:15px;line-height:1.5}
</style>
</head>
<body><main>
<div class="brand"><div class="logo">E</div><div><h1>ERV Bot</h1><div class="sub">Panel de conexión · HaxBall</div></div></div>
<form id="form">
<label for="room">Enlace de la sala HaxBall</label><input id="room" name="room" type="url" placeholder="https://www.haxball.com/play?c=..." required>
<div class="row">
<div><label for="name">Nombre del bot</label><input id="name" name="name" maxlength="24" value="ERV" required></div>
<div><label for="avatar">Avatar</label><input id="avatar" name="avatar" maxlength="4" value="17" placeholder="17" required></div>
</div>
<button id="submit" type="submit">Entrar a la sala</button>
</form>
<div class="status" id="status"><span class="dot"></span>Esperando configuración.</div>
<div class="hint">El bot entra como jugador. Dejá esta página abierta para consultar el estado. En el plan gratuito de Render puede pausarse por inactividad.</div>
</main>
<script>
const form=document.querySelector('#form'),button=document.querySelector('#submit'),statusBox=document.querySelector('#status');
async function refresh(){try{const r=await fetch('/health');const s=await r.json();const label=s.status==='connected'?'Conectado a la sala':s.status==='connecting'?'Conectando…':s.status==='error'?'Error de conexión':s.status==='disconnected'?'Desconectado':'Esperando configuración';statusBox.innerHTML='<span class="dot"></span>'+label+(s.botName?' · '+s.botName:'')+(s.error?' · '+s.error:'');}catch(e){statusBox.textContent='No se pudo consultar el estado.'}}
form.addEventListener('submit',async e=>{e.preventDefault();button.disabled=true;button.textContent='Conectando…';statusBox.textContent='Enviando configuración…';try{const r=await fetch('/api/join',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({room:form.room.value,name:form.name.value,avatar:form.avatar.value})});const data=await r.json();statusBox.textContent=data.message||data.error||'Solicitud enviada.';}catch(e){statusBox.textContent='No se pudo conectar con el servicio.';}finally{button.disabled=false;button.textContent='Entrar a la sala';refresh();}});
refresh();setInterval(refresh,4000);
</script></body></html>`;

app.get("/", (_req, res) => res.type("html").send(panel));

app.get("/health", (_req, res) => {
  res.json({
    ok: true,
    bot: "ERV Bot",
    status,
    roomConnected: Boolean(room),
    roomConfigured: Boolean(activeSettings?.roomId),
    roomId: activeSettings?.roomId || null,
    botName: activeSettings?.name || null,
    avatar: activeSettings?.avatar || null,
    ticks,
    role: lastRole,
    error: lastError
  });
});

app.post("/api/join", async (req, res) => {
  const roomInput = String(req.body?.room || "").trim();
  const name = String(req.body?.name || "ERV").trim().slice(0, 24);
  const avatar = String(req.body?.avatar || "17").trim().slice(0, 4);
  let roomId = roomInput;

  try {
    if (/^https?:\/\//i.test(roomInput)) {
      const parsed = new URL(roomInput);
      roomId = parsed.searchParams.get("c") || "";
    }
    if (!/^[A-Za-z0-9_-]{6,80}$/.test(roomId)) {
      return res.status(400).json({ error: "El enlace o ID de la sala no es válido." });
    }
    if (!name) return res.status(400).json({ error: "Escribí un nombre para el bot." });
    if (!avatar) return res.status(400).json({ error: "Escribí un avatar." });
    if (connecting || room) {
      return res.status(409).json({ error: "El bot ya está conectando o está dentro de una sala. Reiniciá el servicio para cambiar de sala." });
    }
    activeSettings = { roomId, name, avatar };
    lastError = null;
    ticks = 0;
    startBot(activeSettings).catch((error) => {
      lastError = error?.message || String(error);
      status = "error";
      connecting = false;
      console.error("ERV startup failed:", lastError);
    });
    return res.json({ ok: true, message: "Configuración recibida. ERV está intentando entrar a la sala." });
  } catch (error) {
    return res.status(400).json({ error: error?.message || "No se pudo procesar la configuración." });
  }
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(\`ERV Bot panel listening on \${PORT}\`);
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

function directionKeys(dx, dy) {
  const threshold = 0.22;
  return {
    x: dx > threshold ? 1 : dx < -threshold ? -1 : 0,
    y: dy > threshold ? 1 : dy < -threshold ? -1 : 0
  };
}

async function startBot(settings) {
  connecting = true;
  status = "connecting";
  const API = createApi();
  const { Room, Utils } = API;
  let activeRoom = null;

  const config = Object.create(API.RoomConfig.prototype);
  API.RoomConfig.call(config, {
    name: settings.name,
    version: "0.1.0",
    author: "ERV Bot",
    description: "Autonomous team-playing HaxBall client",
    allowFlags: API.AllowFlags.JoinRoom
  });
  config.initialize = function () {};
  config.finalize = function () {};
  config.onGameTick = function () {
    if (!activeRoom) return;
    try { think(activeRoom, Utils); }
    catch (error) {
      lastError = error?.message || String(error);
      console.error("Decision loop error:", lastError);
    }
  };

  let authObj;
  if (AUTH_KEY) authObj = await Utils.authFromKey(AUTH_KEY);
  else {
    const generated = await Utils.generateAuth();
    authObj = generated[1];
  }

  Room.join(
    { id: settings.roomId, authObj },
    {
      storage: { player_name: settings.name, avatar: settings.avatar },
      config,
      onOpen: (openedRoom) => {
        activeRoom = openedRoom;
        room = openedRoom;
        connecting = false;
        status = "connected";
        lastError = null;
        console.log(\`Connected to room: \${openedRoom.name || settings.roomId}\`);
        console.log(\`Player id: \${openedRoom.currentPlayerId}; name: \${settings.name}\`);
        openedRoom.sendChat(\`\${settings.name} conectado.\`);
      },
      onClose: (reason) => {
        activeRoom = null;
        room = null;
        connecting = false;
        status = "disconnected";
        console.warn("Room connection closed:", reason || "no reason supplied");
      },
      onError: (error) => {
        lastError = error?.message || String(error);
        connecting = false;
        status = "error";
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
  const nearestMate = teammates.reduce((best, item) => !best || item.distBall < best.distBall ? item : best, null);
  const isFirstDefender = !nearestMate || myBallDistance <= nearestMate.distBall + 8;
  const attackX = me.team === 1 ? 1 : -1;
  const goal = { x: attackX * 430, y: 0 };
  const goalDistance = distance(ball, goal);
  let target;
  let role;

  if (isFirstDefender) {
    target = { x: ball.x - attackX * 8, y: ball.y };
    role = ball.x * attackX < -90 ? "defender" : "midfielder";
  } else {
    const side = mine.y <= ball.y ? -1 : 1;
    target = {
      x: Math.max(-360, Math.min(360, ball.x + attackX * 105)),
      y: Math.max(-170, Math.min(170, ball.y + side * 95))
    };
    role = goalDistance < 260 ? "striker" : "support";
  }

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
    target = passTarget && goalDistance > 250 ? passTarget.pos : goal;
  }

  for (const mate of teammates) {
    if (distance(target, mate.pos) < 34) {
      target = { x: target.x, y: Math.max(-185, Math.min(185, target.y + (target.y >= 0 ? -55 : 55))) };
    }
  }

  const move = directionKeys(target.x - mine.x, target.y - mine.y);
  activeRoom.setKeyState(Utils.keyState(move.x, move.y, kick));
  lastRole = role;
}
