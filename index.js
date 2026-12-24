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
let pendingJoin = null;
let connectionTimer = null;
let lastConnInfo = null;
let lastKickAt = 0;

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
    connection: lastConnInfo,
    error: lastError
  });
});

app.post("/api/join", async (req, res) => {
  const roomInput = String(req.body?.room || "").trim();
  const name = String(req.body?.name || "ERV").trim().slice(0, 24);
  const avatar = String(req.body?.avatar || "17").trim().slice(0, 4);
  const password = String(req.body?.password || "");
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
    activeSettings = { roomId, name, avatar, password };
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
  console.log(`ERV Bot panel listening on ${PORT}`);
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
  // Reutiliza el mismo proxy de señalización HTTP/WebSocket que usa Vitor Kloy.
  // En Node, node-haxball recibe la configuración como segundo argumento.
  const API = createApi(undefined, {
    proxy: {
      WebSocketUrl: process.env.HAXBALL_PROXY_WS || "wss://node-haxball.onrender.com/",
      HttpUrl: process.env.HAXBALL_PROXY_HTTP || "https://node-haxball.onrender.com/rs/"
    }
  });
  const { Room, Utils } = API;

  let authObj;
  if (AUTH_KEY) authObj = await Utils.authFromKey(AUTH_KEY);
  else {
    const generated = await Utils.generateAuth();
    authObj = generated[1];
  }

  const callbacks = {
    storage: { player_name: settings.name, avatar: settings.avatar },
    onConnInfo: (info) => {
      lastConnInfo = typeof info === "string" ? info : JSON.stringify(info);
      console.log("ERV connection info:", lastConnInfo);
    },
    onOpen: (openedRoom) => {
      clearTimeout(connectionTimer);
      pendingJoin = null;
      room = openedRoom;
      connecting = false;
      status = "connected";
      lastError = null;
      console.log("ERV joined room:", openedRoom.name || settings.roomId);
      console.log("ERV player:", openedRoom.currentPlayerId, settings.name);

      // Client game callbacks belong to the joined room, not RoomConfig.
      openedRoom.onGameTick = () => {
        try { think(openedRoom); }
        catch (error) {
          lastError = error?.message || String(error);
          console.error("ERV decision loop error:", lastError);
        }
      };
      openedRoom.onGameStart = () => {
        lastRole = "starting";
        openedRoom.setKeyState(0);
      };
      openedRoom.onGameStop = () => {
        lastRole = "paused";
        openedRoom.setKeyState(0);
      };
      openedRoom.onPlayerTeamChange = (playerId, teamId) => {
        if (playerId === openedRoom.currentPlayerId && teamId === 0) {
          lastRole = "spectator";
          openedRoom.setKeyState(0);
        }
      };
      if (openedRoom.gameState) openedRoom.onGameTick();
      try { openedRoom.sendChat(settings.name + " conectado."); } catch (_) {}
    },
    onClose: (reason) => {
      clearTimeout(connectionTimer);
      const code = reason?.code ?? reason?.a1 ?? null;
      let message = reason?.message || "";
      if (!message) {
        try { message = reason?.toString?.() || ""; } catch (_) {}
      }
      if (code === 8) message = "Código 8: falló la conexión WebRTC con el anfitrión (red/NAT o proxy).";
      else if (code === 5) message = "Contraseña incorrecta.";
      else if (!message || message === "[object Object]") {
        message = code == null ? "Conexión cerrada." : "Conexión cerrada (código " + code + ").";
      }
      lastError = message;
      console.warn("ERV connection closed:", message, "code:", code);
      room = null;
      pendingJoin = null;
      connecting = false;
      status = "disconnected";
      lastRole = "disconnected";
    },
    onError: (error) => {
      clearTimeout(connectionTimer);
      lastError = error?.message || String(error);
      console.error("ERV connection error:", lastError);
      connecting = false;
      status = "error";
      pendingJoin = null;
    }
  };

  connectionTimer = setTimeout(() => {
    if (connecting) {
      lastError = "Tiempo agotado: el anfitrión no completó la conexión WebRTC.";
      status = "error";
      connecting = false;
      try { pendingJoin?.cancel?.(); } catch (_) {}
      console.warn(lastError);
    }
  }, 30000);

  pendingJoin = Room.join({
    id: settings.roomId,
    password: settings.password || undefined,
    authObj
  }, callbacks);
}

function getTeamId(player) {
  if (!player) return 0;
  if (typeof player.team === "number") return player.team;
  return typeof player.team?.id === "number" ? player.team.id : 0;
}

function pointOf(disc) {
  if (!disc) return null;
  for (const candidate of [disc.ext, disc]) {
    const p = candidate?.pos || candidate;
    if (!p) continue;
    const x = Array.isArray(p) ? Number(p[0]) : Number(p.x);
    const y = Array.isArray(p) ? Number(p[1]) : Number(p.y);
    if (Number.isFinite(x) && Number.isFinite(y)) return { x, y };
  }
  return null;
}

function encodeKeyState(dx, dy, kick) {
  let state = 0;
  if (dy < 0) state |= 1;
  if (dy > 0) state |= 2;
  if (dx < 0) state |= 4;
  if (dx > 0) state |= 8;
  if (kick) state |= 16;
  return state;
}

function directionKeys(dx, dy) {
  const length = Math.hypot(dx, dy);
  if (length < 8) return { x: 0, y: 0 };
  const nx = dx / length, ny = dy / length;
  return {
    x: nx > 0.25 ? 1 : nx < -0.25 ? -1 : 0,
    y: ny > 0.25 ? 1 : ny < -0.25 ? -1 : 0
  };
}

function think(activeRoom) {
  ticks += 1;
  const me = activeRoom.currentPlayer;
  const myTeam = getTeamId(me);
  if (!me || (myTeam !== 1 && myTeam !== 2)) {
    lastRole = "spectator";
    activeRoom.setKeyState(0);
    return;
  }

  const ballDisc = activeRoom.getBall?.(true) || activeRoom.getBall?.();
  const ball = pointOf(ballDisc);
  const myDisc = activeRoom.getPlayerDisc?.(activeRoom.currentPlayerId, true) ||
    activeRoom.getPlayerDisc?.(activeRoom.currentPlayerId) || me.disc;
  const mine = pointOf(myDisc);
  if (!ball || !mine) {
    activeRoom.setKeyState(0);
    lastRole = "waiting";
    return;
  }

  const players = Array.isArray(activeRoom.state?.players) ? activeRoom.state.players : [];
  const teammates = [];
  const opponents = [];
  for (const player of players) {
    if (!player || player.id === activeRoom.currentPlayerId || !player.disc) continue;
    const pos = pointOf(player.disc);
    if (!pos) continue;
    const team = getTeamId(player);
    const entry = { player, pos, distBall: distance(pos, ball) };
    if (team === myTeam) teammates.push(entry);
    else if (team === (myTeam === 1 ? 2 : 1)) opponents.push(entry);
  }

  const myBallDistance = distance(mine, ball);
  const nearestMate = teammates.reduce((best, item) =>
    !best || item.distBall < best.distBall ? item : best, null);
  const firstToBall = !nearestMate || myBallDistance <= nearestMate.distBall + 8;
  const attackX = myTeam === 1 ? 1 : -1;
  const goal = { x: attackX * 430, y: 0 };
  const goalDistance = distance(ball, goal);

  let target;
  let role;
  if (firstToBall) {
    target = { x: ball.x - attackX * 10, y: ball.y };
    role = ball.x * attackX < -90 ? "defender" : "pressing";
  } else {
    const side = mine.y <= ball.y ? -1 : 1;
    target = {
      x: Math.max(-360, Math.min(360, ball.x + attackX * 105)),
      y: Math.max(-170, Math.min(170, ball.y + side * 95))
    };
    role = goalDistance < 260 ? "attacker-support" : "midfielder-support";
  }

  let passTarget = null;
  if (myBallDistance < 42 && teammates.length) {
    passTarget = teammates
      .filter((mate) => (mate.pos.x - ball.x) * attackX > 35)
      .map((mate) => ({
        ...mate,
        pressure: opponents.reduce((min, opp) =>
          Math.min(min, distance(opp.pos, mate.pos)), Infinity)
      }))
      .sort((a, b) => b.pressure - a.pressure)[0] || null;
  }

  let kick = false;
  if (myBallDistance < 39) {
    kick = true;
    target = passTarget && goalDistance > 250 ? passTarget.pos : goal;
    role = passTarget && goalDistance > 250 ? "passing" : "shooting";
  }

  for (const mate of teammates) {
    if (distance(target, mate.pos) < 34) {
      target = {
        x: target.x,
        y: Math.max(-185, Math.min(185, target.y + (target.y >= 0 ? -55 : 55)))
      };
    }
  }

  const move = directionKeys(target.x - mine.x, target.y - mine.y);
  const now = Date.now();
  const canKick = kick && now - lastKickAt > 350;
  if (canKick) lastKickAt = now;
  activeRoom.setKeyState(encodeKeyState(move.x, move.y, canKick));
  lastRole = role;
}
