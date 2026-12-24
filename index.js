const express = require("express");
const { Pool } = require("pg");
const app = express();
app.use(express.json({limit:"100kb"}));
const pool = process.env.DATABASE_URL ? new Pool({
  connectionString: process.env.DATABASE_URL,
  ssl: { rejectUnauthorized: false },
  max: 3,
  idleTimeoutMillis: 30000,
  connectionTimeoutMillis: 10000
}) : null;
let dbReady = false;
const rate = new Map();
async function initDatabase() {
  if (!pool) return;
  await pool.query(`
    CREATE TABLE IF NOT EXISTS public.erv_training_events (
      id BIGSERIAL PRIMARY KEY,
      session_id TEXT NOT NULL,
      event_type TEXT NOT NULL,
      payload JSONB NOT NULL,
      created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
  `);
  await pool.query("CREATE INDEX IF NOT EXISTS erv_training_events_session_idx ON public.erv_training_events (session_id, created_at DESC)");
  await pool.query("CREATE INDEX IF NOT EXISTS erv_training_events_type_idx ON public.erv_training_events (event_type, created_at DESC)");
  dbReady = true;
  console.log("ERV training database ready");
}

const PORT = Number(process.env.PORT || 10000);

let client = { status:"idle", roomConnected:false, roomConfigured:false, roomId:null, botName:"ERV", avatar:"17", ticks:0, role:"disconnected", connection:null, error:null };

const panel = `<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ERV Bot · Panel</title>
<style>
*{box-sizing:border-box}body{margin:0;min-height:100vh;background:#0b1020;color:#edf2ff;font-family:Inter,system-ui,Arial;display:grid;place-items:center;padding:22px}
main{width:min(100%,560px);background:#131b30;border:1px solid #293653;border-radius:18px;padding:26px;box-shadow:0 24px 70px #0006}
.brand{display:flex;align-items:center;gap:12px;margin-bottom:24px}.logo{width:44px;height:44px;border-radius:12px;background:#eef2ff;color:#111827;display:grid;place-items:center;font-weight:900;font-size:22px}
h1{font-size:23px;margin:0}.sub,.hint{color:#9eacc9;font-size:13px;margin-top:5px;line-height:1.5}
label{display:block;font-size:13px;color:#c6d2eb;margin:17px 0 7px}input{width:100%;border:1px solid #354565;background:#0c1428;color:#fff;border-radius:10px;padding:13px 14px;font-size:15px;outline:none}
.row{display:grid;grid-template-columns:1fr 1fr;gap:12px}button{margin-top:22px;width:100%;border:0;border-radius:10px;padding:14px;background:#dce6ff;color:#111827;font-weight:800;font-size:15px;cursor:pointer}button:disabled{opacity:.55}
#stop{background:#354565;color:white;margin-top:10px}.status{margin-top:18px;padding:13px;border:1px solid #354565;background:#0c1428;border-radius:10px;color:#c6d2eb;font-size:13px;line-height:1.6;overflow-wrap:anywhere}
.training{margin-top:18px;padding:14px;border:1px solid #354565;background:#0c1428;border-radius:12px}.training h2{font-size:15px;margin:0 0 10px}.training select{width:100%;border:1px solid #354565;background:#131b30;color:#fff;border-radius:9px;padding:11px}.training button{margin-top:10px;padding:10px;font-size:13px}.metrics{font-size:12px;color:#aebcda;line-height:1.7;margin-top:10px;white-space:pre-line}</style></head><body><main>
<div class="brand"><div class="logo">E</div><div><h1>ERV Bot</h1><div class="sub">Conexión HaxBall desde tu navegador</div></div></div>
<form id="form">
<label for="room">Enlace de la sala HaxBall</label><input id="room" type="url" placeholder="https://www.haxball.com/play?c=..." required>
<label for="password">Contraseña (si tiene)</label><input id="password" type="password" autocomplete="off">
<div class="row"><div><label for="name">Nombre</label><input id="name" maxlength="24" value="ERV" required></div><div><label for="avatar">Avatar</label><input id="avatar" maxlength="4" value="17" required></div></div>
<button id="join" type="submit">Entrar a la sala</button><button id="stop" type="button">Desconectar</button>
</form>
<div class="status" id="status">Listo. Usá únicamente salas propias, privadas o con permiso del anfitrión.</div>
<section class="training"><h2>Centro de entrenamiento</h2><label for="mode">Modo de ERV</label><select id="mode"><option value="play">Jugar</option><option value="observe">Observar partida</option><option value="practice">Entrenamiento guiado</option></select><div class="metrics" id="samples">0 situaciones guardadas</div><div class="metrics" id="analysis">Esperando una partida para analizar.</div><button id="export" type="button">Exportar ejemplos de entrenamiento</button><button id="resetTraining" type="button" style="background:#6b2938;color:#fff">Borrar conocimientos y reiniciar entrenamiento</button><div class="hint">Esto elimina los ejemplos guardados en este navegador. No modifica el código ni la estrategia base de ERV.</div></section><div class="hint">ERV ahora conecta desde este navegador. Mantené esta pestaña abierta mientras juega. Si la cerrás, el bot se desconecta.</div>
</main>
<script src="https://cdn.jsdelivr.net/gh/wxyz-abcd/node-haxball@latest/examples_web/src/vendor/json5.min.js"></script>
<script src="https://cdn.jsdelivr.net/gh/wxyz-abcd/node-haxball@latest/examples_web/src/vendor/pako-jszip.min.js"></script>
<script src="https://cdn.jsdelivr.net/gh/wxyz-abcd/node-haxball@latest/src/api.js"></script>
<script>
const $=id=>document.getElementById(id);
const form=$('form'),statusBox=$('status'),joinBtn=$('join');
let joined=null,pending=null,active=false,ticks=0,lastKick=0,lastReport=0,role='waiting',roomId=null;
let mode='play',lastSample=0;
const DATA_KEY='erv_training_examples_v1';
const trainingQueue=[];
const browserSessionId=(window.crypto&&crypto.randomUUID)?crypto.randomUUID():(Date.now()+'-'+Math.random().toString(36).slice(2));
let uploadedCount=0;
async function flushTraining(){
  if(!trainingQueue.length)return;
  const batch=trainingQueue.splice(0,50);
  try{
    const response=await fetch('/api/training/batch',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sessionId:browserSessionId,events:batch})});
    if(!response.ok)throw new Error('HTTP '+response.status);
    const result=await response.json();uploadedCount+=result.saved||0;
    document.getElementById('analysis').textContent='Entrenamiento sincronizado en Neon: '+uploadedCount+' eventos guardados en la nube.';
  }catch(error){trainingQueue.unshift(...batch);if(trainingQueue.length>1000)trainingQueue.length=1000;console.warn('ERV cloud training:',error)}
}
setInterval(flushTraining,5000);
function loadExamples(){try{return JSON.parse(localStorage.getItem(DATA_KEY)||'[]')}catch(_){return []}}
let examples=loadExamples();
function saveExample(item){examples.push(item);trainingQueue.push(item);if(examples.length>12000)examples=examples.slice(-12000);if(trainingQueue.length>1000)trainingQueue.shift();try{localStorage.setItem(DATA_KEY,JSON.stringify(examples))}catch(_){say('Almacenamiento lleno; exportá los datos.')}document.getElementById('samples').textContent=examples.length+' situaciones guardadas · '+uploadedCount+' en la nube'}
function observe(r,ball,players){const now=Date.now();if(now-lastSample<200||!ball)return;lastSample=now;const ps=players.filter(p=>p&&p.disc).map(p=>({team:teamId(p),pos:point(p.disc)})).filter(p=>p.pos);if(!ps.length)return;saveExample({t:now,kind:'observation',ball,players:ps});if(ticks%90===0)document.getElementById('analysis').textContent='Observando '+ps.length+' jugadores. ERV registra posiciones y movimiento de la pelota sin intervenir.'}
document.getElementById('samples').textContent=examples.length+' situaciones guardadas';
document.getElementById('mode').addEventListener('change',e=>{mode=e.target.value;document.getElementById('analysis').textContent=mode==='observe'?'Observación activa: ERV no controla al jugador.':mode==='practice'?'Práctica activa: registra decisiones para revisarlas.':'Modo juego activo.';if(mode==='observe'&&joined)joined.setKeyState(0)});
document.getElementById('export').addEventListener('click',()=>{const blob=new Blob([JSON.stringify({version:1,examples},null,2)],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='erv-training-examples.json';a.click();URL.revokeObjectURL(a.href)});
document.getElementById('resetTraining').addEventListener('click',()=>{if(!confirm('¿Borrar todos los ejemplos y reiniciar el entrenamiento de ERV en este navegador? Esta acción no se puede deshacer.'))return;examples=[];try{localStorage.removeItem(DATA_KEY)}catch(_){}mode='play';document.getElementById('mode').value='play';document.getElementById('samples').textContent='0 situaciones guardadas';document.getElementById('analysis').textContent='Entrenamiento reiniciado. No hay ejemplos guardados.';if(joined)joined.setKeyState(0);say('Entrenamiento reiniciado. Se borraron los ejemplos locales.');});
function say(s){statusBox.textContent=s}
function report(patch){const now=Date.now();if(now-lastReport<1800&&patch.status==='connected')return;lastReport=now;fetch('/api/status',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(patch)}).catch(()=>{})}
function parseId(value){const u=new URL(value);const id=u.searchParams.get('c');if(!id)throw new Error('El enlace no contiene el código ?c=.');return id}
function teamId(p){return typeof p?.team==='number'?p.team:(p?.team?.id??0)}
function point(d){if(!d)return null;for(const q of [d.ext,d]){const p=q?.pos||q;if(!p)continue;const x=Array.isArray(p)?Number(p[0]):Number(p.x),y=Array.isArray(p)?Number(p[1]):Number(p.y);if(Number.isFinite(x)&&Number.isFinite(y))return{x,y}}return null}
function dist(a,b){return Math.hypot(a.x-b.x,a.y-b.y)}
function direction(dx,dy){const l=Math.hypot(dx,dy);if(l<8)return{x:0,y:0};dx/=l;dy/=l;return{x:dx>.25?1:dx<-.25?-1:0,y:dy>.25?1:dy<-.25?-1:0}}
function keys(x,y,k){return(x<0?4:0)|(x>0?8:0)|(y<0?1:0)|(y>0?2:0)|(k?16:0)}
function think(r){
ticks++;
const me=r.currentPlayer,team=teamId(me);
const ball=point(r.getBall?.(true)||r.getBall?.());
const players=Array.isArray(r.state?.players)?r.state.players:[];
if(mode==='observe'){role='observing';observe(r,ball,players);r.setKeyState(0);return}
if(!me||(team!==1&&team!==2)){role='spectator';r.setKeyState(0);return}
const mine=point(r.getPlayerDisc?.(r.currentPlayerId,true)||r.getPlayerDisc?.(r.currentPlayerId)||me.disc);
if(!ball||!mine){r.setKeyState(0);return}
const mates=[],opps=[];
for(const p of players){if(!p||p.id===r.currentPlayerId||!p.disc)continue;const pos=point(p.disc);if(!pos)continue;const t=teamId(p),item={pos,distBall:dist(pos,ball)};if(t===team)mates.push(item);else if(t===(team===1?2:1))opps.push(item)}
const mineDist=dist(mine,ball),nearest=mates.reduce((a,b)=>!a||b.distBall<a.distBall?b:a,null),first=!nearest||mineDist<=nearest.distBall+8;
const attack=team===1?1:-1,goal={x:attack*430,y:0},goalDist=dist(ball,goal);
let target;
if(first){target={x:ball.x-attack*10,y:ball.y};role=ball.x*attack< -90?'defender':'pressing'}
else{const side=mine.y<=ball.y?-1:1;target={x:Math.max(-360,Math.min(360,ball.x+attack*105)),y:Math.max(-170,Math.min(170,ball.y+side*95))};role=goalDist<260?'attacker-support':'midfielder-support'}
let pass=null;
if(mineDist<42&&mates.length){pass=mates.filter(m=>(m.pos.x-ball.x)*attack>35).map(m=>({...m,pressure:opps.reduce((v,o)=>Math.min(v,dist(o.pos,m.pos)),Infinity)})).sort((a,b)=>b.pressure-a.pressure)[0]||null}
let kick=false;
if(mineDist<39){kick=true;target=pass&&goalDist>250?pass.pos:goal;role=pass&&goalDist>250?'passing':'shooting'}
for(const mate of mates){if(dist(target,mate.pos)<34)target={x:target.x,y:Math.max(-185,Math.min(185,target.y+(target.y>=0?-55:55)))}}
const move=direction(target.x-mine.x,target.y-mine.y),now=Date.now(),doKick=kick&&now-lastKick>350;
if(doKick)lastKick=now;
if(mode==='practice'&&ticks%6===0){saveExample({t:now,kind:'decision',team,ball,mine,role,target,action:{x:move.x,y:move.y,kick:doKick}});document.getElementById('analysis').textContent='Práctica: última acción registrada ('+role+'). Los ejemplos se guardan para análisis; todavía no se ajustan automáticamente los parámetros del bot.'}
r.setKeyState(keys(move.x,move.y,doKick));
}
form.addEventListener('submit',async e=>{
e.preventDefault();if(active||pending)return;
try{
if(typeof abcHaxballAPI!=='function')throw new Error('No se cargó la biblioteca HaxBall. Recargá la página.');
roomId=parseId($('room').value.trim());
const name=$('name').value.trim()||'ERV',avatar=$('avatar').value.trim()||'17';
joinBtn.disabled=true;say('Generando identidad y conectando desde el navegador…');
report({status:'connecting',roomConfigured:true,roomId,botName:name,avatar,ticks:0,role:'connecting',error:null,roomConnected:false});
const API=abcHaxballAPI(window,{proxy:{WebSocketUrl:'wss://node-haxball.onrender.com/',HttpUrl:'https://node-haxball.onrender.com/rs/'}});
const generated=await API.Utils.generateAuth();
const authObj=generated[1];
pending=API.Room.join({id:roomId,password:$('password').value||undefined,authObj},{
storage:{player_name:name,avatar},
onConnInfo:info=>{report({connection:typeof info==='string'?info:JSON.stringify(info)})},
onOpen:r=>{
joined=r;pending=null;active=true;joinBtn.disabled=false;
say('Conectado. Elegí un modo en el Centro de entrenamiento.');
r.onGameTick=()=>{try{think(r);report({status:'connected',roomConnected:true,roomConfigured:true,roomId,botName:name,avatar,ticks,role,error:null})}catch(err){console.error('ERV tick:',err)}};
r.onGameStart=()=>{role='starting';r.setKeyState(0)};
r.onGameStop=()=>{role='paused';r.setKeyState(0)};
r.onPlayerTeamChange=pid=>{if(pid===r.currentPlayerId&&teamId(r.currentPlayer)===0){role='spectator';r.setKeyState(0)}};
report({status:'connected',roomConnected:true,roomConfigured:true,roomId,botName:name,avatar,ticks:0,role:'waiting',error:null});
try{r.sendChat(name+' conectado.')}catch(_){}
},
onClose:reason=>{
const code=reason?.code??reason?.a1??null;
const msg=code===8?'Código 8: falló la conexión WebRTC con el anfitrión (NAT/firewall o proxy).':code===5?'Contraseña incorrecta.':'Conexión cerrada'+(code!=null?' (código '+code+')':'')+'.';
joined=null;pending=null;active=false;joinBtn.disabled=false;say('Desconectado · '+msg);
report({status:'disconnected',roomConnected:false,roomConfigured:true,roomId,botName:name,avatar,ticks,role:'disconnected',error:msg});
}
});
}catch(err){pending=null;active=false;joinBtn.disabled=false;const msg=err?.message||String(err);say('Error: '+msg);report({status:'error',roomConnected:false,roomConfigured:Boolean(roomId),roomId,error:msg,role:'error'})}
});
$('stop').addEventListener('click',()=>{try{pending?.cancel?.();joined?.setKeyState?.(0);joined?.leave?.()}catch(_){}pending=null;joined=null;active=false;joinBtn.disabled=false;say('ERV desconectado.');report({status:'disconnected',roomConnected:false,roomConfigured:Boolean(roomId),roomId,error:null,role:'disconnected'})});
window.addEventListener('beforeunload',()=>{try{pending?.cancel?.();joined?.leave?.()}catch(_){}});
</script></body></html>`;

app.get("/",(_req,res)=>res.type("html").send(panel));
app.get("/health",(_req,res)=>res.json({ok:true,bot:"ERV Bot",database:dbReady?"connected":(pool?"starting":"not_configured"),...client}));
app.get("/api/training/stats",async(_req,res)=>{
  if(!dbReady)return res.status(503).json({ok:false,database:"unavailable"});
  try{const q=await pool.query("SELECT COUNT(*)::int AS total FROM public.erv_training_events");res.json({ok:true,total:q.rows[0].total})}
  catch(error){res.status(500).json({ok:false,error:"database_error"})}
});
app.post("/api/training/batch",async(req,res)=>{
  const now=Date.now(),ip=req.ip||"unknown",entry=rate.get(ip)||{start:now,count:0};
  if(now-entry.start>60000){entry.start=now;entry.count=0}
  entry.count++;rate.set(ip,entry);
  if(entry.count>30)return res.status(429).json({ok:false,error:"rate_limited"});
  if(!dbReady)return res.status(503).json({ok:false,error:"database_unavailable"});
  const sessionId=String(req.body?.sessionId||"").slice(0,100);
  const events=Array.isArray(req.body?.events)?req.body.events:[];
  if(!sessionId||!events.length||events.length>50)return res.status(400).json({ok:false,error:"invalid_batch"});
  try{
    const values=[],params=[];
    for(const event of events){
      const type=String(event?.kind||"observation").slice(0,40);
      const payload=JSON.stringify(event);
      params.push(sessionId,type,payload);
      const n=params.length;
      values.push(`(${n-2},${n-1},${n}::jsonb)`);
    }
    await pool.query("INSERT INTO public.erv_training_events (session_id,event_type,payload) VALUES "+values.join(","),params);
    res.json({ok:true,saved:events.length});
  }catch(error){console.error("Training batch error:",error.message);res.status(500).json({ok:false,error:"save_failed"})}
});
app.post("/api/status",(req,res)=>{
const allowed=["status","roomConnected","roomConfigured","roomId","botName","avatar","ticks","role","connection","error"];
for(const key of allowed){if(Object.prototype.hasOwnProperty.call(req.body||{},key))client[key]=req.body[key]}
res.json({ok:true});
});
app.post("/api/join",(_req,res)=>res.status(410).json({ok:false,error:"La conexión se inicia desde el navegador. Abrí el panel y tocá Entrar a la sala."}));
app.post("/api/stop",(_req,res)=>{client={...client,status:"disconnected",roomConnected:false,role:"disconnected",error:null};res.json({ok:true})});
app.listen(PORT,"0.0.0.0",()=>{
  console.log("ERV Bot browser client listening on "+PORT);
  initDatabase().catch(error=>{dbReady=false;console.error("ERV database init failed:",error.message)});
});
