const express = require("express");
const { Pool } = require("pg");
const path = require("path");
const app = express();
app.use(express.json({limit:"5mb"}));
app.use(express.static(path.join(__dirname, "public")));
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
  await pool.query(`
    CREATE TABLE IF NOT EXISTS public.erv_policy_artifacts (
      id BIGSERIAL PRIMARY KEY,
      policy JSONB NOT NULL,
      source TEXT NOT NULL DEFAULT 'self-play',
      created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
  `);
  await pool.query(`
    CREATE TABLE IF NOT EXISTS public.erv_training_checkpoints (
      id SMALLINT PRIMARY KEY CHECK (id = 1),
      checkpoint JSONB NOT NULL,
      updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
  `);
  await pool.query(`
    CREATE TABLE IF NOT EXISTS public.erv_brain_feedback (
      id BIGSERIAL PRIMARY KEY,
      session_id TEXT NOT NULL,
      event_type TEXT NOT NULL,
      payload JSONB NOT NULL,
      created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
  `);
  await pool.query("CREATE INDEX IF NOT EXISTS erv_brain_feedback_recent_idx ON public.erv_brain_feedback (created_at DESC)");
  dbReady = true;
  console.log("ERV training database ready");
}

const PORT = Number(process.env.PORT || 10000);

let client = { status:"idle", roomConnected:false, roomConfigured:false, roomId:null, botName:"ERV", avatar:"17", ticks:0, role:"disconnected", connection:null, error:null };

const panel = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ERV HAXBALL AI · Control Panel</title>
<style>
:root{color-scheme:light;--ink:#18221d;--muted:#68736c;--line:#d9dfd9;--paper:#f1f3ef;--surface:#fff;--green:#245c3b;--green-soft:#e9f0e9;--danger:#8d3b32}
*{box-sizing:border-box}
body{margin:0;min-height:100vh;background:var(--paper);color:var(--ink);font-family:Arial,Helvetica,sans-serif;display:flex;justify-content:center;align-items:flex-start;padding:48px 20px}
main{width:min(100%,760px);background:var(--surface);border:1px solid var(--line);border-top:4px solid var(--green);padding:30px 34px 28px}
.brand{display:flex;align-items:center;gap:14px;margin-bottom:28px;padding-bottom:22px;border-bottom:1px solid var(--line)}
.logo{width:46px;height:46px;border-radius:3px;background:var(--ink);color:#fff;display:grid;place-items:center;font-weight:800;font-size:22px;letter-spacing:-1px}
h1{font-size:24px;line-height:1.1;letter-spacing:-.6px;margin:0;font-weight:750}
.sub,.hint{color:var(--muted);font-size:13px;margin-top:6px;line-height:1.5}
form{display:grid;grid-template-columns:1fr 1fr;column-gap:16px;align-items:end}
form>label,form>#room,form>#password{grid-column:1/-1}
label{display:block;font-size:12px;font-weight:700;letter-spacing:.025em;color:#455148;margin:15px 0 7px}
input,select{width:100%;min-width:0;border:1px solid #cbd3cc;background:#fff;color:var(--ink);border-radius:3px;padding:12px 13px;font:inherit;font-size:14px;outline:none;transition:border-color .15s,box-shadow .15s}
input:focus,select:focus{border-color:var(--green);box-shadow:0 0 0 2px #245c3b18}
.row{display:grid;grid-template-columns:1fr 1fr;gap:12px}
button{margin-top:20px;width:100%;border:1px solid var(--green);border-radius:3px;padding:13px 15px;background:var(--green);color:#fff;font-weight:700;font-size:14px;letter-spacing:.01em;cursor:pointer;transition:background .15s,border-color .15s}
button:hover{background:#19472d;border-color:#19472d}
button:disabled{opacity:.55;cursor:wait}
#stop{background:#fff;color:var(--ink);border-color:#bfc9c1;margin-top:10px}
#stop:hover{background:#f4f6f3}
.status{margin-top:20px;padding:14px 15px;border:1px solid var(--line);border-left:3px solid #87958b;background:#f7f8f6;color:#455148;font-size:13px;line-height:1.6;overflow-wrap:anywhere}
.training{margin-top:18px;padding:18px 18px 16px;border:1px solid var(--line);background:#fff;border-radius:0}
.training h2{font-size:15px;letter-spacing:-.15px;margin:0 0 10px;font-weight:700}
.training select{background:#fff}
.training button{margin-top:10px;padding:11px;font-size:13px}
.metrics{font-size:12px;color:var(--muted);line-height:1.7;margin-top:10px;white-space:pre-line}
.country-note{font-size:12px;color:var(--muted);line-height:1.5;margin-top:9px}
.country-current{font-size:13px;color:var(--ink);margin-top:9px}
#trainingCenter{display:none!important}
main>.hint{margin-top:18px;padding-top:14px;border-top:1px solid var(--line)}
@media(max-width:600px){body{padding:16px 10px}main{padding:22px 18px 20px}.brand{margin-bottom:20px}form{grid-template-columns:1fr}.row{grid-template-columns:1fr 1fr}h1{font-size:22px}}
</style></head><body><main>
<div class="brand"><div class="logo">E</div><div><h1>ERV HAXBALL AI</h1><div class="sub">HaxBall connection from your browser</div></div></div>
<form id="form">
<label for="room">HaxBall room link</label><input id="room" type="url" placeholder="https://www.haxball.com/play?c=..." required>
<label for="password">Password (if required)</label><input id="password" type="password" autocomplete="off">
<div class="row"><div><label for="name">Bot name</label><input id="name" maxlength="24" value="ERV" required></div><div><label for="avatar">Avatar</label><input id="avatar" maxlength="4" value="17" required></div></div>
<button id="join" type="submit">Join room</button><button id="stop" type="button">Disconnect</button>
</form>
<div class="status" id="status">Ready. Use only your own rooms, private rooms, or rooms where you have the host’s permission.</div>
<section class="training" id="trainingCenter"><h2>Neural model and match data</h2><label for="mode">Playing mode</label><select id="mode" disabled><option value="play" selected>Play with saved tactics · recording off</option></select><div class="metrics" id="samples">Loading knowledge...</div><div class="metrics" id="analysis">ERV will use its saved knowledge to make decisions.</div><div class="hint">ERV uses its tactical planner for movement, defending, passing, and shooting. A 42-feature policy must pass the cross-format head-to-head gate before it can control ball carrying and rapid-fire actions. ERV Tactics remains the fallback for passing, shots and defensive coverage. Neon stores approved policies; live matches do not train weights.</div></section><section class="training" id="simulationCenter">
<h2>SELF-PLAY SIMULATOR</h2>
<div class="hint">Native HaxBall physics · adaptive 1v1–4v4 self-play · weak-skill training · rotating tactical drills.</div>
<div class="metrics" id="simStatus">Checking simulator connection…</div>
<div class="metrics" id="simMetrics">Training runs separately from live matches. Normal matches never learn automatically.</div>
<button id="simStart" type="button">Start self-play training</button>
<button id="simStop" type="button" disabled>STOP TRAINING</button>
<div class="hint">Keep this panel open during training. Use STOP to end the current rollout safely and publish the best evaluated policy.</div>
</section>
<section class="training" id="gameStylePanel"><h2>TACTICAL GAMESTYLE</h2><label for="gameStyle">Active play style</label><select id="gameStyle"><option value="adaptive">Adaptive — changes with the match</option><option value="balanced">Balanced</option><option value="aggressive">Aggressive — press and attack</option><option value="technical">Technical — dribble and feints</option><option value="playmaker">Playmaker — support and passing lanes</option><option value="defensive">Defensive — protect goal and contain</option></select><div class="hint" id="gameStyleStatus">The selected style changes tactical positioning. Shot and pass safety checks remain active.</div></section><section class="training"><h2>ERV country</h2><label for="countrySelect">Selected country</label><select id="countrySelect"></select><div class="country-current" id="countryCurrent">🇦🇷 Argentina</div><div class="country-note" id="countryNote">The flag is sent to HaxBall as a two-letter country code. If ERV is already connected, disconnect and rejoin to apply the change.</div></section><section class="training"><h2>HaxBall chat</h2><label for="chatMessage">Message to send in the room</label><input id="chatMessage" maxlength="200" placeholder="Enter the message you want ERV to send..." autocomplete="off"><button id="sendChat" type="button">Send to chat</button><div class="hint" id="chatStatus">Connect ERV to a room before sending messages.</div></section><div class="hint">ERV connects from this browser. Keep this tab open while it is playing. Closing the tab disconnects the bot.</div>
</main>
<script src="https://cdn.jsdelivr.net/gh/wxyz-abcd/node-haxball@latest/examples_web/src/vendor/json5.min.js"></script>
<script src="https://cdn.jsdelivr.net/gh/wxyz-abcd/node-haxball@latest/examples_web/src/vendor/pako-jszip.min.js"></script>
<script src="https://cdn.jsdelivr.net/gh/wxyz-abcd/node-haxball@latest/src/api.js"></script>
<script src="/erv-tactics.js"></script>
<script src="/erv-pattern-memory.js"></script>
<script src="/erv-vitor-planner.js"></script>
<script src="/erv-gamestyle.js"></script>
<script>
const $=id=>document.getElementById(id);
let ervGameStyleSelection="adaptive";
try{ervGameStyleSelection=localStorage.getItem("erv_game_style_v1")||"adaptive"}catch(_){}
if(!["adaptive","balanced","aggressive","technical","playmaker","defensive"].includes(ervGameStyleSelection))ervGameStyleSelection="adaptive";
if($("gameStyle")){
 $("gameStyle").value=ervGameStyleSelection;
 $("gameStyle").addEventListener("change",()=>{
  ervGameStyleSelection=$("gameStyle").value;
  try{localStorage.setItem("erv_game_style_v1",ervGameStyleSelection)}catch(_){}
  if($("gameStyleStatus"))$("gameStyleStatus").textContent="Active style: "+$("gameStyle").selectedOptions[0].textContent;
 });
}
const botSlot=new URLSearchParams(location.search).get("slot");if(botSlot&&$("name"))$("name").value="ERV "+botSlot;
const COUNTRIES=[["AD","Andorra"],["AE","Emiratos Árabes Unidos"],["AF","Afganistán"],["AG","Antigua y Barbuda"],["AI","Anguila"],["AL","Albania"],["AM","Armenia"],["AO","Angola"],["AQ","Antártida"],["AR","Argentina"],["AS","Samoa Americana"],["AT","Austria"],["AU","Australia"],["AW","Aruba"],["AX","Islas Aland"],["AZ","Azerbaiyán"],["BA","Bosnia y Herzegovina"],["BB","Barbados"],["BD","Bangladés"],["BE","Bélgica"],["BF","Burkina Faso"],["BI","Burundi"],["BJ","Benín"],["BL","San Bartolomé"],["BM","Bermudas"],["BN","Brunéi"],["BO","Bolivia"],["BQ","Caribe neerlandés"],["BR","Brasil"],["BS","Bahamas"],["BT","Bután"],["BV","Isla Bouvet"],["BW","Botsuana"],["BY","Bielorrusia"],["BZ","Belice"],["CA","Canadá"],["CC","Islas Cocos"],["CD","República Democrática del Congo"],["CF","República Centroafricana"],["CG","Congo"],["CH","Suiza"],["CI","Côte d’Ivoire"],["CK","Islas Cook"],["CL","Chile"],["CM","Camerún"],["CN","China"],["CO","Colombia"],["CR","Costa Rica"],["CU","Cuba"],["CV","Cabo Verde"],["CW","Curazao"],["CX","Isla de Navidad"],["CY","Chipre"],["CZ","Chequia"],["DE","Alemania"],["DJ","Yibuti"],["DK","Dinamarca"],["DM","Dominica"],["DO","República Dominicana"],["DZ","Argelia"],["EC","Ecuador"],["EE","Estonia"],["EG","Egipto"],["EH","Sáhara Occidental"],["ER","Eritrea"],["ES","España"],["ET","Etiopía"],["FI","Finlandia"],["FJ","Fiyi"],["FK","Islas Malvinas (Islas Falkland)"],["FO","Islas Feroe"],["FR","Francia"],["GA","Gabón"],["GB","Reino Unido"],["GD","Granada"],["GE","Georgia"],["GF","Guayana Francesa"],["GG","Guernesey"],["GH","Ghana"],["GI","Gibraltar"],["GL","Groenlandia"],["GM","Gambia"],["GN","Guinea"],["GP","Guadalupe"],["GQ","Guinea Ecuatorial"],["GR","Grecia"],["GS","Islas Georgia del Sur y Sandwich del Sur"],["GT","Guatemala"],["GU","Guam"],["GW","Guinea-Bisáu"],["GY","Guyana"],["HK","Hong Kong"],["HM","Islas Heard y McDonald"],["HN","Honduras"],["HR","Croacia"],["HT","Haití"],["HU","Hungría"],["ID","Indonesia"],["IE","Irlanda"],["IL","Israel"],["IM","Isla de Man"],["IN","India"],["IO","Territorio Británico del Océano Índico"],["IQ","Irak"],["IR","Irán"],["IS","Islandia"],["IT","Italia"],["JE","Jersey"],["JM","Jamaica"],["JO","Jordania"],["JP","Japón"],["KE","Kenia"],["KG","Kirguistán"],["KH","Camboya"],["KI","Kiribati"],["KM","Comoras"],["KN","San Cristóbal y Nieves"],["KP","Corea del Norte"],["KR","Corea del Sur"],["KW","Kuwait"],["KY","Islas Caimán"],["KZ","Kazajistán"],["LA","Laos"],["LB","Líbano"],["LC","Santa Lucía"],["LI","Liechtenstein"],["LK","Sri Lanka"],["LR","Liberia"],["LS","Lesoto"],["LT","Lituania"],["LU","Luxemburgo"],["LV","Letonia"],["LY","Libia"],["MA","Marruecos"],["MC","Mónaco"],["MD","Moldavia"],["ME","Montenegro"],["MF","San Martín"],["MG","Madagascar"],["MH","Islas Marshall"],["MK","Macedonia del Norte"],["ML","Mali"],["MM","Myanmar (Birmania)"],["MN","Mongolia"],["MO","Macao"],["MP","Islas Marianas del Norte"],["MQ","Martinica"],["MR","Mauritania"],["MS","Montserrat"],["MT","Malta"],["MU","Mauricio"],["MV","Maldivas"],["MW","Malaui"],["MX","México"],["MY","Malasia"],["MZ","Mozambique"],["NA","Namibia"],["NC","Nueva Caledonia"],["NE","Níger"],["NF","Isla Norfolk"],["NG","Nigeria"],["NI","Nicaragua"],["NL","Países Bajos"],["NO","Noruega"],["NP","Nepal"],["NR","Nauru"],["NU","Niue"],["NZ","Nueva Zelanda"],["OM","Omán"],["PA","Panamá"],["PE","Perú"],["PF","Polinesia Francesa"],["PG","Papúa Nueva Guinea"],["PH","Filipinas"],["PK","Pakistán"],["PL","Polonia"],["PM","San Pedro y Miquelón"],["PN","Islas Pitcairn"],["PR","Puerto Rico"],["PS","Palestina"],["PT","Portugal"],["PW","Palaos"],["PY","Paraguay"],["QA","Catar"],["RE","Reunión"],["RO","Rumanía"],["RS","Serbia"],["RU","Rusia"],["RW","Ruanda"],["SA","Arabia Saudí"],["SB","Islas Salomón"],["SC","Seychelles"],["SD","Sudán"],["SE","Suecia"],["SG","Singapur"],["SH","Santa Elena"],["SI","Eslovenia"],["SJ","Svalbard y Jan Mayen"],["SK","Eslovaquia"],["SL","Sierra Leona"],["SM","San Marino"],["SN","Senegal"],["SO","Somalia"],["SR","Surinam"],["SS","Sudán del Sur"],["ST","Santo Tomé y Príncipe"],["SV","El Salvador"],["SX","Sint Maarten"],["SY","Siria"],["SZ","Esuatini"],["TC","Islas Turcas y Caicos"],["TD","Chad"],["TF","Territorios Australes Franceses"],["TG","Togo"],["TH","Tailandia"],["TJ","Tayikistán"],["TK","Tokelau"],["TL","Timor-Leste"],["TM","Turkmenistán"],["TN","Túnez"],["TO","Tonga"],["TR","Turquía"],["TT","Trinidad y Tobago"],["TV","Tuvalu"],["TW","Taiwán"],["TZ","Tanzania"],["UA","Ucrania"],["UG","Uganda"],["UM","Islas menores alejadas de EE. UU."],["US","Estados Unidos"],["UY","Uruguay"],["UZ","Uzbekistán"],["VA","Ciudad del Vaticano"],["VC","San Vicente y las Granadinas"],["VE","Venezuela"],["VG","Islas Vírgenes Británicas"],["VI","Islas Vírgenes de EE. UU."],["VN","Vietnam"],["VU","Vanuatu"],["WF","Wallis y Futuna"],["WS","Samoa"],["YE","Yemen"],["YT","Mayotte"],["ZA","Sudáfrica"],["ZM","Zambia"],["ZW","Zimbabue"]];
const countrySelect=$("countrySelect"),countryCurrent=$("countryCurrent");
function flagFor(code){return [...code.toUpperCase()].map(c=>String.fromCodePoint(127397+c.charCodeAt(0))).join("")}
function initCountrySelector(){
 if(!countrySelect||!countryCurrent){console.error("ERV: no se encontró el selector de países en el HTML.");return}
 countrySelect.replaceChildren();
 const fragment=document.createDocumentFragment();
 for(const [code,name] of COUNTRIES){
  const option=document.createElement("option");
  option.value=code;
  option.textContent=flagFor(code)+" "+(new Intl.DisplayNames(["en"],{type:"region"}).of(code)||name);
  fragment.appendChild(option);
 }
 countrySelect.appendChild(fragment);
 const savedCountry=localStorage.getItem("erv_country_v1")||"AR";
 countrySelect.value=COUNTRIES.some(([code])=>code===savedCountry)?savedCountry:"AR";
 function renderCountry(){
  const code=countrySelect.value;
  const name=new Intl.DisplayNames(["en"],{type:"region"}).of(code)||"Argentina";
  countryCurrent.textContent=flagFor(code)+" "+name;
  localStorage.setItem("erv_country_v1",code);
 }
 countrySelect.addEventListener("change",renderCountry);
 renderCountry();
}
initCountrySelector();
const form=$('form'),statusBox=$('status'),joinBtn=$('join');
let joined=null,pending=null,active=false,ticks=0,lastKick=0,lastReport=0,role='waiting',roomId=null,joinWatchdog=null;
let mode='play',lastSample=0;
let lastScoringTouch=null,goalCelebration=null;
const passRequests=new Map(), requestSignals=new Map(), kickInputStates=new Map(), kickRequestSignals=new Map();
function registerPassRequest(id,message){
 const raw=String(message||'').trim().toLowerCase();
 const text=raw.normalize('NFD').replace(/[\u0300-\u036f]/g,'');
 const compact=text.replace(/[^a-z]/g,'');
 const now=Date.now();
 const explicit=/(pasame|pasala|pasa|dame|patea|shoot|imopen|solo|aca)/.test(compact);
 const xCount=(compact.match(/x/g)||[]).length;
 const xOnly=/^x{1,12}$/.test(compact);
 if(explicit){
  passRequests.set(id,{id,until:now+6500,reason:'explicit'});
 }else if(xOnly){
  const prev=requestSignals.get(id)||{count:0,at:0};
  const count=now-prev.at<4200?prev.count+1:1;
  requestSignals.set(id,{count,at:now});
  if(xCount>=2||count>=2)passRequests.set(id,{id,until:now+6500,reason:'x-spam'});
 }
 for(const [pid,req] of passRequests)if(req.until<now)passRequests.delete(pid);
 for(const [pid,signal] of requestSignals)if(now-signal.at>12000)requestSignals.delete(pid);
}
function registerKickPassRequest(r,id,inputValue){
 const meTeam=teamId(r.currentPlayer);
 const player=(r.state?.players||[]).find(p=>String(p?.id)===String(id));
 const current=Number(inputValue)||0;
 const key=String(id);
 const previous=kickInputStates.get(key)||0;
 kickInputStates.set(key,current);
 if(!player||!meTeam||teamId(player)!==meTeam||key===String(r.currentPlayerId)){
  kickRequestSignals.delete(key);
  return;
 }
 const pressed=(current&16)!==0&&(previous&16)===0;
 if(!pressed)return;
 const now=Date.now(),prior=kickRequestSignals.get(key)||{count:0,at:0};
 const count=now-prior.at<2400?prior.count+1:1;
 kickRequestSignals.set(key,{count,at:now});
 if(count>=3)passRequests.set(id,{id,until:now+6500,reason:'kick-button-spam'});
}
let neuralPolicy=null,neuralPolicyStatus='loading';
let neuralLastAction={dx:0,dy:0,kick:false,valid:false};
fetch('/api/training/policy',{cache:'no-store'}).then(response=>{
 if(!response.ok)throw new Error('HTTP '+response.status);
 return response.json();
}).then(policy=>{
 if(policy.obs_dim!==42||policy.obs_type!=='shared-nearest'||(policy.deployment_gate_passed!==true&&policy.forced_publish!==true)
   ||!policy.trunk0||!policy.trunk2||!policy.head_x||!policy.head_y||!policy.head_k)
  throw new Error('HaxBallGym policy has not passed the 1v1–4v4 head-to-head evaluation gate.');
 neuralPolicy=policy;neuralPolicyStatus='ready';
 document.getElementById('analysis').textContent=(policy.forced_publish?'EXPERIMENTAL POLICY LOADED: ':'HaxBallGym 42-feature policy loaded: ')+(policy.name||'ERV')+(policy.forced_publish?' (20,500 iterations; cross-format gate NOT passed). Use cautiously; ERV tactics remains the safety fallback for passing, shots and defensive coverage.':'. It can control validated movement and ball-carrying decisions; ERV tactics remains the safety fallback for passing, shots and defensive coverage.');
 updateLearningStats();
}).catch(error=>{
 neuralPolicyStatus='unavailable';
 document.getElementById('analysis').textContent='Neural model unavailable: '+error.message+'. ERV will continue using its fallback tactics.';
 console.warn('ERV policy load:',error);
});
const learned={passes:0,completedPasses:0,dribbles:0,turnovers:0,observations:0};let remotePatternCount=0;
const previousPlayers=new Map();let previousBall=null,lastPossessor=null,lastDribbleAt=0,lastRemoteLoad=0;
function updateLearningStats(){const rate=learned.passes?Math.round(learned.completedPasses/learned.passes*100):0;document.getElementById('samples').textContent=learned.observations+' observations · '+learned.passes+' passes ('+rate+'% completed) · '+learned.dribbles+' dribbles · '+learned.turnovers+' turnovers · '+uploadedCount+' events in Neon · '+(patternMemory?patternMemory.count():0)+' live patterns · '+remotePatternCount+' pattern types in Neon'}
async function loadRemoteKnowledge(){try{const r=await fetch('/api/training/knowledge');if(!r.ok)return;const d=await r.json(),v=d.stats||{};learned.observations=Number(v.observations)||0;learned.passes=Number(v.passes)||0;learned.completedPasses=Number(v.completedPasses)||0;learned.dribbles=Number(v.dribbles)||0;learned.turnovers=Number(v.turnovers)||0;uploadedCount=Number(d.total)||0;const pr=await fetch('/api/training/patterns');if(pr.ok){const pd=await pr.json();remotePatternCount=Number(pd.totalSamples)||0;}lastRemoteLoad=Date.now();updateLearningStats();document.getElementById('analysis').textContent='Existing match history loaded read-only. New match recording and learning are disabled.'}catch(e){console.warn('Could not load remote match history',e)}}
loadRemoteKnowledge();
async function refreshSimulator(){
 try{
  const response=await fetch('/api/simulator/status',{cache:'no-store'});
  const data=await response.json();
  const running=['starting','running','stopping'].includes(data.state);
  $('simStatus').textContent='Simulator: '+(data.state||'unavailable')+' · '+(data.message||'');
  const skillScores=Object.entries(data.skill_scores||{}).map(([skill,score])=>skill+': '+Math.round(Number(score||0)*100)+'%').join(' · ');
  const h2h=Object.entries(data.evaluation_by_format||{}).map(([mode,result])=>mode+' '+(Number(result.net)>=0?'+':'')+result.net).join(' · ');
  $('simMetrics').textContent='Iteration: '+(data.iteration||0)+' · format: '+(data.format||'—')+' · focus: '+(data.focus||'—')+' · weakest: '+(data.weakest_skill||'—')+' · best H2H: '+(data.best_score??'—')+' · last H2H goals: '+(data.red_goals??0)+':'+(data.blue_goals??0)+' · gate: '+(data.deployment_gate_passed?'PASS':'not passed')+' · '+(data.team_size||'1v1–4v4')+(h2h?' · modes: '+h2h:'')+(skillScores?' · skills: '+skillScores:'');
  $('simStart').disabled=running;
  $('simStop').disabled=!running;
 }catch(error){
  $('simStatus').textContent='Simulator unavailable: '+(error?.message||String(error));
  $('simStart').disabled=false;$('simStop').disabled=true;
 }
}
$('simStart').addEventListener('click',async()=>{
 $('simStart').disabled=true;$('simStatus').textContent='Requesting self-play session…';
 try{const response=await fetch('/api/simulator/start',{method:'POST'});const data=await response.json();if(!response.ok)throw new Error(data.error||data.detail||('HTTP '+response.status));}
 catch(error){$('simStatus').textContent='Could not start: '+(error?.message||String(error))}
 await refreshSimulator();
});
$('simStop').addEventListener('click',async()=>{
 $('simStop').disabled=true;$('simStatus').textContent='Stopping safely…';
 try{const response=await fetch('/api/simulator/stop',{method:'POST'});const data=await response.json();if(!response.ok)throw new Error(data.error||data.detail||('HTTP '+response.status));}
 catch(error){$('simStatus').textContent='Could not stop: '+(error?.message||String(error))}
 await refreshSimulator();
});
refreshSimulator();setInterval(refreshSimulator,5000);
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
    document.getElementById('analysis').textContent='Match history synced to Neon: '+uploadedCount+' events saved to the cloud.';
  }catch(error){trainingQueue.unshift(...batch);if(trainingQueue.length>1000)trainingQueue.length=1000;console.warn('ERV cloud training:',error)}
}
// No training uploads during play. Existing Neon history is retained read-only.
function loadExamples(){try{return JSON.parse(localStorage.getItem(DATA_KEY)||'[]')}catch(_){return []}}
let examples=loadExamples();
function saveExample(item){examples.push(item);trainingQueue.push(item);if(examples.length>12000)examples=examples.slice(-12000);if(trainingQueue.length>1000)trainingQueue.shift();try{localStorage.setItem(DATA_KEY,JSON.stringify(examples))}catch(_){say('Storage is full; export your data.')}document.getElementById('samples').textContent=examples.length+' situaciones guardadas · '+uploadedCount+' en la nube'}
function observe(r,ball,players,velocities){const now=Date.now();if(now-lastSample<900||!ball)return;lastSample=now;const ps=players.filter(p=>p&&p.disc).map(p=>({id:p.id,team:teamId(p),pos:point(p.disc,false),velocity:velocities.get(p.id)||{x:0,y:0}})).filter(p=>p.pos);if(!ps.length)return;saveExample({t:now,kind:'observation',ball,ballVelocity:velocities.get('ball')||{x:0,y:0},players:ps});learned.observations++;if(ticks%90===0){updateLearningStats();document.getElementById('analysis').textContent='Registrando '+ps.length+' jugadores: posiciones, desplazamientos y trayectorias.'}}
document.getElementById('samples').textContent=examples.length+' situaciones guardadas';
document.getElementById('analysis').textContent='Saved tactical engine ready. Match recording is disabled; existing history is read-only.';document.getElementById('mode').value='play';document.getElementById('analysis').textContent='Recording is disabled. ERV plays using its existing tactical code and saved policy.';
// El aprendizaje se conserva en Neon; no se requiere exportación manual.
// El historial persistente no se borra desde el panel público.
function say(s){statusBox.textContent=s}
function report(patch){const now=Date.now();if(now-lastReport<1800&&patch.status==='connected')return;lastReport=now;fetch('/api/status',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(patch)}).catch(()=>{})}
function parseId(value){const u=new URL(value);const id=u.searchParams.get('c');if(!id)throw new Error('El enlace no contiene el código ?c=.');return id}
function teamId(p){return typeof p?.team==='number'?p.team:(p?.team?.id??0)}
function point(d,includeExtrapolated=true){if(!d)return null;const sources=includeExtrapolated?[d.ext,d]:[d];for(const q of sources){const p=q?.pos||q;if(!p)continue;const x=Array.isArray(p)?Number(p[0]):Number(p.x),y=Array.isArray(p)?Number(p[1]):Number(p.y);if(Number.isFinite(x)&&Number.isFinite(y))return{x,y}}return null}
function dist(a,b){return Math.hypot(a.x-b.x,a.y-b.y)}
function direction(dx,dy){const l=Math.hypot(dx,dy);if(l<8)return{x:0,y:0};dx/=l;dy/=l;return{x:dx>.25?1:dx<-.25?-1:0,y:dy>.25?1:dy<-.25?-1:0}}
function steerDirection(target,mine,velocity){
 return window.ERVTactics?.steer
  ? window.ERVTactics.steer(target,mine,velocity)
  : {x:Math.abs(target.x-mine.x)<3?0:Math.sign(target.x-mine.x),
     y:Math.abs(target.y-mine.y)<3?0:Math.sign(target.y-mine.y)};
}
function keys(x,y,k){return(x<0?4:0)|(x>0?8:0)|(y<0?1:0)|(y>0?2:0)|(k?16:0)}

// Use node-haxball's official extrapolator when available. It writes predicted
// disc positions to .ext without advancing the live match.
function sampleExactBallPath(r){
 if(typeof r?.extrapolate!=='function')return [];
 try{
  // node-haxball allows one extrapolation call per game tick and caps it at 200 ms.
  const projected=r.extrapolate(180);
  const projectedDisc=projected?.gameState?.physicsState?.discs?.[0]
    ||projected?.gameState?.discs?.[0]
    ||projected?.physicsState?.discs?.[0];
  const pos=point(r.getBall?.(true),true)||point(projectedDisc,true);
  return pos?[{t:0.18,pos}]:[];
 }catch(error){
  console.debug('ERV exact ball forecast:',error?.message||error);
  return [];
 }
}

function vectorOf(value){
 if(!value)return null;
 const x=Array.isArray(value)?Number(value[0]):Number(value.x),y=Array.isArray(value)?Number(value[1]):Number(value.y);
 return Number.isFinite(x)&&Number.isFinite(y)?{x,y}:null;
}
function speedOf(d,fallback){
 for(const q of [d?.ext,d]){
  const v=vectorOf(q?.speed||q?.vel);
  if(v)return v;
 }
 return fallback?{x:fallback.x*0.18,y:fallback.y*0.18}:{x:0,y:0};
}
function linearLayer(input,layer){
 const out=new Array(layer.b.length);
 for(let i=0;i<out.length;i++){
  let sum=layer.b[i],row=layer.w[i];
  for(let j=0;j<input.length;j++)sum+=row[j]*input[j];
  out[i]=sum;
 }
 return out;
}
function argmax(values){let best=0;for(let i=1;i<values.length;i++)if(values[i]>values[best])best=i;return best}
function neuralAction(obs){
 if(!neuralPolicy||obs.length!==neuralPolicy.obs_dim)throw new Error('Observación neuronal inválida.');
 let h=linearLayer(obs,neuralPolicy.trunk0).map(Math.tanh);
 h=linearLayer(h,neuralPolicy.trunk2).map(Math.tanh);
 const kick=argmax(linearLayer(h,neuralPolicy.head_k));
 return {dx:argmax(linearLayer(h,neuralPolicy.head_x))-1,dy:argmax(linearLayer(h,neuralPolicy.head_y))-1,kickMode:kick,kick:kick>=1};
}
function readNeuralGeometry(r){
 const bounds=readFieldBounds(r),candidates=[];
 for(const get of [()=>r?.getStadium?.(),()=>r?.getCurrentStadium?.(),()=>r?.stadium,()=>r?.state?.stadium,()=>r?.state?.gameState?.stadium]){
  try{const stadium=get();if(stadium&&typeof stadium==='object')candidates.push(stadium)}catch(_){}
 }
 for(const stadium of candidates){
  const halfX=Number(stadium.width),halfY=Number(stadium.height);
  if(Number.isFinite(halfX)&&halfX>=150&&Number.isFinite(halfY)&&halfY>=75){
   return{px:1/(halfX*1.1),py:1/(halfY*1.1),goalX:bounds.halfX};
  }
 }
 return{
  px:Number(neuralPolicy.pos_coef?.[0])||1/440,
  py:Number(neuralPolicy.pos_coef?.[1])||1/187,
  goalX:Number(neuralPolicy.goal_x)||370
 };
}
function buildNeuralObservation(team,selfId,mine,mineVelocity,ball,ballVelocity,players,geometry){
 const sx=team===1?1:-1;
 // Keep the saved normalization when stadium geometry is unavailable; otherwise
 // use the active map's HaxBallGym auto scale.
 const px=Number(geometry?.px)||Number(neuralPolicy.pos_coef?.[0])||1/440;
 const py=Number(geometry?.py)||Number(neuralPolicy.pos_coef?.[1])||1/187;
 const goalX=Number(geometry?.goalX)||Number(neuralPolicy.goal_x)||370,targetX=sx*goalX;
 // HaxBall live coordinates are screen-down; HaxBallGym uses world-up.
 const velocity=v=>({x:(Number(v?.x)||0)/60*0.1,y:-(Number(v?.y)||0)/60*0.1});
 const selfV=velocity(mineVelocity),ballV=velocity(ballVelocity);
 const others=Array.isArray(players)?players:[];
 if(neuralPolicy.obs_dim===16){
  const opp=others.filter(p=>p.team!==team&&p.pos).sort((a,b)=>dist(mine,a.pos)-dist(mine,b.pos))[0];
  const pos=opp?.pos||{x:0,y:0},v=velocity(opp?.velocity);
  return [
   sx*mine.x*px,-mine.y*py,sx*selfV.x,selfV.y,
   sx*(ball.x-mine.x)*px,-(ball.y-mine.y)*py,sx*ballV.x,ballV.y,
   sx*(targetX-mine.x)*px,mine.y*py,sx*(-targetX-mine.x)*px,mine.y*py,
   sx*(pos.x-mine.x)*px,-(pos.y-mine.y)*py,sx*v.x,v.y
  ];
 }
 const obs=[
  sx*mine.x*px,-mine.y*py,sx*selfV.x,selfV.y,
  sx*(ball.x-mine.x)*px,-(ball.y-mine.y)*py,sx*ballV.x,ballV.y,
  sx*(targetX-mine.x)*px,mine.y*py,sx*(-targetX-mine.x)*px,mine.y*py
 ];
 const mates=others.filter(p=>String(p.id)!==String(selfId)&&p.team===team&&p.pos)
  .sort((a,b)=>dist(mine,a.pos)-dist(mine,b.pos)).slice(0,3);
 const opponentTeam=team===1?2:1;
 const opponents=others.filter(p=>p.team===opponentTeam&&p.pos)
  .sort((a,b)=>dist(mine,a.pos)-dist(b.pos,mine)).slice(0,3);
 for(const group of [mates,opponents]){
  for(let i=0;i<3;i++){
   const p=group[i];
   if(!p){obs.push(0,0,0,0,0);continue}
   const v=velocity(p.velocity);
   obs.push(sx*(p.pos.x-mine.x)*px,-(p.pos.y-mine.y)*py,sx*v.x,v.y,1);
  }
 }
 return obs;
}
function readFieldBounds(r){
 const candidates=[];
 for(const get of [()=>r?.getStadium?.(),()=>r?.getCurrentStadium?.(),()=>r?.stadium,()=>r?.state?.stadium,()=>r?.state?.gameState?.stadium]){
  try{const value=get();if(value&&typeof value==='object')candidates.push(value)}catch(_){}
 }
 const asPoint=(value)=>{
  if(!value)return null;
  const x=Array.isArray(value)?Number(value[0]):Number(value.x);
  const y=Array.isArray(value)?Number(value[1]):Number(value.y);
  return Number.isFinite(x)&&Number.isFinite(y)?{x,y}:null;
 };
 for(const stadium of candidates){
  const vertices=Array.isArray(stadium.vertexes)?stadium.vertexes:
    (Array.isArray(stadium.vertices)?stadium.vertices:[]);
  const pts=[];
  const add=value=>{const p=asPoint(value);if(p)pts.push(p)};
  const resolve=value=>{
   if(Number.isInteger(value)&&value>=0&&value<vertices.length)return asPoint(vertices[value]);
   return asPoint(value);
  };
  for(const vertex of vertices)add(vertex);
  // HaxBall stadium segments/goals often store vertex indices, not coordinates.
  for(const segment of Array.isArray(stadium.segments)?stadium.segments:[]){
   add(resolve(segment?.v0));add(resolve(segment?.v1));
   add(resolve(segment?.p0));add(resolve(segment?.p1));
  }
  let goalHalf=0,goalLineX=0;
  for(const goal of Array.isArray(stadium.goals)?stadium.goals:[]){
   const a=resolve(goal?.p0??goal?.v0??goal?.[0]);
   const b=resolve(goal?.p1??goal?.v1??goal?.[1]);
   if(a&&b){
    goalHalf=Math.max(goalHalf,Math.abs(a.y),Math.abs(b.y));
    // A HaxBall goal is the vertical goal-mouth segment. Its x coordinate
    // marks the playable end line; net vertices behind it are NOT field.
    goalLineX=Math.max(goalLineX,Math.abs((a.x+b.x)/2));
   }
   add(a);add(b);
  }
  // Include geometry discs only as a fallback; goal/net discs can extend
  // beyond the playable field and must not define its touchline.
  if(!pts.length)for(const disc of Array.isArray(stadium.discs)?stadium.discs:[])add(disc?.pos||disc);
  let halfX=goalLineX>=150?goalLineX:(pts.length?Math.max(...pts.map(p=>Math.abs(p.x))):0);
  let halfY=pts.length?Math.max(...pts.map(p=>Math.abs(p.y))):0;
  if(goalLineX<150)halfX=Math.max(halfX,Number(stadium.width)||0);
  halfY=Math.max(halfY,Number(stadium.height)||0);
  if(halfX>=150&&halfY>=75){
   return{halfX:Math.min(halfX,1400),halfY:Math.min(halfY,700),
    goalHalf:goalHalf>=18?Math.min(goalHalf,120):43};
  }
 }
 return{halfX:420,halfY:187,goalHalf:43};
}
function readBallPhysics(r){
 const getters=[()=>r?.getStadium?.(),()=>r?.getCurrentStadium?.(),()=>r?.stadium,()=>r?.state?.stadium,()=>r?.state?.gameState?.stadium];
 for(const get of getters){
  try{
   const stadium=get();
   if(!stadium||typeof stadium!=='object')continue;
   const playerPhysics=stadium.playerPhysics||{};
   const ballPhysics=stadium.ballPhysics||stadium.discs?.[0]||{};
   const kickStrength=Number(playerPhysics.kickStrength);
   const damping=Number(ballPhysics.damping);
   return{
    kickStrength:Number.isFinite(kickStrength)&&kickStrength>0?Math.max(0.5,Math.min(12,kickStrength)):5,
    damping:Number.isFinite(damping)&&damping>0.9&&damping<1?damping:0.99
   };
  }catch(_){}
 }
 return{kickStrength:5,damping:0.99};
}
function runGoalCelebration(r,team,mine,players,now){
 if(!goalCelebration)return false;
 if(now>=goalCelebration.until||team!==goalCelebration.team){
  goalCelebration=null;
  return false;
 }
 const scorer=(players||[]).find(p=>String(p?.id)===String(goalCelebration.scorerId));
 const scorerPos=point(scorer?.disc,false);
 if(!scorerPos){
  if(now-goalCelebration.startedAt>700)goalCelebration=null;
  return true;
 }
 const gap=dist(mine,scorerPos);
 const move=gap>42?direction(scorerPos.x-mine.x,scorerPos.y-mine.y):{x:0,y:0};
 const elapsed=now-goalCelebration.startedAt;
 const kickPulse=(elapsed%180)<90;
 role='celebrating';
 r.setKeyState(keys(move.x,move.y,kickPulse));
 return true;
}
const patternMemory=window.ERVPatternMemory?window.ERVPatternMemory.create(item=>saveExample(item)):null;

// Qwen/Groq strategic review: asynchronous and never blocks the physics loop.
let ervBrainLastRequest=0,ervBrainAdvice=null,ervBrainBusy=false,ervBrainStatus='waiting',ervBrainRetryAt=0;
let lastBrainOwner=null,lastBrainFeedbackAt=0;
async function requestErvBrain(decision,context){
 const now=Date.now();
 if(ervBrainBusy||now<ervBrainRetryAt||now-ervBrainLastRequest<12000)return;
 ervBrainBusy=true;ervBrainLastRequest=now;ervBrainStatus='requesting';window.__ervBrainStatus=ervBrainStatus;
 try{
  const response=await fetch("/api/brain/advice",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({
   role:String(decision.role||"unknown"),reason:decision.reason,gameStyle:decision.gameStyle||ervGameStyleSelection,teamSize:decision.teamSize,opponentCount:decision.opponentCount,
   team:context.team,selfId:context.selfId,owner:decision.owner?{id:decision.owner.id,team:decision.owner.team}:null,
   mine:context.mine,mineVelocity:context.mineVelocity,ball:context.ball,ballVelocity:context.ballVelocity,
   players:context.players.map(p=>({id:p.id,team:p.team,x:p.pos.x,y:p.pos.y,vx:p.velocity?.x||0,vy:p.velocity?.y||0})),
   owner:decision.owner?{id:decision.owner.id,team:decision.owner.team}:null,
   prediction:decision.prediction
  })});
  const result=await response.json().catch(()=>({}));
  if(response.ok&&result.ok&&result.advice){
   ervBrainAdvice={...result.advice,receivedAt:Date.now()};ervBrainStatus='connected';window.__ervBrainAdvice=ervBrainAdvice;
   try{localStorage.setItem("erv_brain_last_success_v3",String(Date.now()))}catch(_){}
   ervBrainRetryAt=0;
  }else{
   ervBrainStatus=result.error||('http_'+response.status);
   ervBrainRetryAt=Date.now()+15000;
   console.warn("ERV Brain request rejected:",response.status,ervBrainStatus,result.detail||"");
  }
 }catch(error){
  ervBrainStatus='network_error';ervBrainRetryAt=Date.now()+15000;
  console.warn("ERV Brain network error:",error?.message||error);
 }finally{
  window.__ervBrainStatus=ervBrainStatus;ervBrainBusy=false;
 }
}
function think(r){
 ticks++;
  const me=r.currentPlayer,team=teamId(me),ball=point(r.getBall?.(),false),players=Array.isArray(r.state?.players)?r.state.players:[],now=Date.now();
 if(!ball){r.setKeyState(0);return}
 const velocities=new Map();
 const estimateVelocity=(pos,old)=>{
  if(!old?.pos||!old?.at)return{x:0,y:0};
  const dt=Math.max(0.008,Math.min(0.25,(now-old.at)/1000));
  let x=(pos.x-old.pos.x)/dt,y=(pos.y-old.pos.y)/dt;
  const speed=Math.hypot(x,y),scale=speed>900?900/speed:1;
  return{x:x*scale,y:y*scale};
 };
 const ballV=estimateVelocity(ball,previousBall);velocities.set('ball',ballV);previousBall={pos:ball,at:now};
 const ballForecast=sampleExactBallPath(r);
 for(const p of players){if(!p?.disc)continue;const pos=point(p.disc,false);if(!pos)continue;const old=previousPlayers.get(p.id);velocities.set(p.id,estimateVelocity(pos,old));previousPlayers.set(p.id,{pos,at:now})}
 // Match learning is deliberately disabled: use existing tactics without collecting new examples.
 if(!me||(team!==1&&team!==2)){role='spectator';r.setKeyState(0);return}
 const mine=point(r.getPlayerDisc?.(r.currentPlayerId)||me.disc,false);if(!mine){r.setKeyState(0);return}
 if(runGoalCelebration(r,team,mine,players,now))return;
 const opponentTeam=team===1?2:1;
 const liveMates=players.filter(p=>p&&p.id!==r.currentPlayerId&&teamId(p)===team&&point(p.disc,false));
 const liveOpponents=players.filter(p=>p&&teamId(p)===opponentTeam&&point(p.disc,false));
 if(window.ERVTactics){
  const tacticalPlayers=players.filter(p=>p&&p.disc).map(p=>({
   id:p.id,team:teamId(p),pos:point(p.disc,false),velocity:velocities.get(p.id)||{x:0,y:0}
  })).filter(p=>p.pos);
  const decision=window.ERVTactics.decide({
   team,selfId:r.currentPlayerId,mine,ball,fieldBounds:readFieldBounds(r),ballVelocity:ballV,
   ballPhysics:readBallPhysics(r),
   mineVelocity:velocities.get(r.currentPlayerId)||{x:0,y:0},
   players:tacticalPlayers,goalX:420,ballPredictions:ballForecast,passRequests:[...passRequests.values()].filter(q=>q.until>Date.now())
  });
  if(window.ERVGameStyle){
   const styleContext={team,selfId:r.currentPlayerId,mine,ball,owner:decision.owner,players:tacticalPlayers,
    fieldBounds:readFieldBounds(r),pressure:decision.prediction?.pressure,
    opponentShotThreat:decision.prediction?.opponentShotThreat};
   Object.assign(decision,window.ERVGameStyle.apply(decision,styleContext,ervGameStyleSelection));
  }
  // Saved video patterns remain untouched. No in-match pattern learning or writes.
  role=decision.role;
  // Vitor Kloy's MIT lookahead planner is used as a second-stage dribble
  // evaluator only while ERV itself controls the ball. Team decisions
  // (passes, support, pressing and defensive duties) remain with ERV Tactics.
  let directAction=null;
  const ownsBall=decision.owner&&String(decision.owner.id)===String(r.currentPlayerId);
  requestErvBrain(decision,{team,selfId:r.currentPlayerId,mine,mineVelocity:velocities.get(r.currentPlayerId)||{x:0,y:0},ball,ballVelocity:ballV,players:tacticalPlayers});
  const currentOwner=decision.owner?{id:decision.owner.id,team:decision.owner.team}:null;
  if(lastBrainOwner&&currentOwner&&String(lastBrainOwner.id)!==String(currentOwner.id)
    &&lastBrainOwner.team===team&&currentOwner.team!==team&&now-lastBrainFeedbackAt>1800){
    lastBrainFeedbackAt=now;
    fetch("/api/brain/feedback",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({sessionId:browserSessionId,eventType:"turnover",previousOwner:lastBrainOwner,
        currentOwner,role:decision.role,reason:decision.reason,mine,ball,ballVelocity:ballV,
        players:tacticalPlayers.slice(0,8).map(p=>({id:p.id,team:p.team,x:p.pos.x,y:p.pos.y,vx:p.velocity.x,vy:p.velocity.y}))})})
      .catch(error=>console.debug("ERV brain feedback:",error?.message||error));
  }
  if(currentOwner)lastBrainOwner=currentOwner;
  const plannerEligible=false; // Temporarily disabled: approximate planner touches were destabilizing ball control.
  if(plannerEligible){
   try{
    if(!window.__ervVitorCachedAt||now-window.__ervVitorCachedAt>=70){
     window.__ervVitorCachedAction=window.ERVVitorPlanner.decide({
      team,selfId:r.currentPlayerId,mine,ball,
      mineVelocity:velocities.get(r.currentPlayerId)||{x:0,y:0},
      ballVelocity:ballV,players:tacticalPlayers,fieldBounds:readFieldBounds(r),
      previousDirection:window.__ervVitorPreviousDirection||{x:0,y:0}
     });
     window.__ervVitorCachedAt=now;
    }
    directAction=window.__ervVitorCachedAction||null;
    if(directAction){
     window.__ervVitorPreviousDirection={x:directAction.dirX,y:directAction.dirY};
     role='lookahead-'+(directAction.kick?'touch':'dribble');
     decision.reason='evaluación de hasta 1.458 secuencias con física aproximada de HaxBall';
     decision.plannedAlternatives=Math.max(decision.plannedAlternatives||0,directAction.examined||0);
    }
   }catch(error){console.warn('ERV Vitor planner fallback:',error)}
  }
  // A gate-approved HaxBallGym policy may control carrier movement and kick mode.\n  // ERV Tactics remains responsible for passing, shot selection and defensive coverage.
  neuralLastAction={dx:0,dy:0,kick:false,valid:false};
  const brainFresh=false; // Qwen queda en modo observador hasta validar su impacto en partidas reales.
  // Qwen can choose between two validated defensive shapes; it cannot invent
  // a shot, pass target, or raw movement vector.
  if(brainFresh&&!ownsBall&&decision.owner&&decision.owner.team!==team){
    const bounds=readFieldBounds(r);
    const ownGoalX=team===1?-bounds.halfX:bounds.halfX;
    const carrier=decision.owner.future||decision.owner.pos||ball;
    if(ervBrainAdvice.focus==="defend"){
      decision.target={
        x:Math.max(-bounds.halfX+24,Math.min(bounds.halfX-24,carrier.x+(ownGoalX-carrier.x)*0.30)),
        y:Math.max(-bounds.halfY+22,Math.min(bounds.halfY-22,carrier.y*0.48))
      };
      decision.role="brain-goal-cover";
    }else if(ervBrainAdvice.focus==="press"){
      decision.target={
        x:Math.max(-bounds.halfX+20,Math.min(bounds.halfX-20,carrier.x+(ball.x-carrier.x)*0.18)),
        y:Math.max(-bounds.halfY+20,Math.min(bounds.halfY-20,carrier.y))
      };
      decision.role="brain-press";
    }
  }
  const tacticalMove=steerDirection(decision.target,mine,velocities.get(r.currentPlayerId)||{x:0,y:0});
  let learnedSupportMove=null,learnedCarrierMove=null,learnedCarrierKickMode=0;
  const policyReady=neuralPolicy?.obs_dim===42&&neuralPolicy?.deployment_gate_passed===true;
  const modelMayHelp=["support-run","supporting","1v1-active-press","1v1-controlled-press","1v1-shot-lane","1v1-goal-cover"].includes(decision.role)&&policyReady&&!ownsBall;
  const modelMayControl=false; // The replay showed unstable carrier inputs: never let an unvalidated PPO action override a shot, pass, dribble or recovery target. Keep the learned policy limited to aligned off-ball support until it passes a real-match carrier benchmark.
  if(modelMayHelp||modelMayControl){
    try{
      const learned=neuralAction(buildNeuralObservation(
        team,r.currentPlayerId,mine,velocities.get(r.currentPlayerId)||{x:0,y:0},
        ball,ballV,tacticalPlayers,readNeuralGeometry(r)
      ));
      const mirrorX=team===1?1:-1;
      const candidate={x:learned.dx*mirrorX,y:-learned.dy};
      const dot=candidate.x*tacticalMove.x+candidate.y*tacticalMove.y;
      const magnitude=Math.hypot(candidate.x,candidate.y);
      // The learned policy can refine an off-ball run only when it agrees with
      // the tactical target. It cannot reverse a run or override a shot/pass.
      if(modelMayControl&&magnitude>0){
        learnedCarrierMove=candidate;
        learnedCarrierKickMode=learned.kickMode;
        neuralLastAction={dx:learned.dx,dy:learned.dy,kick:learned.kick,valid:true};
      }else if(magnitude>0&&dot>=0.75){
        learnedSupportMove=candidate;
        neuralLastAction={dx:learned.dx,dy:learned.dy,kick:false,valid:true};
      }
    }catch(error){console.debug('ERV HaxBallGym support fallback:',error?.message||error)}
  }
  const move=directAction
    ?{x:directAction.dirX,y:directAction.dirY}
    :(learnedCarrierMove||learnedSupportMove||tacticalMove);
  // Qwen is a bounded safety reviewer, not a frame-by-frame controller.
  // A fresh high-risk warning can veto speculative neural rapid-fire, but it
  // cannot cancel an evaluated shot, safe pass, or emergency clearance.
  const brainHighRisk=brainFresh&&ervBrainAdvice.risk==="high";
  const evaluatedKick=["shooting","passing","bank-passing","defensive-clearance","own-goal-clear"].includes(decision.role);
  const neuralKickAllowed=!(brainHighRisk&&ownsBall&&!evaluatedKick);
  const kickIntent=directAction?directAction.kick:
    (learnedCarrierKickMode>0&&neuralKickAllowed?true:decision.kick);
  // Rapid-fire is disabled when Qwen flags an unassessed high-risk touch.
  const doKick=Boolean(kickIntent&&(!(brainHighRisk&&ownsBall&&!evaluatedKick))
    &&(learnedCarrierKickMode===2&&neuralKickAllowed||now-lastKick>34));
  if(doKick)lastKick=now;
  r.setKeyState(keys(move.x,move.y,doKick));
  if(mode==='learn'&&decision.owner){
   const current={id:decision.owner.id,team:decision.owner.team,x:decision.owner.future?.x??decision.owner.pos?.x??ball.x};
   if(lastPossessor&&lastPossessor.id!==current.id){
    if(lastPossessor.team===current.team){
     saveExample({t:now,kind:'learn_pass',from:lastPossessor.id,to:current.id,team:current.team,completed:true,forward:(current.x-lastPossessor.x)*(team===1?1:-1)>0});
     learned.passes++;learned.completedPasses++;
    }else{
     saveExample({t:now,kind:'learn_turnover',from:lastPossessor.id,to:current.id,team:current.team});
     learned.turnovers++;
    }
    updateLearningStats();
   }
   lastPossessor=current;
   if(current.id===r.currentPlayerId&&now-lastDribbleAt>1500){
    saveExample({t:now,kind:'learn_dribble',player:r.currentPlayerId,team,progress:(ballV.x)*(team===1?1:-1)});
    learned.dribbles++;lastDribbleAt=now;updateLearningStats();
   }
  }else if(mode==='learn'&&!decision.owner&&now-lastDribbleAt>1800){lastPossessor=null}
  if(ticks%90===0){
   document.getElementById('analysis').textContent='Plan '+role+' · '+(decision.reason||'evaluación de cancha')+' · '+(decision.plannedAlternatives||0)+' alternatives · prediction '+(ballForecast.length?'physics-based':'estimated')+' · look-ahead: '+Math.round(decision.prediction?.lookPoint?.x||0)+','+Math.round(decision.prediction?.lookPoint?.y||0)+' · +0.24s: '+Math.round(decision.prediction?.ballIn025?.x||0)+','+Math.round(decision.prediction?.ballIn025?.y||0)+' · own/opponent arrival: '+(decision.prediction?.bestOwnArrival??'—')+'/'+(decision.prediction?.bestOpponentArrival??'—')+' s · '+decision.teamSize+' teammates / '+decision.opponentCount+' opponents.'+(ervBrainAdvice?' · BRAIN '+ervBrainAdvice.focus+'/'+ervBrainAdvice.risk+': '+ervBrainAdvice.advice:' · Brain: '+ervBrainStatus);
   updateLearningStats();
  }
  return;
 }
 const attack=team===1?1:-1,goal={x:attack*readNeuralGeometry(r).goalX,y:0},horizon=0.34;
 const predict=(p,v,t=horizon)=>({x:p.x+v.x*t,y:p.y+v.y*t});
 const predictedBall=predict(ball,ballV),mates=[],opps=[];
 for(const p of players){if(!p?.disc||p.id===r.currentPlayerId)continue;const pos=point(p.disc,false);if(!pos)continue;const v=velocities.get(p.id)||{x:0,y:0},future=predict(pos,v);const item={id:p.id,pos,future,velocity:v,distBall:dist(future,predictedBall)};if(teamId(p)===team)mates.push(item);else if(teamId(p)===opponentTeam)opps.push(item)}
 const mineV=velocities.get(r.currentPlayerId)||{x:0,y:0},futureMine=predict(mine,mineV),mineDist=dist(futureMine,predictedBall),nearestMate=mates.reduce((a,b)=>!a||b.distBall<a.distBall?b:a,null),first=!nearestMate||mineDist<=nearestMate.distBall+10;
 const goalDist=dist(predictedBall,goal),nearestOpponent=opps.reduce((a,b)=>!a||dist(b.future,futureMine)<dist(a.future,futureMine)?b:a,null);
 const possessor=[{id:r.currentPlayerId,team,pos:futureMine,d:mineDist},...mates.map(m=>({id:m.id,team,pos:m.future,d:m.distBall})),...opps.map(o=>({id:o.id,team:opponentTeam,pos:o.future,d:o.distBall}))].filter(p=>p.d<34).sort((a,b)=>a.d-b.d)[0]||null;
 if(mode==='learn'&&possessor){if(lastPossessor&&lastPossessor.id!==possessor.id){if(lastPossessor.team===possessor.team){const event={t:now,kind:'learn_pass',from:lastPossessor.id,to:possessor.id,team:possessor.team,completed:true,forward:(possessor.pos.x-lastPossessor.pos.x)*attack>0};saveExample(event);learned.passes++;learned.completedPasses++}else{const event={t:now,kind:'learn_turnover',from:lastPossessor.id,to:possessor.id,team:possessor.team};saveExample(event);learned.turnovers++}updateLearningStats()}lastPossessor=possessor;if(now-lastDribbleAt>1500&&mineDist<34){const event={t:now,kind:'learn_dribble',player:r.currentPlayerId,team,progress:0};saveExample(event);learned.dribbles++;lastDribbleAt=now;updateLearningStats()}}else if(mode==='learn'&&!possessor&&now-lastDribbleAt>1800){lastPossessor=null}
 let target,pass=null,kick=false;
 if(first){target={x:predictedBall.x-ballV.x*0.08,y:predictedBall.y-ballV.y*0.08};role=predictedBall.x*attack< -90?'defender':'pressing'}
 else{const side=mine.y<=predictedBall.y?-1:1;target={x:Math.max(-360,Math.min(360,predictedBall.x+attack*115)),y:Math.max(-175,Math.min(175,predictedBall.y+side*105))};role=goalDist<270?'attacker-support':'midfielder-support'}
 if(mineDist<47&&mates.length){const candidates=mates.filter(m=>(m.future.x-predictedBall.x)*attack>24).map(m=>{const pressure=opps.reduce((v,o)=>Math.min(v,dist(o.future,m.future)),Infinity);const lane=opps.reduce((v,o)=>Math.min(v,distToSegment(o.future,predictedBall,m.future)),Infinity);const forward=(m.future.x-predictedBall.x)*attack,length=dist(predictedBall,m.future),score=Math.min(pressure,180)*0.48+Math.min(lane,100)*0.62+Math.min(forward,180)*0.24-Math.max(0,length-180)*0.22;return{...m,pressure,lane,score}}).sort((a,b)=>b.score-a.score);pass=candidates[0]||null}
 const pressureAtBall=opps.reduce((v,o)=>Math.min(v,dist(o.future,predictedBall)),Infinity),passRate=learned.passes?learned.completedPasses/learned.passes:0.5,passThreshold=learned.passes>=8?(passRate>0.62?72:passRate<0.35?112:90):88;
 if(mineDist<42){if(goalDist<205){kick=true;target=goal;role='shooting'}else if(pass&&pass.score>passThreshold&&(pressureAtBall<105||pass.pressure>85)){kick=true;target=pass.future;role='passing'}else{const danger=nearestOpponent?{x:futureMine.x-nearestOpponent.future.x,y:futureMine.y-nearestOpponent.future.y}:{x:0,y:0},evade=direction(danger.x,danger.y);target={x:predictedBall.x+attack*155,y:Math.max(-175,Math.min(175,predictedBall.y+evade.y*100+(Math.abs(danger.y)<35?(predictedBall.y>0?-70:70):0)))};role='dribbling'}}
 for(const mate of mates){if(dist(target,mate.future)<42&&!kick)target={x:target.x,y:Math.max(-180,Math.min(180,target.y+(target.y>=0?-58:58)))}}
 const move=direction(target.x-mine.x,target.y-mine.y),doKick=kick&&now-lastKick>360;if(doKick)lastKick=now;
 if(mode==='learn'&&ticks%120===0){document.getElementById('analysis').textContent='Learning while playing: predicting trajectories, evaluating space, and recording passes, dribbles, and turnovers. Last decision: '+role+'.';updateLearningStats()}
 r.setKeyState(keys(move.x,move.y,doKick));
}
function distToSegment(p,a,b){const dx=b.x-a.x,dy=b.y-a.y,l2=dx*dx+dy*dy;if(!l2)return dist(p,a);const t=Math.max(0,Math.min(1,((p.x-a.x)*dx+(p.y-a.y)*dy)/l2));return dist(p,{x:a.x+t*dx,y:a.y+t*dy})}

form.addEventListener('submit',async e=>{
e.preventDefault();if(active||pending)return;
try{
if(typeof abcHaxballAPI!=='function')throw new Error('HaxBall library failed to load. Refresh the page.');
roomId=parseId($('room').value.trim());
const name=$('name').value.trim()||'ERV',avatar=$('avatar').value.trim()||'17';
joinBtn.disabled=true;say('Generating HaxBall identity…');
report({status:'connecting',roomConfigured:true,roomId,botName:name,avatar,ticks:0,role:'generating_identity',error:null,roomConnected:false});
// The public node-haxball proxy sleeps when idle. Wake it before asking HaxBall's
// master server for the room, otherwise the client can remain at state 0.
say('Waking HaxBall connection service…');
const wakeController=new AbortController();
const wakeTimer=setTimeout(()=>wakeController.abort(),70000);
try{
 await fetch('https://node-haxball.onrender.com/status',{method:'GET',mode:'no-cors',cache:'no-store',signal:wakeController.signal});
}catch(wakeError){
 throw new Error('HaxBall connection service did not respond. The public proxy may be offline or waking up. Try again shortly.');
}finally{clearTimeout(wakeTimer)}
const API=abcHaxballAPI(window,{proxy:{WebSocketUrl:'wss://node-haxball.onrender.com/',HttpUrl:'https://node-haxball.onrender.com/rs/'},stunServer:'stun:stun.cloudflare.com:3478'});
let authTimer;
let generated;
try{
 generated=await Promise.race([
  API.Utils.generateAuth(),
  new Promise((_,reject)=>{authTimer=setTimeout(()=>reject(new Error('Identity generation timed out after 15 seconds. Check your connection and reload the panel.')),15000)})
 ]);
}finally{clearTimeout(authTimer)}
const authObj=generated?.[1];
if(!authObj)throw new Error('HaxBall did not return a valid identity.');
say('Identity ready. Joining the HaxBall room…');
const playerGeo={lat:40,lon:40,flag:String(countrySelect.value||'AR').trim().slice(0,2).toLowerCase()};
pending=API.Room.join({id:roomId,password:$('password').value||undefined,authObj},{
storage:{player_name:name,avatar,geo:playerGeo},
onConnInfo:(state,extraInfo)=>{
 const stateNames={[-1]:'Trying reverse connection',0:'Connecting to HaxBall master',1:'Connecting to room host',2:'Waiting for room state',3:'Connection active',4:'Connection failed'};
 const stateLabel=stateNames[state]||String(state);
 const detail=extraInfo?(typeof extraInfo==='object'?(extraInfo.message||extraInfo.code||JSON.stringify(extraInfo)):String(extraInfo)):'';
 report({connection:stateLabel,connectionCode:state});
 say(state===3?'Connection active. Finishing room setup…':stateLabel+(detail?' · '+detail:''));
},
onOpen:r=>{
 if(joinWatchdog){clearTimeout(joinWatchdog);joinWatchdog=null}
 joined=r;pending=null;active=true;joinBtn.disabled=false;
say('Connected. Playing with saved tactics. Match recording is disabled.');
r.onPlayerChat=(playerId,message)=>registerPassRequest(playerId,message);
r.onPlayerInputChange=(playerId,inputValue)=>registerKickPassRequest(r,playerId,inputValue);
r.onPlayerBallKick=player=>{
 const kicker=player&&typeof player==='object'?player:(r.state?.players||[]).find(p=>String(p?.id)===String(player));
 if(kicker)lastScoringTouch={id:kicker.id,team:teamId(kicker),at:Date.now()};
};
r.onTeamGoal=goalTeam=>{
 const scoredTeam=typeof goalTeam==='number'?goalTeam:teamId(goalTeam);
 const ownTeam=teamId(r.currentPlayer),now=Date.now(),touch=lastScoringTouch;
 goalCelebration=null;
 if(scoredTeam===ownTeam&&touch&&touch.team===scoredTeam&&now-touch.at<8000){
  goalCelebration={team:scoredTeam,scorerId:touch.id,startedAt:now,until:now+2600};
 }
 lastScoringTouch=null;
};
r.onPlayerLeave=(player)=>{
 const id=player?.id;
 passRequests.delete(id);requestSignals.delete(id);
 kickInputStates.delete(String(id));kickRequestSignals.delete(String(id));
 if(lastScoringTouch&&String(lastScoringTouch.id)===String(id))lastScoringTouch=null;
};
r.onGameTick=()=>{try{think(r);report({status:'connected',roomConnected:true,roomConfigured:true,roomId,botName:name,avatar,ticks,role,error:null})}catch(err){console.error('ERV tick:',err)}};
r.onGameStart=()=>{role='starting';lastScoringTouch=null;goalCelebration=null;r.setKeyState(0)};
r.onGameStop=()=>{role='paused';lastScoringTouch=null;goalCelebration=null;r.setKeyState(0)};
r.onPlayerTeamChange=pid=>{
 kickInputStates.delete(String(pid));kickRequestSignals.delete(String(pid));
 const changed=(r.state?.players||[]).find(p=>String(p?.id)===String(pid));
 if(changed&&teamId(changed)!==teamId(r.currentPlayer))passRequests.delete(pid);
 if(String(pid)===String(r.currentPlayerId)&&teamId(r.currentPlayer)===0){role='spectator';r.setKeyState(0)}
};
report({status:'connected',roomConnected:true,roomConfigured:true,roomId,botName:name,avatar,ticks:0,role:'waiting',error:null});
// No enviar mensajes automáticos al chat al conectar.
},
onClose:reason=>{
if(joinWatchdog){clearTimeout(joinWatchdog);joinWatchdog=null}
const code=reason?.code??reason?.a1??null;
const msg=code===8?'Code 8: WebRTC connection to the host failed (NAT/firewall or proxy issue).':code===5?'Incorrect password.':'Connection closed'+(code!=null?' (código '+code+')':'')+'.';
joined=null;pending=null;active=false;joinBtn.disabled=false;say('Disconnected · '+msg);
report({status:'disconnected',roomConnected:false,roomConfigured:true,roomId,botName:name,avatar,ticks,role:'disconnected',error:msg});
}
});
joinWatchdog=setTimeout(()=>{
 if(!active&&pending){
  try{pending.cancel?.()}catch(_){}
  pending=null;joinWatchdog=null;joinBtn.disabled=false;
  const msg='Room connection timed out. The HaxBall proxy or room host may be unreachable. Try again, and check that the room link is valid.';
  say(msg);report({status:'error',roomConnected:false,roomConfigured:true,roomId,botName:name,avatar,ticks,role:'timeout',error:msg});
 }
},35000);
}catch(err){if(joinWatchdog){clearTimeout(joinWatchdog);joinWatchdog=null}pending=null;active=false;joinBtn.disabled=false;const msg=err?.message||String(err);say('Error: '+msg);report({status:'error',roomConnected:false,roomConfigured:Boolean(roomId),roomId,error:msg,role:'error'})}
});
function sendChatMessage(){const field=$('chatMessage'),message=field.value.trim();if(!message){$('chatStatus').textContent='Enter a message first.';return}if(!active||!joined){$('chatStatus').textContent='ERV is not connected to a room.';return}try{joined.sendChat(message);$('chatStatus').textContent='Message sent: '+message;field.value=''}catch(error){$('chatStatus').textContent='Could not send: '+(error?.message||String(error))}}$('sendChat').addEventListener('click',sendChatMessage);$('chatMessage').addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();sendChatMessage()}});
$('stop').addEventListener('click',()=>{try{pending?.cancel?.();joined?.setKeyState?.(0);joined?.leave?.()}catch(_){}pending=null;joined=null;active=false;joinBtn.disabled=false;say('ERV disconnected.');report({status:'disconnected',roomConnected:false,roomConfigured:Boolean(roomId),roomId,error:null,role:'disconnected'})});
window.addEventListener('beforeunload',()=>{try{pending?.cancel?.();joined?.leave?.()}catch(_){}});
</script></body></html>`;

app.get("/bot",(_req,res)=>res.type("html").send(panel));
app.get("/",(_req,res)=>res.type("html").send(`<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ERV HAXBALL AI</title><style>*{box-sizing:border-box}body{margin:0;padding:22px;background:#0b1020;color:#edf2ff;font-family:Inter,system-ui,Arial}.wrap{max-width:1100px;margin:auto}.head{padding:8px 4px 20px}h1{margin:0;font-size:26px;letter-spacing:-.5px}.sub{color:#68736c;font-size:14px;margin-top:7px}.notice{margin-top:15px;padding:13px 15px;background:#f5f6f3;border:1px solid #d9dfd9;border-left:3px solid #8d6a35;color:#59635c;font-size:13px;line-height:1.55}.notice strong{color:#303b33}.bots{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:18px}.slot{min-width:0;border:1px solid #293653;border-radius:16px;overflow:hidden;background:#131b30}.slot h2{font-size:16px;margin:0;padding:14px 16px;border-bottom:1px solid #293653}.slot iframe{display:block;width:100%;height:1480px;border:0;background:#0b1020}@media(max-width:600px){body{padding:12px}.slot iframe{height:1480px}}</style></head><body><div class="wrap"><header class="head"><h1>ERV HAXBALL AI</h1><div class="sub">Experimental tool for private rooms and controlled testing.</div><div class="notice"><strong>Important:</strong> Do not use ERV in ranked matches or public rooms without authorization. Using bots may violate HaxBall or host rules and may result in removal or bans. Use it only in private rooms, test rooms, or rooms where you have permission.</div></header><div class="bots"><section class="slot"><h2>Bot 1</h2><iframe title="Bot 1 settings" src="/bot?slot=1"></iframe></section><section class="slot"><h2>Bot 2</h2><iframe title="Bot 2 settings" src="/bot?slot=2"></iframe></section><section class="slot"><h2>Bot 3</h2><iframe title="Bot 3 settings" src="/bot?slot=3"></iframe></section></div></div></body></html>`));
async function proxySimulator(pathname,method,req,res){
  if(method!=="GET"&&req.get("origin")!=="https://erv-haxball-bot.onrender.com")return res.status(403).json({ok:false,error:"origin_not_allowed"});
  const base=String(process.env.ERV_SIMULATOR_URL||"").replace(/\/+$/,"");
  if(!base)return res.status(503).json({ok:false,error:"simulator_not_configured"});
  const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),12000);
  try{
    const response=await fetch(base+pathname,{method,headers:{"x-erv-control-token":process.env.ERV_SIM_CONTROL_TOKEN||""},signal:controller.signal});
    const data=await response.json().catch(()=>({error:"invalid_simulator_response"}));
    res.status(response.status).json(data);
  }catch(error){res.status(502).json({ok:false,error:"simulator_unreachable",detail:error.message})}
  finally{clearTimeout(timer)}
}
app.get("/api/simulator/status",(req,res)=>proxySimulator("/status","GET",req,res));
app.post("/api/simulator/start",(req,res)=>proxySimulator("/start","POST",req,res));
app.post("/api/simulator/stop",(req,res)=>proxySimulator("/stop","POST",req,res));

app.get("/api/training/checkpoint",async(_req,res)=>{
  if(!dbReady)return res.status(503).json({ok:false,database:"unavailable"});
  try{
    const q=await pool.query("SELECT checkpoint,updated_at FROM public.erv_training_checkpoints WHERE id=1");
    res.json({ok:true,checkpoint:q.rows[0]?.checkpoint||null,updatedAt:q.rows[0]?.updated_at||null});
  }catch(error){
    console.error("Training checkpoint read error:",error.message);
    res.status(500).json({ok:false,error:"checkpoint_read_failed"});
  }
});
app.post("/api/training/checkpoint",async(req,res)=>{
  const expected=process.env.ERV_SIM_PUSH_TOKEN;
  if(!expected||req.get("x-erv-sim-token")!==expected)return res.status(401).json({ok:false,error:"unauthorized"});
  if(!dbReady)return res.status(503).json({ok:false,database:"unavailable"});
  try{
    if(req.body?.clear===true){
      await pool.query("DELETE FROM public.erv_training_checkpoints WHERE id=1");
      return res.json({ok:true,cleared:true});
    }
    const checkpoint=req.body?.checkpoint;
    if(!checkpoint||!Number.isInteger(checkpoint.iteration)||checkpoint.iteration<0
      ||!checkpoint.weights||typeof checkpoint.weights!=="object")
      return res.status(400).json({ok:false,error:"invalid_checkpoint"});
    await pool.query(
      "INSERT INTO public.erv_training_checkpoints (id,checkpoint,updated_at) VALUES (1,$1::jsonb,NOW()) ON CONFLICT (id) DO UPDATE SET checkpoint=EXCLUDED.checkpoint,updated_at=NOW()",
      [JSON.stringify(checkpoint)]
    );
    res.json({ok:true,saved:true,iteration:checkpoint.iteration});
  }catch(error){
    console.error("Training checkpoint save error:",error.message);
    res.status(500).json({ok:false,error:"checkpoint_save_failed"});
  }
});

app.get("/api/training/policy",async(_req,res)=>{
  try{
    const staticPolicy=JSON.parse(require("fs").readFileSync(path.join(__dirname,"public","erv-policy.json"),"utf8"));
    if((staticPolicy?.deployment_gate_passed===true||staticPolicy?.forced_publish===true)&&staticPolicy?.obs_dim===42&&staticPolicy?.obs_type==="shared-nearest")
      return res.json(staticPolicy);
  }catch(error){}
  if(dbReady){
    try{
      const q=await pool.query("SELECT policy FROM public.erv_policy_artifacts WHERE policy->>'deployment_gate_passed'='true' AND policy->>'obs_dim'='42' AND policy->>'obs_type'='shared-nearest' ORDER BY id DESC LIMIT 1");
      if(q.rows.length && q.rows[0].policy?.deployment_gate_passed===true)
        return res.json(q.rows[0].policy);
    }catch(error){console.error("Policy read error:",error.message)}
  }
  res.sendFile(path.join(__dirname,"public","erv-policy.json"));
});
app.post("/api/training/policy",async(req,res)=>{
  const expected=process.env.ERV_SIM_PUSH_TOKEN;
  if(!expected||req.get("x-erv-sim-token")!==expected)return res.status(401).json({ok:false,error:"unauthorized"});
  if(!dbReady)return res.status(503).json({ok:false,error:"database_unavailable"});
  const policy=req.body?.policy;
  const formats=["1v1","2v2","3v3","4v4"];
  const scores=formats.map(key=>Number(policy?.evaluation?.[key]?.net));
  const candidateGoals=formats.map(key=>Number(policy?.evaluation?.[key]?.candidate_goals));
  const opponentGoals=formats.map(key=>Number(policy?.evaluation?.[key]?.opponent_goals));
  const validEvaluation=policy?.deployment_gate_passed===true
    &&scores.every(Number.isFinite)&&candidateGoals.every(Number.isFinite)
    &&opponentGoals.every(Number.isFinite)
    &&Math.min(...scores)>=-2&&scores[0]>=0&&scores.reduce((sum,value)=>sum+value,0)>=4;
  if(!policy||policy.obs_dim!==42||policy.obs_type!=="shared-nearest"
    ||!policy.trunk0||!policy.trunk2||!policy.head_x||!policy.head_y||!policy.head_k
    ||!validEvaluation)
    return res.status(400).json({ok:false,error:"policy_failed_cross_format_gate"});
  try{
    await pool.query("INSERT INTO public.erv_policy_artifacts (policy,source) VALUES ($1::jsonb,'self-play')",[JSON.stringify(policy)]);
    res.json({ok:true,saved:true,name:policy.name||"ERV"});
  }catch(error){console.error("Policy save error:",error.message);res.status(500).json({ok:false,error:"policy_save_failed"})}
});


// ERV Brain: asynchronous strategic review through Groq. Never called from the
// physics tick itself; live movement remains deterministic and latency-safe.
const brainRate = new Map();
const brainTelemetry={lastRequestAt:null,lastRole:null,lastResult:"never",lastProviderStatus:null};
app.get("/api/brain/status",(_req,res)=>res.json({ok:true,keyConfigured:Boolean(process.env.GROQ_API_KEY),model:process.env.GROQ_MODEL||"qwen/qwen3.8-27b",...brainTelemetry}));
app.post("/api/brain/feedback",async(req,res)=>{
  if(!dbReady)return res.status(503).json({ok:false,error:"database_unavailable"});
  const body=req.body||{},sessionId=String(body.sessionId||"").slice(0,100);
  if(!sessionId||body.eventType!=="turnover"||!body.previousOwner||!body.currentOwner
    ||!body.mine||!body.ball||![body.mine.x,body.mine.y,body.ball.x,body.ball.y].every(Number.isFinite)
    ||!Array.isArray(body.players)||body.players.length>8)
    return res.status(400).json({ok:false,error:"invalid_feedback"});
  try{
    const payload={role:String(body.role||"unknown").slice(0,64),reason:String(body.reason||"").slice(0,180),
      previousOwner:body.previousOwner,currentOwner:body.currentOwner,mine:body.mine,ball:body.ball,
      ballVelocity:body.ballVelocity||{x:0,y:0},players:body.players};
    await pool.query("INSERT INTO public.erv_brain_feedback (session_id,event_type,payload) VALUES ($1,'turnover',$2::jsonb)",
      [sessionId,JSON.stringify(payload)]);
    brainTelemetry.lastFeedbackAt=new Date().toISOString();
    return res.json({ok:true,saved:true});
  }catch(error){console.error("[ERV Brain] feedback save failed:",error.message);return res.status(500).json({ok:false,error:"feedback_save_failed"})}
});
app.post("/api/brain/advice", async (req,res) => {
  if (!process.env.GROQ_API_KEY) {brainTelemetry.lastResult="groq_key_missing";console.error("[ERV Brain] GROQ_API_KEY is not configured");return res.status(503).json({ok:false,enabled:false,error:"groq_key_missing"});}
  const now=Date.now(), ip=req.ip||"unknown", day=new Date(now).toISOString().slice(0,10);
  const slot=brainRate.get(ip)||{minuteStart:now,minuteCount:0,day,dayCount:0};
  if(now-slot.minuteStart>60000){slot.minuteStart=now;slot.minuteCount=0}
  if(slot.day!==day){slot.day=day;slot.dayCount=0}
  slot.minuteCount++;slot.dayCount++;brainRate.set(ip,slot);
  // Stay below Groq's documented Free-plan Qwen quota (100 requests/day, 10/min).
  if(slot.minuteCount>8||slot.dayCount>90){brainTelemetry.lastResult="free_quota_guard";return res.status(429).json({ok:false,error:"free_quota_guard"});}
  const body=req.body||{};
  // Accept any bounded tactical role emitted by the live planner. A rigid
  // allow-list silently rejected valid/new ERV roles before Groq was reached.
  if(!String(body.role||"").trim() || String(body.role).length>64 || !body.ball || !body.mine
    || ![body.ball.x,body.ball.y,body.mine.x,body.mine.y].every(Number.isFinite)
    || !Array.isArray(body.players) || body.players.length>12)
    return res.status(400).json({ok:false,error:"invalid_snapshot"});
  brainTelemetry.lastRequestAt=new Date(now).toISOString();
  brainTelemetry.lastRole=String(body.role).slice(0,64);
  brainTelemetry.lastResult="request_received";
  console.log("[ERV Brain] advice request received; role="+brainTelemetry.lastRole);
  const compact={
    role:String(body.role), reason:String(body.reason||"").slice(0,180),
    team:body.team===1?1:body.team===2?2:0,selfId:body.selfId??null,
    owner:body.owner?{id:body.owner.id??null,team:body.owner.team===1?1:body.owner.team===2?2:0}:null,
    teamSize:Math.max(1,Math.min(4,Number(body.teamSize)||1)),
    opponentCount:Math.max(0,Math.min(4,Number(body.opponentCount)||0)),
    mine:{x:Math.round(body.mine.x),y:Math.round(body.mine.y),
      vx:Math.round(Number(body.mineVelocity?.x)||0),vy:Math.round(Number(body.mineVelocity?.y)||0)},
    ball:{x:Math.round(body.ball.x),y:Math.round(body.ball.y),
      vx:Math.round(Number(body.ballVelocity?.x)||0),vy:Math.round(Number(body.ballVelocity?.y)||0)},
    players:body.players.map(p=>({
      id:p.id??null,team:p.team===1?1:p.team===2?2:0,
      x:Math.round(Number(p.x)||0),y:Math.round(Number(p.y)||0),
      vx:Math.round(Number(p.vx)||0),vy:Math.round(Number(p.vy)||0)
    })),
    prediction:body.prediction&&typeof body.prediction==="object"?{
      ownArrival:Number(body.prediction.bestOwnArrival)||null,
      opponentArrival:Number(body.prediction.bestOpponentArrival)||null,
      openGoalLane:Boolean(body.prediction.openGoalLane),
      opponentShotThreat:Boolean(body.prediction.opponentShotThreat)
    }:{}
  };
  let recentFeedback=[];
  if(dbReady){
    try{
      const q=await pool.query("SELECT event_type,payload,created_at FROM public.erv_brain_feedback ORDER BY created_at DESC LIMIT 8");
      recentFeedback=q.rows.map(row=>({type:row.event_type,role:row.payload?.role||"unknown",
        reason:String(row.payload?.reason||"").slice(0,140),previousOwner:row.payload?.previousOwner?.id??null,
        currentOwner:row.payload?.currentOwner?.id??null,createdAt:row.created_at}));
    }catch(error){console.warn("[ERV Brain] feedback memory read failed:",error.message)}
  }
  const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),7000);
  try{
    const response=await fetch("https://api.groq.com/openai/v1/chat/completions",{
      method:"POST",
      headers:{"Authorization":"Bearer "+process.env.GROQ_API_KEY,"Content-Type":"application/json"},
      body:JSON.stringify({
        model:process.env.GROQ_MODEL||"qwen/qwen3.8-27b",
        messages:[
          {role:"system",content:"You are ERV Brain, the strategic brain for a HaxBall bot. Return one compact JSON object only: focus (ball_control, pass, shoot, defend, press, support, space), risk (low, medium, high), advice (one short Spanish sentence), confidence (0 to 1). Use recent match feedback as tactical memory: repeated turnovers mean the previous approach failed, so change the recommendation and explain a safer alternative. Preserve possession; do not dribble into defenders; shoot only with a genuinely open lane and aim inside the goal mouth; pass only when receiver and lane are clear; defend goal-side; account for momentum and brake early. Focus may guide defensive positioning only when the controller confirms an opponent has possession. Never invent height or unseen actions. You advise the local controller; do not issue raw movement commands."},
          {role:"user",content:"Recent match feedback memory: "+JSON.stringify(recentFeedback)+"\nCurrent HaxBall state: "+JSON.stringify(compact)}
        ],
        temperature:0.1,max_tokens:500,reasoning_effort:"none"
      }),
      signal:controller.signal
    });
    const data=await response.json().catch(()=>({}));
    brainTelemetry.lastProviderStatus=response.status;
    if(!response.ok){brainTelemetry.lastResult="groq_http_"+response.status;console.error("[ERV Brain] Groq returned HTTP",response.status,String(data?.error?.message||"").slice(0,160));return res.status(response.status===429?429:502).json({ok:false,error:"groq_request_failed",detail:String(data?.error?.message||"Provider request failed").slice(0,180)});}
    const message=data?.choices?.[0]?.message||{};
    const raw=String(message.content??"").trim();
    // Qwen can return either strict JSON or ordinary text despite being asked
    // for JSON. Accept both formats so a valid tactical answer is not discarded.
    let parsed=null;
    const candidates=[];
    if(raw){
      candidates.push(raw.replace(/^```(?:json)?\s*/i,"").replace(/\s*```$/,"").trim());
      const first=raw.indexOf("{"),last=raw.lastIndexOf("}");
      if(first>=0&&last>first)candidates.push(raw.slice(first,last+1));
    }
    for(const candidate of candidates){
      try{
        const value=JSON.parse(candidate);
        if(value&&typeof value==="object"&&!Array.isArray(value)){parsed=value;break;}
      }catch(_){}
    }
    const plain=raw.replace(/^```[a-z]*\s*/i,"").replace(/\s*```$/,"")
      .replace(/^\s*(?:analysis|respuesta|json)\s*:\s*/i,"")
      .replace(/\s+/g," ").trim();
    if(!parsed&&plain){
      const text=plain.slice(0,220);
      const lower=text.toLowerCase();
      const focus=/(dispar|shoot|remat|arco|gol)/.test(lower)?"shoot"
        :/(pase|pasar|companer|compañer|teammate)/.test(lower)?"pass"
        :/(defend|defens|cubri|cubrir|porter|goal)/.test(lower)?"defend"
        :/(presion|press|presiona)/.test(lower)?"press"
        :/(espacio|space|desmarq|apoyo|support)/.test(lower)?"support":"ball_control";
      const risk=/(arriesgad|riesgo alto|high risk)/.test(lower)?"high"
        :/(segur|conserv|bajo riesgo|low risk)/.test(lower)?"low":"medium";
      parsed={focus,risk,advice:text,confidence:0.55};
    }
    if(!parsed){
      brainTelemetry.lastResult="empty_model_response";
      console.warn("[ERV Brain] Empty or unusable model response; finish_reason="+String(data?.choices?.[0]?.finish_reason||"unknown"));
      return res.status(502).json({ok:false,error:"empty_model_response"});
    }
    const focuses=["ball_control","pass","shoot","defend","press","support","space"];
    const risks=["low","medium","high"];
    const adviceText=String(parsed.advice||"Mantener la decisión táctica actual.").replace(/\s+/g," ").trim().slice(0,220);
    brainTelemetry.lastResult="success";
    console.log("[ERV Brain] Groq response received; model="+(process.env.GROQ_MODEL||"qwen/qwen3.8-27b")+"; format="+(candidates.length&&parsed.advice?"json_or_text":"normalized"));
    res.json({ok:true,model:process.env.GROQ_MODEL||"qwen/qwen3.8-27b",
      advice:{focus:focuses.includes(parsed.focus)?parsed.focus:"ball_control",
      risk:risks.includes(parsed.risk)?parsed.risk:"medium",
      advice:adviceText||"Mantener la decisión táctica actual.",
      confidence:Math.max(0,Math.min(1,Number(parsed.confidence)||0))}});
  }catch(error){
    brainTelemetry.lastResult=error.name==="AbortError"?"groq_timeout":"brain_unavailable";
    console.error("[ERV Brain] Provider call failed:",brainTelemetry.lastResult);
    res.status(502).json({ok:false,error:error.name==="AbortError"?"groq_timeout":"brain_unavailable"});
  }finally{clearTimeout(timer)}
});

app.get("/health",(_req,res)=>res.json({ok:true,bot:"ERV Bot",database:dbReady?"connected":(pool?"starting":"not_configured"),...client}));
app.get("/api/training/knowledge",async(_req,res)=>{
  if(!dbReady)return res.status(503).json({ok:false,database:"unavailable"});
  try{
    const q=await pool.query(`SELECT COUNT(*) FILTER (WHERE event_type='observation')::int AS observations, COUNT(*) FILTER (WHERE event_type='learn_pass')::int AS passes, COUNT(*) FILTER (WHERE event_type='learn_pass' AND payload->>'completed'='true')::int AS "completedPasses", COUNT(*) FILTER (WHERE event_type='learn_dribble')::int AS dribbles, COUNT(*) FILTER (WHERE event_type='learn_turnover')::int AS turnovers, COUNT(*)::int AS total FROM public.erv_training_events`);
    res.json({ok:true,stats:q.rows[0],total:q.rows[0].total});
  }catch(error){console.error("Training knowledge error:",error.message);res.status(500).json({ok:false,error:"database_error"})}
});

app.get("/api/training/patterns",async(_req,res)=>{
  if(!dbReady)return res.status(503).json({ok:false,database:"unavailable"});
  try{
    const q=await pool.query(`
      SELECT payload->>'pattern' AS pattern,
             MAX(payload->>'description') AS description,
             MAX(payload->>'source') AS source,
             COUNT(*)::int AS samples,
             MAX(created_at) AS last_seen
      FROM public.erv_training_events
      WHERE event_type IN ('learn_pattern','video_pattern_seed')
        AND payload->>'pattern' IS NOT NULL
      GROUP BY payload->>'pattern'
      ORDER BY samples DESC, pattern ASC
      LIMIT 40
    `);
    const total=q.rows.reduce((n,row)=>n+Number(row.samples||0),0);
    res.json({ok:true,totalSamples:total,patterns:q.rows});
  }catch(error){console.error("Training patterns error:",error.message);res.status(500).json({ok:false,error:"database_error"})}
});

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
      values.push(`($${n-2},$${n-1},$${n}::jsonb)`);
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
app.post("/api/join",(_req,res)=>res.status(410).json({ok:false,error:"La conexión se inicia desde el navegador. Abrí el panel y tocá Join room."}));
app.post("/api/stop",(_req,res)=>{client={...client,status:"disconnected",roomConnected:false,role:"disconnected",error:null};res.json({ok:true})});
app.listen(PORT,"0.0.0.0",()=>{
  console.log("ERV Bot browser client listening on "+PORT);
  initDatabase().catch(error=>{dbReady=false;console.error("ERV database init failed:",error.message)});
});
