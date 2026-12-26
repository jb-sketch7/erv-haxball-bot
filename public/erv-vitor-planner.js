/* Adapted from vitorkloy/haxball-bot src/planner.js
 * Original author: Vitor Kloy. Original project: https://github.com/vitorkloy/haxball-bot
 * Licensed under the MIT License; see THIRD_PARTY_LICENSES.md.
 * ERV adaptations: dynamic field bounds, canonical team coordinates, bounded
 * player motion, robust collision guards and browser-global API.
 */
(function(root){
 'use strict';
 const PHYS={accel:.1,kickAccel:.07,pDamp:.96,bDamp:.99,kickStrength:.07,kickReach:4,pInv:.5,bInv:1,bCoef:.25};
 const DIRS=[[0,0],[1,0],[1,1],[0,1],[-1,1],[-1,0],[-1,-1],[0,-1],[1,-1]];
 const W={progress:1.18,glue:2.8,front:7.5,loose:5.2,race:2.0,pressure:.72,safeDist:44,wall:2.1,shot:560,keep:5.5,reverse:9,plyA:5,plyB:9,holdMs:50,lateral:.55};
 const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
 const dist=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
 const unit=(x,y)=>{const l=Math.hypot(x,y)||1;return{x:x/l,y:y/l}};
 function clone(s){return{me:{...s.me},ball:{...s.ball},opps:s.opps.map(o=>({...o})),kicked:false}}
 function collide(p,b){
  const ex=b.x-p.x,ey=b.y-p.y,d=Math.hypot(ex,ey),rs=p.r+b.r;
  if(d>=rs||d<1e-8)return;
  const nx=ex/d,ny=ey/d,inv=PHYS.pInv+PHYS.bInv,overlap=rs-d;
  p.x-=nx*overlap*PHYS.pInv/inv;p.y-=ny*overlap*PHYS.pInv/inv;
  b.x+=nx*overlap*PHYS.bInv/inv;b.y+=ny*overlap*PHYS.bInv/inv;
  const vn=(b.vx-p.vx)*nx+(b.vy-p.vy)*ny;
  if(vn<0){const j=-(1+PHYS.bCoef)*vn/inv;b.vx+=nx*j*PHYS.bInv;b.vy+=ny*j*PHYS.bInv;p.vx-=nx*j*PHYS.pInv;p.vy-=ny*j*PHYS.pInv}
 }
 function capVelocity(p,max){const v=Math.hypot(p.vx,p.vy);if(v>max){p.vx*=max/v;p.vy*=max/v}}
 function step(s,dx,dy,kickHeld,g){
  const me=s.me,b=s.ball,l=Math.hypot(dx,dy)||1,acc=kickHeld?PHYS.kickAccel:PHYS.accel;
  if(dx||dy){me.vx+=(dx/l)*acc;me.vy+=(dy/l)*acc}
  for(const o of s.opps){
   const ex=b.x-o.x,ey=b.y-o.y,el=Math.hypot(ex,ey)||1;
   o.vx+=(ex/el)*PHYS.accel;o.vy+=(ey/el)*PHYS.accel;
   o.x+=o.vx;o.y+=o.vy;o.vx*=PHYS.pDamp;o.vy*=PHYS.pDamp;
   capVelocity(o,2.5);
   o.x=clamp(o.x,-g.goalX+o.r,g.goalX-o.r);o.y=clamp(o.y,-g.fieldY+o.r,g.fieldY-o.r);
  }
  me.x+=me.vx;me.y+=me.vy;me.vx*=PHYS.pDamp;me.vy*=PHYS.pDamp;capVelocity(me,2.5);
  me.x=clamp(me.x,-g.goalX+me.r,g.goalX-me.r);me.y=clamp(me.y,-g.fieldY+me.r,g.fieldY-me.r);
  b.x+=b.vx;b.y+=b.vy;b.vx*=PHYS.bDamp;b.vy*=PHYS.bDamp;
  if(b.y>g.fieldY-b.r){b.y=g.fieldY-b.r;b.vy=-Math.abs(b.vy)*.5}
  else if(b.y< -g.fieldY+b.r){b.y=-g.fieldY+b.r;b.vy=Math.abs(b.vy)*.5}
  if(Math.abs(b.x)>g.goalX-b.r&&Math.abs(b.y)>g.postY){
   b.x=Math.sign(b.x)*(g.goalX-b.r);b.vx=-Math.sign(b.x)*Math.abs(b.vx)*.5;
  }
  collide(me,b);for(const o of s.opps)collide(o,b);
  if(kickHeld&&!s.kicked){
   const ex=b.x-me.x,ey=b.y-me.y,d=Math.hypot(ex,ey);
   if(d>1e-8&&d-me.r-b.r<PHYS.kickReach){
    b.vx+=(ex/d)*PHYS.kickStrength;b.vy+=(ey/d)*PHYS.kickStrength;s.kicked=true;
   }
  }
 }
 function shotValue(ball,opps,g){
  if(ball.vx<=.5)return 0;
  let{x,y,vx,vy}=ball;
  for(let t=1;t<160;t++){
   x+=vx;y+=vy;vx*=PHYS.bDamp;vy*=PHYS.bDamp;
   if(Math.abs(y)>g.fieldY-ball.r){vy=-vy*.5;y=Math.sign(y)*(g.fieldY-ball.r)}
   for(const o of opps){
    const accelTicks=Math.max(0,t-12);
    const reach=Math.min(2.5*accelTicks,Math.max(0,2.5*(t-12)))+o.r+ball.r+5;
    const predictedX=o.x+o.vx*Math.min(t,18);
    const predictedY=o.y+o.vy*Math.min(t,18);
    if(Math.hypot(x-predictedX,y-predictedY)<reach*.78)return 0;
   }
   if(x>=g.goalX)return Math.abs(y)<g.postY-4?1-t/400:0;
   if(Math.hypot(vx,vy)<.3)return 0;
  }
  return 0;
 }
 function evaluate(s,g,start){
  const me=s.me,b=s.ball,reach=me.r+b.r,dMe=dist(b,me);let v=0;
  v+=W.progress*(b.x-start.ball.x);
  v-=W.glue*Math.max(0,dMe-reach-2);
  v+=W.front*clamp((b.x-me.x)/reach,-1,1);
  v-=W.loose*Math.hypot(b.vx-me.vx,b.vy-me.vy);
  for(const o of s.opps){
   const dO=dist(b,o);
   v-=W.race*Math.max(0,dMe-dO+12);
   v-=W.pressure*Math.max(0,W.safeDist-(dO-o.r-b.r));
   if(o.x>b.x-5&&o.x-b.x<120)v+=W.lateral*Math.min(45,Math.abs(b.y-o.y));
  }
  v-=W.wall*Math.max(0,Math.abs(b.y)-(g.fieldY-25));
  return v;
 }
 function plan(state,g,prev){
  // 9 x 9 x 9 = 729 complete movement sequences per candidate first action.
  // Evaluate the first kick option separately, yielding up to 1,458 plans.
  const root=clone(state);let best=null,examined=0;
  const goalValue=s=>{
   const goalGap=Math.hypot(g.goalX-s.ball.x,s.ball.y);
   const control=Math.hypot(s.ball.x-s.me.x,s.ball.y-s.me.y);
   const progress=s.ball.x-root.ball.x;
   const shot=shotValue(s.ball,s.opps,g);
   const goalThreat=clamp((s.ball.x-(g.goalX-190))/190,0,1);
   const centrality=1-clamp(Math.abs(s.ball.y)/(g.postY+48),0,1);
   return evaluate(s,g,root)+Math.max(0,root.ball.x<g.goalX?g.goalX-goalGap:0)*0.42
    +progress*0.62-Math.max(0,control-(s.me.r+s.ball.r+5))*2.6
    +W.shot*shot+goalThreat*centrality*22;
  };
  for(const kick of [false,true])for(const [dx,dy] of DIRS){
   const first=clone(root);
   for(let t=0;t<4;t++)step(first,dx,dy,kick,g);
   if(kick&&!first.kicked)continue;
   let firstBest=-Infinity;
   for(const [ex,ey] of DIRS){
    const second=clone(first);
    for(let t=0;t<4;t++)step(second,ex,ey,false,g);
    for(const [fx,fy] of DIRS){
     const third=clone(second);
     for(let t=0;t<4;t++)step(third,fx,fy,false,g);
     examined++;
     let val=goalValue(third);
     // Reward a clear forward lane and penalize ending in a dead corner.
     const forwardLane=third.ball.x-root.ball.x;
     val+=Math.min(100,Math.max(-80,forwardLane))*0.22;
     const wallMargin=g.fieldY-Math.abs(third.ball.y);
     if(wallMargin<22)val-=((22-wallMargin)*2.4);
     if(val>firstBest)firstBest=val;
    }
   }
   let val=firstBest;
   if(dx!==prev.x||dy!==prev.y)val-=W.keep;
   if((prev.x&&dx===-prev.x)||(prev.y&&dy===-prev.y))val-=W.reverse;
   if(!best||val>best.score)best={dirX:dx,dirY:dy,kick,score:val,shot:shotValue(first.ball,root.opps,g),examined};
  }
  if(best)best.examined=examined;
  return best;
 }
 function decide(input){
  const attack=input.team===1?1:-1,b=input.ball,m=input.mine,bv=input.ballVelocity||{x:0,y:0},mv=input.mineVelocity||{x:0,y:0},bounds=input.fieldBounds||{};
  const goalX=clamp(Number(bounds.halfX)||420,180,1400),fieldY=clamp(Number(bounds.halfY)||187,90,700),postY=clamp(Number(bounds.goalHalf)||43,18,120);
  const canon=p=>({x:p.x*attack,y:p.y});
  const vel=v=>({x:(Number(v.x)||0)/60*attack,y:(Number(v.y)||0)/60});
  const me0=canon(m),ball0=canon(b),meV=vel(mv),ballV=vel(bv);
  const mine={x:me0.x,y:me0.y,vx:meV.x,vy:meV.y,r:15};
  const ballState={x:ball0.x,y:ball0.y,vx:ballV.x,vy:ballV.y,r:10};
  const opps=(input.players||[]).filter(p=>p&&p.pos&&p.team!==(input.team)&&p.team!==0&&p.id!==input.selfId)
   .map(p=>{const q=canon(p.pos),v=vel(p.velocity||{});return{x:q.x,y:q.y,vx:v.x,vy:v.y,r:15}})
   .sort((a,b)=>dist(a,mine)-dist(b,mine)).slice(0,3);
  if(!Number.isFinite(mine.x)||!Number.isFinite(ballState.x))return null;
  const previous=input.previousDirection||{x:0,y:0};
  const action=plan({me:mine,ball:ballState,opps}, {goalX:goalX-8,fieldY:fieldY-12,postY:postY-6},previous);
  if(!action)return null;
  return{dirX:action.dirX*attack,dirY:action.dirY,kick:action.kick,score:action.score,shot:action.shot,examined:action.examined||0};
 }
 root.ERVVitorPlanner={decide,license:"MIT",source:"vitorkloy/haxball-bot"};
})(typeof window!=="undefined"?window:globalThis);
