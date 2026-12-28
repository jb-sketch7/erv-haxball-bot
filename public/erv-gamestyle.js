(function(root){
 "use strict";
 const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
 const STYLES=["adaptive","balanced","aggressive","technical","playmaker","defensive"];
 function resolve(requested,ctx){
  if(STYLES.includes(requested)&&requested!=="adaptive")return requested;
  const owner=ctx.owner,team=ctx.team;
  if(owner&&owner.team!==team){
   const threat=Boolean(ctx.opponentShotThreat)||Math.abs(ctx.ball?.x||0)>180;
   return threat?"defensive":"aggressive";
  }
  if(owner&&owner.team===team&&String(owner.id)===String(ctx.selfId)){
   return (ctx.pressure||0)<92?"technical":"playmaker";
  }
  if(owner&&owner.team===team)return "playmaker";
  return "aggressive";
 }
 function apply(decision,ctx,requested){
  if(!decision||!decision.target)return decision;
  const style=resolve(requested||"adaptive",ctx||{});
  const out={...decision,target:{...decision.target},gameStyle:style};
  const team=ctx.team,attack=team===1?1:-1;
  const mine=ctx.mine||{x:0,y:0},ball=ctx.ball||{x:0,y:0};
  const owner=decision.owner;
  const toward=(target,point,amount)=>({x:target.x+(point.x-target.x)*amount,y:target.y+(point.y-target.y)*amount});
  if(style==="aggressive"&&owner&&owner.team!==team&&!["goal-cover"].includes(out.role)){
   const carrier=owner.future||owner.pos||ball;
   out.target=toward(out.target,{x:carrier.x-attack*12,y:carrier.y},0.12);
  }else if(style==="defensive"&&owner&&owner.team!==team&&!["goal-cover"].includes(out.role)){
   const bounds=ctx.fieldBounds||{halfX:420};
   const ownGoal={x:-attack*bounds.halfX,y:0};
   out.target=toward(out.target,ownGoal,0.08);
  }else if(style==="playmaker"&&owner&&owner.team===team&&String(owner.id)!==String(ctx.selfId)&&out.role==="support-run"){
   const side=(mine.y>=0?1:-1);
   out.target.y=clamp(out.target.y+side*16,-(ctx.fieldBounds?.halfY||187)+18,(ctx.fieldBounds?.halfY||187)-18);
  }else if(style==="technical"&&owner&&owner.team===team&&String(owner.id)===String(ctx.selfId)
    &&["dribbling","self-pass","wall-self-pass","feint-fake","feint-exit"].includes(out.role)){
   const opponents=Array.isArray(ctx.players)?ctx.players.filter(p=>p.team!==team):[];
   const nearest=opponents.sort((a,b)=>Math.hypot(a.pos.x-mine.x,a.pos.y-mine.y)-Math.hypot(b.pos.x-mine.x,b.pos.y-mine.y))[0];
   if(nearest){
    const side=Math.sign((mine.y-nearest.pos.y)||1);
    out.target.y=clamp(out.target.y+side*10,-(ctx.fieldBounds?.halfY||187)+18,(ctx.fieldBounds?.halfY||187)-18);
   }
  }
  return out;
 }
 const api={STYLES,resolve,apply};
 if(typeof module!=="undefined"&&module.exports)module.exports=api;
 root.ERVGameStyle=api;
})(typeof window!=="undefined"?window:globalThis);
