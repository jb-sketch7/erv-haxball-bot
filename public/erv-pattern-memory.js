(function(root){
  "use strict";
  const KEY="erv_pattern_memory_v1";
  const COOLDOWN=6500;
  function load(){
    try{return JSON.parse(localStorage.getItem(KEY)||"{}")}catch(_){return{}}
  }
  const VIDEO_REVIEW_SEEDS=[
    {pattern:"keep_team_width",description:"Keep useful width instead of clustering around the ball.",confidence:"provisional"},
    {pattern:"offer_diagonal_support",description:"Create a forward diagonal passing option for the ball carrier.",confidence:"provisional"},
    {pattern:"protect_goal_side",description:"Stay between the opponent and the own goal before attempting a challenge.",confidence:"provisional"},
    {pattern:"press_cover_balance",description:"Let the closest defender pressure while teammates protect central space.",confidence:"provisional"},
    {pattern:"carry_into_space",description:"Carry or dribble into open space instead of directly into pressure.",confidence:"provisional"},
    {pattern:"choose_safe_release",description:"When trapped in the own half, release toward a safe lane or teammate.",confidence:"provisional"}
  ];
  function create(emit){
    const memory=load();
    const lastSent=new Map();
    let videoSeedsSent=false;
    function seedVideoReview(){
      if(videoSeedsSent)return;
      videoSeedsSent=true;
      for(const seed of VIDEO_REVIEW_SEEDS){
        if(typeof emit==="function")emit({t:Date.now(),kind:"video_pattern_seed",source:"uploaded-video-visual-review",...seed});
      }
    }
    function distance(a,b){return Math.hypot(a.x-b.x,a.y-b.y)}
    function observe(c){
      if(!c||!Array.isArray(c.players)||!c.mine||!c.ball||!c.decision)return [];
      const now=Number(c.now)||Date.now(),team=Number(c.team),attack=team===1?1:-1;
      const mates=c.players.filter(p=>p&&p.pos&&p.team===team&&String(p.id)!==String(c.selfId));
      const foes=c.players.filter(p=>p&&p.pos&&p.team!==team);
      const owner=c.decision.owner;
      const mine=c.mine,ball=c.ball;
      const ahead=mates.filter(p=>(p.pos.x-ball.x)*attack>35);
      const behind=mates.filter(p=>(p.pos.x-ball.x)*attack< -35);
      const nearestMate=mates.reduce((v,p)=>Math.min(v,distance(p.pos,ball)),Infinity);
      const nearestFoe=foes.reduce((v,p)=>Math.min(v,distance(p.pos,ball)),Infinity);
      const nearestFoeToMe=foes.reduce((v,p)=>Math.min(v,distance(p.pos,mine)),Infinity);
      const width=mates.length?Math.max(...mates.map(p=>p.pos.y))-Math.min(...mates.map(p=>p.pos.y)):0;
      const tags=[];
      if(owner&&owner.team===team&&String(owner.id)!==String(c.selfId)&&ahead.length>0)
        tags.push("diagonal_support_for_carrier");
      if(owner&&owner.team===team&&nearestFoe<105&&width<150)
        tags.push("spread_when_team_is_compact");
      if(owner&&owner.team===team&&ahead.length>0&&nearestFoe>95)
        tags.push("advance_with_forward_options");
      if(owner&&owner.team!==team&&nearestFoeToMe<145)
        tags.push("press_near_ball_carrier");
      if(owner&&owner.team!==team&&nearestFoeToMe>=145)
        tags.push("recover_goal_side_before_pressing");
      if(!owner&&nearestMate<nearestFoe)
        tags.push("claim_loose_ball_when_arrival_is_better");
      if(c.decision.role==="shooting")
        tags.push("shoot_when_lane_is_selected");
      if(["passing","bank-passing","danger-pass"].includes(c.decision.role))
        tags.push("release_ball_to_teammate_or_safe_space");
      if(["dribbling","feinting","lookahead-touch","lookahead-dribble"].includes(c.decision.role))
        tags.push("carry_into_space_not_into_pressure");
      if(!tags.length)return [];
      const emitted=[];
      for(const tag of tags){
        if(now-(lastSent.get(tag)||0)<COOLDOWN)continue;
        lastSent.set(tag,now);
        const old=memory[tag]||{count:0,roles:{}};
        old.count=(Number(old.count)||0)+1;
        old.lastSeen=now;
        old.roles=old.roles||{};
        const role=String(c.decision.role||"unknown");
        old.roles[role]=(Number(old.roles[role])||0)+1;
        memory[tag]=old;
        const item={
          t:now,kind:"learn_pattern",source:"live-match",
          pattern:tag,role,
          context:{
            teamSize:mates.length+1,opponentCount:foes.length,
            nearestOpponentToBall:Number.isFinite(nearestFoe)?Math.round(nearestFoe):null,
            nearestOpponentToBot:Number.isFinite(nearestFoeToMe)?Math.round(nearestFoeToMe):null,
            teammatesAhead:ahead.length,teammatesBehind:behind.length,
            teamWidth:Math.round(width),ballX:Math.round(ball.x),ballY:Math.round(ball.y)
          }
        };
        emitted.push(item);
        if(typeof emit==="function")emit(item);
      }
      try{localStorage.setItem(KEY,JSON.stringify(memory))}catch(_){}
      return emitted;
    }
    function summary(){
      return Object.entries(memory).map(([pattern,v])=>({pattern,count:Number(v.count)||0,lastSeen:Number(v.lastSeen)||0}))
        .sort((a,b)=>b.count-a.count);
    }
    function count(){return Object.values(memory).reduce((n,v)=>n+(Number(v.count)||0),0)}
    return {observe,summary,count,seedVideoReview};
  }
  root.ERVPatternMemory={create};
})(typeof window!=="undefined"?window:globalThis);
