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
    {pattern:"choose_safe_release",description:"When trapped in the own half, release toward a safe lane or teammate.",confidence:"provisional"},
    {pattern:"third_player_run",description:"A third teammate attacks the next open lane while the carrier and receiver occupy defenders.",confidence:"provisional"},
    {pattern:"overload_then_switch",description:"Attract pressure on one side, then switch toward a teammate in the opposite channel.",confidence:"provisional"},
    {pattern:"overlap_outside",description:"A support player runs outside the carrier to create a second passing lane.",confidence:"provisional"},
    {pattern:"cutback_option",description:"A trailing teammate arrives centrally for a cutback instead of crowding the goal mouth.",confidence:"provisional"},
    {pattern:"far_post_arrival",description:"A free runner attacks the far post as the ball advances down the opposite channel.",confidence:"provisional"},
    {pattern:"give_and_go_shape",description:"After a forward pass, the passer moves into a new lane for a possible return pass.",confidence:"provisional"},
    {pattern:"staggered_support",description:"Keep support players at different depths so the carrier has short and long options.",confidence:"provisional"},
    {pattern:"switch_after_pressure",description:"Avoid forcing a crowded central pass; recycle or switch to the open side.",confidence:"provisional"},
    {pattern:"one_touch_release",description:"When pressure arrives quickly, move the ball on early instead of taking extra touches.",confidence:"provisional"},
    {pattern:"third_man_combination",description:"Use a third teammate as the next receiver after the first pass draws a defender.",confidence:"provisional"},
    {pattern:"decoy_run",description:"One player pulls a marker away to open a lane for another teammate.",confidence:"provisional"},
    {pattern:"weak_side_switch",description:"Move the ball away from a crowded side toward the unoccupied channel.",confidence:"provisional"},
    {pattern:"wall_rebound_run",description:"Anticipate a wall rebound and arrive at the landing point rather than chasing the first contact.",confidence:"provisional"},
    {pattern:"near_post_run",description:"A runner attacks the near-post lane while another teammate stays available centrally.",confidence:"provisional"},
    {pattern:"rebound_follow_up",description:"A second attacker follows the shot for a possible rebound while preserving spacing.",confidence:"provisional"},
    {pattern:"counterpress_after_loss",description:"The closest player pressures immediately after a turnover while teammates close nearby passing lanes.",confidence:"provisional"},
    {pattern:"cover_shadow_lane",description:"Approach the carrier while screening the most dangerous forward passing lane.",confidence:"provisional"},
    {pattern:"keeper_draw_then_release",description:"Draw the goalkeeper or last defender toward the carrier, then release to the free teammate.",confidence:"provisional"},
    {pattern:"staggered_counter_attack",description:"Advance in separate lanes and depths instead of sending every teammate toward the ball.",confidence:"provisional"},
    {pattern:"pass_then_reposition",description:"After releasing the ball, move into a fresh passing lane instead of standing still.",confidence:"provisional"},
    {pattern:"protect_central_corridor",description:"Keep one teammate screening the central route while another contests the ball.",confidence:"provisional"}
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
      if(owner&&owner.team===team&&mates.length>=2){
        const upper=mates.filter(p=>p.pos.y<ball.y-35).length;
        const lower=mates.filter(p=>p.pos.y>ball.y+35).length;
        if(upper>=1&&lower>=1)tags.push("third_player_run");
        if(width>150&&nearestFoe<115)tags.push("overload_then_switch");
        if(ahead.length>=2)tags.push("staggered_support");
        if(mates.some(p=>(p.pos.x-ball.x)*attack>65&&Math.abs(p.pos.y-ball.y)>65))
          tags.push("overlap_outside");
        if(mates.some(p=>(p.pos.x-ball.x)*attack< -30&&Math.abs(p.pos.y)<95))
          tags.push("cutback_option");
        if(mates.some(p=>(p.pos.x-ball.x)*attack>90&&Math.abs(p.pos.y-ball.y)>75))
          tags.push("far_post_arrival");
      }
      if(owner&&owner.team===team&&nearestFoe<92&&width>135)
        tags.push("switch_after_pressure");
      if(owner&&owner.team===team&&ahead.length>0&&behind.length>0)
        tags.push("give_and_go_shape");
      if(owner&&owner.team===team&&nearestFoe<82&&ahead.length>0)
        tags.push("one_touch_release");
      if(owner&&owner.team===team&&mates.length>=2&&ahead.length>=1&&behind.length>=1)
        tags.push("third_man_combination");
      if(owner&&owner.team===team&&mates.length>=2&&width>170&&nearestFoe<125)
        tags.push("weak_side_switch");
      if(owner&&owner.team===team&&mates.some(p=>Math.abs(p.pos.y-ball.y)>90))
        tags.push("decoy_run");
      if(owner&&owner.team===team&&mates.some(p=>(p.pos.x-ball.x)*attack>35&&dist(p.pos,ball)>95))
        tags.push("pass_then_reposition");
      if(owner&&owner.team===team&&dist(ball,{x:attack*410,y:0})<290&&mates.some(p=>Math.abs(p.pos.y)<85))
        tags.push("keeper_draw_then_release");
      if(owner&&owner.team!==team&&nearestFoeToMe<145)
        tags.push("counterpress_after_loss");
      if(owner&&owner.team!==team&&nearestFoeToMe>=145)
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
