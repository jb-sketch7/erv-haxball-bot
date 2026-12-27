#!/usr/bin/env python3
"""Reconstruct a K.I.K.O. HBR2 replay into HaxBallGym observation/action pairs."""
from __future__ import annotations
import argparse, base64, hashlib, json, os, tempfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from haxballgym import BLUE, RED, DiscreteAction, SharedObs, TransitionEngine
from haxballgym.replays import KICK, decode_container, input_mask_to_bins, parse_replay

FLAG_BITS=((1,"ball"),(2,"red"),(4,"blue"),(8,"redKO"),(16,"blueKO"),(32,"wall"),(64,"kick"),(128,"score"))
def flag_names(value):
    value=int(value)&255
    return [name for bit,name in FLAG_BITS if value&bit]

def stadium_hbs(stadium, physics):
    if not isinstance(stadium,dict) or "vertexes" not in stadium:
        raise ValueError("Replay does not contain custom futsal geometry")
    h={"name":stadium.get("name") or "KIKO Replay Futsal","width":float(stadium.get("width",420)),
       "height":float(stadium.get("height",200)),"spawnDistance":200,
       "vertexes":[{"x":float(v["x"]),"y":float(v["y"])} for v in stadium.get("vertexes",[])],
       "segments":[],"planes":[],"goals":[],"discs":[],
       "playerPhysics":{"radius":15,"invMass":0.5,"damping":0.96,"bCoef":0.5,"acceleration":0.1,
                        "kickingAcceleration":0.07,"kickingDamping":0.96,"kickStrength":5.0,"kickback":0.0},
       "ballPhysics":{"radius":5.0,"invMass":1.0,"damping":0.99,"bCoef":0.5},
       "redSpawnPoints":[[float(p["x"]),float(p["y"])] for p in stadium.get("red_spawns",[])],
       "blueSpawnPoints":[[float(p["x"]),float(p["y"])] for p in stadium.get("blue_spawns",[])]}
    for seg in stadium.get("segments",[]):
        item={"v0":int(seg["v0"]),"v1":int(seg["v1"]),"bCoef":float(seg.get("bcoef",1)),
              "cGroup":flag_names(seg.get("cgroup",32)),"cMask":flag_names(seg.get("cmask",63))}
        if "curve" in seg:item["curve"]=float(seg["curve"])
        if "bias" in seg:item["bias"]=float(seg["bias"])
        h["segments"].append(item)
    for p in stadium.get("planes",[]):
        h["planes"].append({"normal":[float(p["normal_x"]),float(p["normal_y"])],"dist":float(p["dist"]),
            "bCoef":float(p.get("bcoef",1)),"cGroup":flag_names(p.get("cgroup",32)),
            "cMask":flag_names(p.get("cmask",63))})
    for g in stadium.get("goals",[]):
        h["goals"].append({"p0":[float(g["x0"]),float(g["y0"])],"p1":[float(g["x1"]),float(g["y1"])],
                           "team":"red" if int(g.get("team",0))==1 else "blue"})
    for d in stadium.get("discs",[]):
        h["discs"].append({"pos":[float(d["x"]),float(d["y"])],"radius":float(d.get("radius",5.4)),
            "invMass":float(d.get("inv_mass",0)),"damping":float(d.get("damping",0.99)),
            "bCoef":float(d.get("bcoef",0.5)),"cGroup":flag_names(d.get("cgroup",63)),
            "cMask":flag_names(d.get("cmask",63))})
    if physics:
        b=physics[0]
        h["ballPhysics"]={"radius":float(b.get("radius",5)),"invMass":float(b.get("inv_mass",1)),
                          "damping":float(b.get("damping",0.99)),"bCoef":float(b.get("bcoef",0.5))}
        pd=[d for d in physics[1:] if d.get("radius",0)>=10]
        if pd:
            p=pd[0]
            h["playerPhysics"].update({"radius":float(p.get("radius",15)),"invMass":float(p.get("inv_mass",0.5)),
                "damping":float(p.get("damping",0.96)),"bCoef":float(p.get("bcoef",0.5))})
    return h

def read_replay(path):
    raw=path.read_bytes()
    if raw[:4]!=b"HBR2":raw=base64.b64decode(raw)
    digest=hashlib.sha256(raw).hexdigest()
    if digest!="fa2839350c45197d1114e90ece56b82db5ab1c3fd2ef96415fae64bd9481eff4":
        raise ValueError(f"Replay archive checksum mismatch: {digest}")
    body,version,frames=decode_container(raw)
    if version!=3:raise ValueError(f"Unsupported HBR2 version {version}")
    parsed=parse_replay(body)
    return parsed["room"],frames,parsed["inputs"]

def build_dataset(replay_path,output_path,target_session):
    room,frames,inputs=read_replay(replay_path)
    physics=room.get("physics")
    if not room.get("in_progress") or not physics:
        raise RuntimeError("Replay lacks its initial physics snapshot; refusing to train from guessed states")
    players=[p for p in room.get("players",[]) if int(p.get("team",0)) in (1,2) and int(p.get("disc_index",-1))>=0]
    by_session={int(p["session"]):p for p in players}
    counts=Counter(int(pid) for _,pid,_ in inputs)
    if target_session not in by_session:
        named=[p for p in players if "kiko" in str(p.get("name","")).lower()]
        if named:target_session=int(named[0]["session"])
        else:
            active=[p for p in players if int(p["session"]) in counts]
            if not active:raise RuntimeError("No active replay players have recorded input")
            target_session=int(max(active,key=lambda p:counts[int(p["session"])] )["session"])
    target=by_session[target_session]
    selected={}
    for team in (1,2):
        team_players=sorted([p for p in players if int(p["team"])==team],key=lambda p:int(p["disc_index"]))
        if len(team_players)>4:
            if target_session in {int(p["session"]) for p in team_players}:
                keep=[p for p in team_players if int(p["session"])==target_session]
                team_players=keep+[p for p in team_players if int(p["session"])!=target_session][:3]
            else:team_players=team_players[:4]
        if not team_players:raise RuntimeError(f"No active players on replay team {team}")
        selected[team]=team_players
    hbs=stadium_hbs(room.get("stadium",{}),physics)
    with tempfile.NamedTemporaryFile("w",suffix=".hbs",encoding="utf-8",delete=False) as f:
        json.dump(hbs,f,separators=(",",":"));stadium_path=f.name
    reds,blues=selected[1],selected[2]
    engine=TransitionEngine(1,len(reds),len(blues),step_limit=frames+1000,tick_skip=1,stadium=stadium_path)
    physics_map_used=hbs.get("name","replay-custom-futsal")
    if len(engine._walls)==0:
        print("Replay custom map has no decoded ball-colliding wall segments; using bundled futsal-classic for state reconstruction.")
        engine=TransitionEngine(1,len(reds),len(blues),step_limit=frames+1000,tick_skip=1,stadium="futsal-classic")
        physics_map_used="futsal-classic (custom-map collision fallback)"
    if len(engine._walls)==0:
        raise RuntimeError("Futsal physics engine did not expose collision walls")
    engine.reset()
    engine.set_kick_rate_limit(int(room.get("kick_rate_min",2)),int(room.get("kick_rate_cost",0)),int(room.get("kick_rate_cap",1)))
    red_slots=np.flatnonzero(engine._teams[0]==RED);blue_slots=np.flatnonzero(engine._teams[0]==BLUE)
    slots={}
    for p,slot in zip(reds,red_slots):slots[int(p["session"])]=int(slot)
    for p,slot in zip(blues,blue_slots):slots[int(p["session"])]=int(slot)
    if target_session not in slots:raise RuntimeError("K.I.K.O. was not included in active replay slots")
    ball=physics[0]
    bp=np.asarray([[float(ball["x"]),-float(ball["y"])]],dtype=np.float64)
    bv=np.asarray([[float(ball["vx"]),-float(ball["vy"])]],dtype=np.float64)
    pp=np.zeros((1,engine.n_players,2),dtype=np.float64);pv=np.zeros_like(pp)
    for session,slot in slots.items():
        d=physics[int(by_session[session]["disc_index"])]
        pp[0,slot]=[float(d["x"]),-float(d["y"])]
        pv[0,slot]=[float(d["vx"]),-float(d["vy"])]
    state=engine.set_state(bp,bv,pp,pv)
    obs_builder=SharedObs(k_team=3,k_opp=3,pos_coef="auto");obs_builder.reset(state)
    parser=DiscreteAction(kick_values=3)
    events=sorted((int(fr),int(pid),int(mask)&31) for fr,pid,mask in inputs)
    current=defaultdict(int);kick_age=defaultdict(int);cursor=0
    target_slot=slots[target_session];target_team=int(target["team"])
    observations=[];actions=[]
    window_obs=None;window_dx=0;window_dy=0;window_kick=False;window_rfs=False
    rfs_threshold=max(2,int(room.get("kick_rate_min",2)))
    for frame in range(frames):
        while cursor<len(events) and events[cursor][0]<=frame:
            _,pid,new=events[cursor];old=current[pid]
            if (new&KICK) and not(old&KICK):kick_age[pid]=0
            elif not(new&KICK):kick_age[pid]=0
            current[pid]=new;cursor+=1
        for pid,mask in list(current.items()):
            if mask&KICK:kick_age[pid]+=1
        if frame%8==0:
            window_obs=obs_builder.build_obs(state)[0,target_slot].astype(np.float32,copy=True)
            window_dx=0;window_dy=0;window_kick=False;window_rfs=False
        target_mask=current[target_session]
        tdx,tdy,tkick=input_mask_to_bins(target_mask)
        window_dx+=tdx-1;window_dy+=tdy-1
        if target_mask&KICK:
            window_kick=True
            if kick_age[target_session]>=rfs_threshold:window_rfs=True
        bins=np.zeros((1,engine.n_players,3),dtype=np.int64);bins[...,0:2]=1
        for session,slot in slots.items():
            mask=current[session];dx,dy,kick=input_mask_to_bins(mask)
            if int(by_session[session]["team"])==2:dx=2-dx
            if mask&KICK:kick=2 if kick_age[session]>=rfs_threshold else 1
            bins[0,slot]=[dx,dy,kick]
        if frame%8==7 or frame==frames-1:
            dx=int(np.sign(window_dx))+1;dy=int(np.sign(window_dy))+1
            if target_team==2:dx=2-dx
            kick=2 if window_rfs else (1 if window_kick else 0)
            observations.append(window_obs);actions.append([dx,dy,kick])
        engine_actions=parser.parse_actions(bins)
        engine_actions[...,0]*=np.where(engine._teams==RED,1,-1)
        state=engine.step(engine_actions)
    if len(observations)<128:raise RuntimeError(f"Only reconstructed {len(observations)} replay samples")
    obs_array=np.asarray(observations,dtype=np.float32);act_array=np.asarray(actions,dtype=np.int64)
    output_path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output_path,observations=obs_array,actions=act_array)
    print(json.dumps({"replay_frames":frames,"input_events":len(inputs),"player":target.get("name"),
        "session":target_session,"team":target_team,"red_players":len(reds),"blue_players":len(blues),
        "replay_stadium":hbs.get("name"),"physics_map_used":physics_map_used,"samples":len(obs_array),
        "kick_mode_counts":np.bincount(act_array[:,2],minlength=3).tolist(),"output":str(output_path)},indent=2))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",required=True,type=Path)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--player-session",type=int,default=int(os.getenv("ERV_REPLAY_PLAYER_ID","65000")))
    a=ap.parse_args()
    build_dataset(a.input,a.output,a.player_session)

if __name__=="__main__":main()
