(function(root) {
  "use strict";

  // Tactical planner v2: multi-horizon prediction + candidate evaluation.
  // This is a decision/search engine, not a claim of a newly trained neural net.
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const unit = (x, y) => {
    const n = Math.hypot(x, y);
    return n > 0.001 ? { x: x / n, y: y / n } : { x: 0, y: 0 };
  };
  const dot = (a, b) => a.x * b.x + a.y * b.y;
  const lerp = (a, b, t) => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });
  const safeVelocity = v => ({
    x: clamp(Number(v && v.x) || 0, -650, 650),
    y: clamp(Number(v && v.y) || 0, -650, 650)
  });

  // Keep each bot's support lane stable across ticks. ETA estimates fluctuate
  // around collisions; without slot memory teammates swap lanes and bunch up.
  const supportSlotMemory = new Map();
  const possessionMemory = new Map();
  const feintSequenceMemory = new Map();
  const PLAYER_ACCEL = 0.1;
  const PLAYER_DAMPING = 0.96;
  const PLAYER_MAX_SPEED = PLAYER_ACCEL * PLAYER_DAMPING / (1 - PLAYER_DAMPING);
  const TICKS_PER_SECOND = 60;
  let activeBounds = { halfX: 420, halfY: 187, goalHalf: 43 };
  const boundX = (v, margin = 10) => clamp(v, -activeBounds.halfX + margin, activeBounds.halfX - margin);
  const boundY = (v, margin = 10) => clamp(v, -activeBounds.halfY + margin, activeBounds.halfY - margin);
  function normalizeBounds(raw) {
    if (!raw || !Number.isFinite(raw.halfX) || !Number.isFinite(raw.halfY)) return { halfX: 420, halfY: 187, goalHalf: 43 };
    return {
      halfX: clamp(Math.abs(raw.halfX), 150, 1400),
      halfY: clamp(Math.abs(raw.halfY), 75, 700),
      goalHalf: clamp(Number(raw.goalHalf) || 43, 18, 120)
    };
  }

  function playerDistanceCovered(ticks, initialSpeed = 0) {
    const n = Math.max(0, ticks);
    return PLAYER_MAX_SPEED * n
      - (PLAYER_MAX_SPEED - clamp(initialSpeed, 0, PLAYER_MAX_SPEED))
      * PLAYER_DAMPING / (1 - PLAYER_DAMPING)
      * (1 - Math.pow(PLAYER_DAMPING, n));
  }

  function predictPlayer(player, seconds) {
    const v = safeVelocity(player.velocity);
    const speedPerTick = Math.hypot(v.x, v.y) / TICKS_PER_SECOND;
    if (speedPerTick < 0.001 || seconds <= 0) return {...player.pos};
    const direction = unit(v.x, v.y);
    const travel = playerDistanceCovered(seconds * TICKS_PER_SECOND, speedPerTick);
    return {
      x: boundX(player.pos.x + direction.x * travel, 5),
      y: boundY(player.pos.y + direction.y * travel, 5)
    };
  }

  function makeBallPredictor(ball, velocity, exactSamples) {
    const initial = safeVelocity(velocity);
    const samples = (Array.isArray(exactSamples) ? exactSamples : [])
      .filter(s => s && Number.isFinite(s.t) && s.t > 0 && s.pos
        && Number.isFinite(s.pos.x) && Number.isFinite(s.pos.y))
      .sort((a, b) => a.t - b.t);
    const cache = new Map([[0, { x: ball.x, y: ball.y }]]);

    function fallback(seconds) {
      let p = { x: ball.x, y: ball.y };
      let v = { x: initial.x, y: initial.y };
      const steps = Math.max(1, Math.ceil(seconds / 0.025));
      const dt = seconds / steps;
      for (let i = 0; i < steps; i++) {
        p.x += v.x * dt; p.y += v.y * dt;
        v.x *= Math.exp(-0.62 * dt); v.y *= Math.exp(-0.62 * dt);
        if (p.y > activeBounds.halfY) { p.y = activeBounds.halfY - (p.y - activeBounds.halfY); v.y = -Math.abs(v.y) * 0.78; }
        if (p.y < -activeBounds.halfY) { p.y = -activeBounds.halfY + (-activeBounds.halfY - p.y); v.y = Math.abs(v.y) * 0.78; }
        if (p.x > activeBounds.halfX && Math.abs(p.y) > activeBounds.goalHalf) { p.x = activeBounds.halfX - (p.x - activeBounds.halfX); v.x = -Math.abs(v.x) * 0.78; }
        if (p.x < -activeBounds.halfX && Math.abs(p.y) > activeBounds.goalHalf) { p.x = -activeBounds.halfX + (-activeBounds.halfX - p.x); v.x = Math.abs(v.x) * 0.78; }
        // Goalpost discs (ball radius + post radius) produce diagonal rebounds.
        for (const gx of [-activeBounds.halfX,activeBounds.halfX]) {
          for (const gy of [-activeBounds.goalHalf,activeBounds.goalHalf]) {
            const dx=p.x-gx,dy=p.y-gy,d=Math.hypot(dx,dy);
            if(d>0&&d<18){
              const nx=dx/d,ny=dy/d;
              const vn=v.x*nx+v.y*ny;
              if(vn<0){v.x-=1.78*vn*nx;v.y-=1.78*vn*ny;}
              p.x=gx+nx*18;p.y=gy+ny*18;
            }
          }
        }
        p.x = clamp(p.x, -activeBounds.halfX, activeBounds.halfX); p.y = clamp(p.y, -activeBounds.halfY, activeBounds.halfY);
      }
      return p;
    }

    function exactAt(seconds) {
      const first = samples[0];
      const last = samples[samples.length - 1];
      if (seconds <= first.t) {
        return lerp(ball, first.pos, clamp(seconds / first.t, 0, 1));
      }
      for (let i = 1; i < samples.length; i++) {
        const before = samples[i - 1], after = samples[i];
        if (seconds <= after.t) {
          return lerp(before.pos, after.pos, clamp((seconds - before.t) / (after.t - before.t), 0, 1));
        }
      }
      // Keep the true engine forecast anchored at its exact horizon, then let
      // the damped physics estimator carry the trajectory beyond 180 ms.
      const base = fallback(seconds);
      const baseAtHorizon = fallback(last.t);
      const decay = Math.exp(-1.8 * Math.max(0, seconds - last.t));
      return {
        x: base.x + (last.pos.x - baseAtHorizon.x) * decay,
        y: base.y + (last.pos.y - baseAtHorizon.y) * decay
      };
    }

    function at(seconds) {
      const key = Math.round(clamp(seconds, 0, 2) * 100);
      if (cache.has(key)) return cache.get(key);
      const total = key / 100;
      const result = samples.length >= 1 ? exactAt(total) : fallback(total);
      cache.set(key, result);
      return result;
    }
    return at;
  }

  function segmentDistance(p, a, b) {
    const dx = b.x - a.x, dy = b.y - a.y;
    const len2 = dx * dx + dy * dy;
    if (!len2) return dist(p, a);
    const t = clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / len2, 0, 1);
    return dist(p, { x: a.x + dx * t, y: a.y + dy * t });
  }

  function estimateArrival(player, target) {
    const v = safeVelocity(player.velocity);
    // HaxBall contact is player radius + ball radius, not center-to-center.
    const remaining = Math.max(0, dist(player.pos, target) - 25);
    if (remaining <= 0) return 0;
    const direction = unit(target.x-player.pos.x,target.y-player.pos.y);
    const initialSpeed = clamp(
      dot({x:v.x/TICKS_PER_SECOND,y:v.y/TICKS_PER_SECOND},direction),
      0,PLAYER_MAX_SPEED
    );
    let low = 0, high = 240;
    if (playerDistanceCovered(high,initialSpeed) < remaining) return 4;
    for (let i=0;i<18;i++) {
      const mid=(low+high)/2;
      if(playerDistanceCovered(mid,initialSpeed)>=remaining)high=mid;
      else low=mid;
    }
    return high/TICKS_PER_SECOND;
  }

  function closestDistance(players, point, time) {
    let best = Infinity;
    for (const player of players) best = Math.min(best, dist(predictPlayer(player, time), point));
    return best;
  }

  function laneSafety(start, end, travelTime, opponents, ballAt, bankWall) {
    let minimum = Infinity;
    let blocked = false;
    const steps = 10;
    for (let i = 1; i <= steps; i++) {
      const t = i / steps;
      const raw = lerp(start, end, t);
      let pathPoint = raw;
      if (bankWall) {
        const wall = bankWall;
        if ((wall > 0 && raw.y > wall) || (wall < 0 && raw.y < wall)) {
          pathPoint = { x: raw.x, y: 2 * wall - raw.y };
        }
      }
      const elapsed = Math.max(0.04, travelTime * t);
      for (const opponent of opponents) {
        const gap = dist(predictPlayer(opponent, elapsed), pathPoint);
        minimum = Math.min(minimum, gap);
        if (gap < 25) blocked = true;
      }
    }
    return { minimum, blocked };
  }

  // Estimate the shot/pass flight from the active stadium's kick strength
  // and ball damping. HaxBall exposes kickStrength on playerPhysics and
  // damping on ballPhysics; the ball loses speed every physics tick.
  function estimateKickFlight(distance, velocity, aimDirection, physics) {
    const aim = unit(Number(aimDirection?.x) || 0, Number(aimDirection?.y) || 0);
    const kickStrength = clamp(Number(physics && physics.kickStrength) || 5, 0.5, 12);
    const damping = clamp(Number(physics && physics.damping) || 0.99, 0.92, 0.9999);
    const initial = safeVelocity(velocity);
    let speed = Math.max(0.15,
      dot({x:initial.x/TICKS_PER_SECOND + aim.x*kickStrength,
           y:initial.y/TICKS_PER_SECOND + aim.y*kickStrength}, aim));
    let remaining = Math.max(0, distance - 20);
    let ticks = 0;
    while (remaining > 0 && ticks < 360 && speed > 0.04) {
      remaining -= speed;
      speed *= damping;
      ticks++;
    }
    if (remaining > 0) return 6;
    return clamp((ticks + 1) / TICKS_PER_SECOND, 0.08, 6);
  }

  function decide(input) {
    activeBounds = normalizeBounds(input.fieldBounds);
    const team = input.team;
    const selfId = input.selfId;
    const mine = input.mine;
    const ball = input.ball;
    const ballVelocity = safeVelocity(input.ballVelocity);
    const ballPhysics = input.ballPhysics && typeof input.ballPhysics === "object"
      ? input.ballPhysics : {kickStrength:5,damping:0.99};
    const players = Array.isArray(input.players) ? input.players : [];
    const requests = Array.isArray(input.passRequests) ? input.passRequests : [];
    const requestMap = new Map();
    for (const request of requests) {
      if (request && request.until > Date.now()) requestMap.set(String(request.id), request);
    }

    const attack = team === 1 ? 1 : -1;
    const field = { x: 418, y: 187 };
    const ourGoal = { x: -attack * activeBounds.halfX, y: 0 };
    const theirGoal = { x: attack * activeBounds.halfX, y: 0 };
    const ballSamples = Array.isArray(input.ballPredictions) ? input.ballPredictions : [];
    const ballAt = makeBallPredictor(ball, ballVelocity, ballSamples);
    const ballNow = ballAt(0.05);
    const ballSoon = ballAt(0.18);
    const ballLater = ballAt(0.42);

    const own = [{
      id: selfId, team, pos: mine,
      velocity: safeVelocity(input.mineVelocity),
      self: true
    }];
    const opponents = [];
    for (const p of players) {
      if (!p || !p.pos || !Number.isFinite(p.pos.x) || !Number.isFinite(p.pos.y)) continue;
      if ((p.team !== 1 && p.team !== 2) || p.id === selfId) continue;
      const item = {
        id: p.id, team: p.team, pos: p.pos,
        velocity: safeVelocity(p.velocity)
      };
      if (item.team === team) own.push(item);
      else opponents.push(item);
    }

    const ownEta = own.map(p => ({
      player: p,
      eta: Math.min(...[0.04, 0.14, 0.30, 0.52].map(t =>
        t + estimateArrival(p, ballAt(t))
      ))
    })).sort((a, b) => a.eta - b.eta);
    const opponentEta = opponents.map(p => ({
      player: p,
      eta: Math.min(...[0.08, 0.22, 0.4, 0.62].map(t =>
        t + estimateArrival(p, ballAt(t))
      ))
    })).sort((a, b) => a.eta - b.eta);

    const closestAll = [...own, ...opponents].map(p => ({
      player: p,
      gap: dist(predictPlayer(p, 0.08), ballNow)
    })).sort((a, b) => a.gap - b.gap);
    const closest = closestAll[0] || null;
    // Possession must not flip to a defender merely because their disc is a
    // few units closer during body contact. Keep the previous carrier briefly
    // while they remain in touch range; release immediately when the ball is
    // clearly won or the previous carrier is no longer close.
    const possessionKey = String(team) + ":" + String(selfId);
    const possessionNow = Date.now();
    const previousPossession = possessionMemory.get(possessionKey);
    const previousPlayer = previousPossession
      ? [...own, ...opponents].find(p =>
          String(p.id) === String(previousPossession.id)
          && p.team === previousPossession.team)
      : null;
    const previousGap = previousPlayer
      ? dist(predictPlayer(previousPlayer, 0.08), ballNow) : Infinity;
    let selectedOwner = closest && closest.gap < 34 ? closest : null;
    if (previousPossession && possessionNow - previousPossession.at <= 180
      && previousPlayer && previousGap < 40
      && (!selectedOwner || selectedOwner.player.id === previousPlayer.id
        || selectedOwner.gap + 16 >= previousGap)) {
      selectedOwner = {player: previousPlayer, gap: previousGap};
    }
    if (selectedOwner && selectedOwner.gap < 40) {
      possessionMemory.set(possessionKey, {
        id: selectedOwner.player.id,
        team: selectedOwner.player.team,
        at: possessionNow
      });
    } else if (previousPossession && possessionNow - previousPossession.at > 180) {
      possessionMemory.delete(possessionKey);
    }
    const owner = selectedOwner && selectedOwner.gap < 40 ? {
      ...selectedOwner.player,
      future: predictPlayer(selectedOwner.player, 0.12),
      gap: selectedOwner.gap
    } : null;
    const oursHaveBall = Boolean(owner && owner.team === team);
    const theyHaveBall = Boolean(owner && owner.team !== team);
    const teammateHasBall = oursHaveBall && owner.id !== selfId;
    const selfHasBall = oursHaveBall && owner.id === selfId;
    const opponentFirst = !owner && opponentEta.length > 0
      && (!ownEta.length || opponentEta[0].eta + 0.035 < ownEta[0].eta);
    const rawRank = Math.max(0, ownEta.findIndex(x => String(x.player.id) === String(selfId)));
    const slotKey = String(team) + ":" + String(selfId);
    const slotNow = Date.now();
    const slotState = supportSlotMemory.get(slotKey);
    let rank = rawRank;
    if (slotState) {
      if (rawRank === slotState.rank) {
        slotState.pendingRank = null;
        slotState.pendingAt = 0;
      } else if (rawRank === 0) {
        // The nearest bot must react immediately and take the pressing role.
        slotState.rank = 0;
        slotState.pendingRank = null;
        slotState.pendingAt = 0;
      } else {
        if (slotState.pendingRank !== rawRank) {
          slotState.pendingRank = rawRank;
          slotState.pendingAt = slotNow;
        } else if (slotNow - slotState.pendingAt >= 420) {
          slotState.rank = rawRank;
          slotState.pendingRank = null;
          slotState.pendingAt = 0;
        }
      }
      rank = slotState.rank;
    }
    supportSlotMemory.set(slotKey, slotState || {
      rank, pendingRank: null, pendingAt: 0
    });
    if (supportSlotMemory.size > 48) {
      const first = supportSlotMemory.keys().next().value;
      supportSlotMemory.delete(first);
    }
    const ownGoalDepth = (ballSoon.x - ourGoal.x) * attack;
    const lastDefender = own.slice().sort((a, b) =>
      dist(a.future || a.pos, ourGoal) - dist(b.future || b.pos, ourGoal)
    )[0];
    const isLastDefender = Boolean(lastDefender && lastDefender.id === selfId);
    const dangerZone = ownGoalDepth < (own.length > 1 ? 315 : 225)
      && ownGoalDepth > -40;
    const pressure = closestDistance(opponents, ballSoon, 0.16);
    const movingTowardOwnGoal = dot(ballVelocity, {x:-attack,y:0}) > 34;
    const threatPlayer = owner && owner.team !== team
      ? owner
      : (opponentEta[0] ? opponentEta[0].player : null);
    const threatPos = threatPlayer
      ? predictPlayer(threatPlayer, 0.12)
      : ballSoon;
    const threatFlight = clamp(dist(threatPos, ourGoal) / 620, 0.12, 0.62);
    const threatLane = laneSafety(threatPos, ourGoal, threatFlight, own, ballAt);
    const openGoalLane = threatLane.minimum > 38;
    const opponentShotThreat = Boolean(
      (theyHaveBall || opponentFirst) && ownGoalDepth < 310
      && openGoalLane && dist(threatPos, ourGoal) < 335
    );
    // Check whether the simulated ball path crosses our goal mouth before it slows.
    const goalCheckTimes = [0.08,0.18,0.3,0.45,0.62,0.82,1.05,1.35,1.7,2.0];
    let ownGoalHitTime = Infinity;
    let ownGoalHitPoint = null;
    let previousPathPoint = ball;
    let previousPathTime = 0;
    for (const time of goalCheckTimes) {
      const point = ballAt(time);
      const beforeDepth = (previousPathPoint.x-ourGoal.x)*attack;
      const afterDepth = (point.x-ourGoal.x)*attack;
      if (beforeDepth > 0 && afterDepth <= 0 && Math.abs(point.y) < activeBounds.goalHalf + 1) {
        const fraction = beforeDepth / Math.max(0.001,beforeDepth-afterDepth);
        ownGoalHitTime = previousPathTime+(time-previousPathTime)*fraction;
        ownGoalHitPoint = lerp(previousPathPoint,point,fraction);
        break;
      }
      previousPathPoint = point;
      previousPathTime = time;
    }
    if (ownGoalDepth <= 0 && Math.abs(ballSoon.y) < activeBounds.goalHalf + 1) {
      ownGoalHitTime = 0.08;
      ownGoalHitPoint = ballSoon;
    }
    const ownGoalIncoming = Number.isFinite(ownGoalHitTime);
    let ownGoalSavePoint = null;
    let ownGoalSaveTime = Infinity;
    let ownGoalSaver = null;
    if (ownGoalIncoming && ownGoalHitTime > 0.04) {
      // Find the first point any teammate can reach before the ball crosses.
      const scanTimes = [0.04,0.06,0.08,0.10,0.13,0.16,0.20,0.24,0.29,0.34,0.40,0.48,0.58,0.70,0.85,1.0,1.2,1.5,1.8];
      for (const time of scanTimes) {
        if (time >= ownGoalHitTime) break;
        const point = ballAt(time);
        const candidates = own.map(player => ({
          player,
          eta: estimateArrival(player, point)
        })).filter(candidate => candidate.eta <= time + 0.025)
          .sort((a,b)=>a.eta-b.eta);
        if (candidates.length) {
          ownGoalSavePoint = point;
          ownGoalSaveTime = time;
          ownGoalSaver = candidates[0];
          break;
        }
      }
    }
    const selfCanSave = Boolean(ownGoalSaver && ownGoalSaver.player.id === selfId);
    // A lone defender must protect the goal whenever an opponent controls
    // the ball, not only after the ball enters an arbitrary danger-zone radius.
    // In 2v2, never let both players abandon the goal while the opponent
    // controls or is first to the ball. The closest non-keeper presses; the
    // teammate already goal-side keeps a permanent cover assignment.
    const guardingNeeded = (own.length === 2 || dangerZone || ownGoalIncoming || own.length === 1)
      && (theyHaveBall || opponentFirst || opponentShotThreat || ownGoalIncoming);
    const goalCoverDuty = guardingNeeded && isLastDefender;
    const nonKeeperPressers = own.filter(p => !lastDefender || p.id !== lastDefender.id)
      .map(p => ({p,eta:estimateArrival(p,ballSoon)}))
      .sort((a,b) => a.eta-b.eta);
    const designatedPress = nonKeeperPressers[0]?.p?.id === selfId;
    const shouldPress = own.length === 1 && (theyHaveBall || opponentFirst)
      ? true
      : (guardingNeeded
        ? (designatedPress
          || (goalCoverDuty && dist(mine,ball) <= 42)
          || (goalCoverDuty && selfCanSave))
        : rank === 0);
    const laneClear = (a, b, time) => laneSafety(a, b, time || dist(a, b) / 520, opponents, ballAt);

    function chooseInterceptPoint(player, horizons) {
      const candidates = [];
      const teammates = own.filter(p => String(p.id) !== String(player.id));
      for (const time of horizons) {
        const point = ballAt(time);
        const ownArrival = estimateArrival(player, point);
        const predictedSelf = predictPlayer(player, time);
        const missDistance = dist(predictedSelf, point);
        const rivalArrivals = opponents.map(p => estimateArrival(p, point));
        const teammateArrivals = teammates.map(p => estimateArrival(p, point));
        const rivalArrival = rivalArrivals.length ? Math.min(...rivalArrivals) : 2;
        const teammateArrival = teammateArrivals.length ? Math.min(...teammateArrivals) : 2;
        const margin = time - ownArrival;
        const rivalMargin = rivalArrival - ownArrival;
        const space = closestDistance(opponents, point, time);
        // Long forecasts are useful, but less trustworthy: player contact,
        // blocks and rebounds may change the path on the next game tick.
        const certainty = ballSamples.length
          ? (time <= 0.20 ? 1 : Math.exp(-0.9 * (time - 0.20)))
          : Math.exp(-1.05 * time);
        let score = clamp(margin, -1.1, 0.85) * 225
          + clamp(rivalMargin, -0.9, 1.0) * 78
          + Math.min(space, 155) * 0.12
          - time * 48
          - missDistance * 0.24
          + certainty * 22;
        if (margin >= -0.04) score += 22;
        if (rivalArrival + 0.055 < ownArrival) score -= 58;
        if (teammateArrival + 0.09 < ownArrival) score -= 36;
        candidates.push({ point, time, arrival: ownArrival, margin, rivalArrival, score, certainty });
      }
      candidates.sort((a, b) => b.score - a.score);
      return candidates[0] || null;
    }


    let target = { x: ballSoon.x, y: ballSoon.y };
    let aimPoint = theirGoal;
    let kick = false;
    let role = "supporting";
    let reason = "maintener la estructura";
    let planCount = 0;
    let prediction = {
      ballIn025: ballSoon,
      ballIn055: ballLater,
      nearestOwnEta: ownEta[0] ? ownEta[0].eta : null,
      nearestOpponentEta: opponentEta[0] ? opponentEta[0].eta : null
    };

    function chooseSupportSpot(supportRank) {
      // Support lanes deliberately stay beside or behind the carrier.
      // A forward run is used only when it is wide enough not to block the
      // carrier's direct route to goal or the ball's shooting lane.
      const slots = [
        { forward: 48, lateral: -1.08 },
        { forward: -58, lateral: 1.08 },
        { forward: 112, lateral: 1.12 },
        { forward: -142, lateral: -1.08 }
      ];
      const slot = slots[Math.min(Math.max(0, supportRank - 1), slots.length - 1)];
      const lateralSide = ballSoon.y > activeBounds.halfY * 0.34 ? -1
        : (ballSoon.y < -activeBounds.halfY * 0.34 ? 1 : Math.sign(slot.lateral));
      const baseX = ballSoon.x + attack * slot.forward;
      const baseY = ballSoon.y + lateralSide * Math.abs(slot.lateral)
        * Math.min(112, activeBounds.halfY * 0.62);
      const candidates = [];
      for (const dx of [-34, 0, 34]) for (const dy of [-30, 0, 30]) {
        const spot = { x: boundX(baseX + attack * dx, 24), y: boundY(baseY + dy, 22) };
        // Support players stay outside the opponent goal pocket. They must
        // offer a passing angle, not run into the net or obstruct a shot.
        const supportGoalLimit = theirGoal.x - attack * 108;
        if (Math.abs(spot.y) < activeBounds.goalHalf + 45
          && (spot.x - supportGoalLimit) * attack > 0) spot.x = supportGoalLimit;
        const opponentSpace = closestDistance(opponents, spot, 0.28);
        const teammateSpace = own.filter(p => p.id !== selfId).reduce((m, p) =>
          Math.min(m, dist(predictPlayer(p, 0.28), spot)), 240);
        const forward = (spot.x - ballSoon.x) * attack;
        const carrierLane = laneSafety(ballSoon, spot, 0.30, opponents, ballAt);
        const forwardLane = (spot.x - ballSoon.x) * attack;
        const goalDistance = dist(spot, theirGoal);
        const otherMates = own.filter(p => p.id !== selfId);
        const triangleBonus = otherMates.some(p => {
          const q = predictPlayer(p,0.30);
          return dist(q,spot)>82 && dist(q,ballSoon)>48 && dist(q,spot)<245;
        }) ? 42 : 0;
        const directGoalLaneGap = segmentDistance(spot, ballSoon, theirGoal);
        const blocksGoalLane = directGoalLaneGap < 76;
        const carrierDistance = dist(spot, ballSoon);
        const usefulSupportRange = carrierDistance >= 72 && carrierDistance <= 245;
        const score = Math.min(opponentSpace, 180) * 1.00
          + Math.min(teammateSpace, 220) * 1.28
          + Math.min(forward, 110) * 0.12
          + triangleBonus
          + Math.min(carrierLane.minimum,105)*0.30
          - (carrierLane.blocked ? 82 : 0)
          - (blocksGoalLane ? (76 - directGoalLaneGap) * 2.2 : 0)
          - (!usefulSupportRange ? 65 : 0)
          - (teammateSpace < 92 ? (92 - teammateSpace) * 3.8 : 0)
          + (opponentSpace > 105 && forward > 35 && !blocksGoalLane ? 12 : 0);
        candidates.push({ spot, score });
      }
      candidates.sort((a,b) => b.score-a.score);
      return candidates[0]?.spot || {x:boundX(baseX,25),y:boundY(baseY,22)};
    }

    const cornerZone = (ballSoon.x - ourGoal.x) * attack > activeBounds.halfX * 1.10
      && Math.abs(ballSoon.y) > activeBounds.halfY * 0.52;

    function passCandidates() {
      const results = [];
      function addCandidate(mate, kind, receivePoint, aimPoint = receivePoint, bankWall = null) {
        const length = dist(ball, aimPoint);
        if (length < 38 || length > 430) return;
        const flight = estimateKickFlight(length, ballVelocity, unit(aimPoint.x-ball.x, aimPoint.y-ball.y), ballPhysics);
        const lane = laneSafety(ball, aimPoint, flight, opponents, ballAt, bankWall);
        const open = closestDistance(opponents, receivePoint, flight);
        const receiverAtArrival = predictPlayer(mate, flight);
        const receiverGap = dist(receiverAtArrival, receivePoint);
        const receiverEta = estimateArrival(mate, receivePoint);
        const canReach = receiverEta <= flight + 0.18 || receiverGap <= 36;
        if (!canReach && receiverGap > 64) return;

        // Heuristic estimate from the predicted lane, defender space, receiver
        // arrival and travel time. Options below 50% are discarded.
        const laneFactor = clamp((lane.minimum - 20) / 110, 0, 1);
        const spaceFactor = clamp((open - 22) / 125, 0, 1);
        const etaFactor = clamp(1 - Math.max(0, receiverEta - flight) / 0.26, 0, 1);
        const trackingFactor = clamp(1 - receiverGap / 105, 0, 1);
        const receiverFactor = etaFactor * 0.58 + trackingFactor * 0.42;
        const distanceFactor = clamp(1 - Math.max(0, length - 90) / 470, 0.28, 1);
        const timeFactor = clamp(1 - flight / 1.35, 0.30, 0.96);
        let successProbability = 0.10 + laneFactor * 0.32
          + spaceFactor * 0.26 + receiverFactor * 0.20
          + distanceFactor * 0.08 + timeFactor * 0.04;
        if (lane.blocked) successProbability -= 0.20;
        if (open < 30) successProbability -= 0.10;
        if (!canReach) successProbability -= 0.12;
        successProbability = Math.round(clamp(successProbability, 0.01, 0.98) * 100);
        if (successProbability < 50) return;

        const forward = (receivePoint.x - ball.x) * attack;
        const requested = requestMap.has(String(mate.id));
        const alone = open > 78;
        const aheadRun = forward > 58;
        const unmarkedRunner = aheadRun && alone;
        const receiverVelocity = safeVelocity(mate.velocity);
        const forwardRun = clamp(receiverVelocity.x * attack, -180, 260);
        const lateralRun = Math.abs(receiverVelocity.y);
        const arrivalPoint = predictPlayer(mate, flight + 0.16);
        const arrivalSpace = closestDistance(opponents, arrivalPoint, flight + 0.16);
        const runIntoSpace = forwardRun > 28 && arrivalSpace > 72;
        const requestBonus = requested ? 190 : 0;
        const forwardBonus = clamp(forward, -90, 240) * 0.42;
        const spaceBonus = Math.min(open, 180) * 0.72;
        const laneBonus = Math.min(lane.minimum, 115) * 0.82;
        const runBonus = clamp(forwardRun, -100, 180) * 0.30
          + (runIntoSpace ? 52 : 0) - Math.min(lateralRun, 180) * 0.08;
        const arrivalBonus = Math.min(arrivalSpace, 190) * 0.24;
        const kindBonus = kind === "center-pass" ? 62
          : kind === "space-pass" ? 24
          : kind === "future-pass" ? 12 : 0;
        const cornerCrossBonus = cornerZone && kind === "center-pass" ? 76 : 0;
        const score = forwardBonus + spaceBonus + laneBonus + runBonus
          + arrivalBonus + requestBonus + kindBonus + cornerCrossBonus
          + successProbability * 0.55
          - length * 0.12 - (lane.blocked ? 58 : 0);
        results.push({
          kind, receiverId: mate.id, point: aimPoint, receivePoint, bankWall,
          forward, length, lane: lane.minimum, open, requested, alone,
          unmarkedRunner, score, flight, blocked: lane.blocked,
          successProbability, receiverEta, receiverGap,
          arrivalSpace, runIntoSpace
        });
      }

      for (const mate of own) {
        if (String(mate.id) === String(selfId)) continue;
        let interceptFlight = estimateKickFlight(
          dist(ball, mate.pos), ballVelocity,
          unit(mate.pos.x-ball.x, mate.pos.y-ball.y), ballPhysics
        );
        let futurePoint = {...mate.pos};
        // Recalculate flight time against the receiver's predicted position.
        // This reduces passes that are consistently behind or ahead of runners.
        for (let step = 0; step < 5; step++) {
          futurePoint = predictPlayer(mate, interceptFlight + 0.04);
          const nextFlight = estimateKickFlight(
            dist(ball, futurePoint), ballVelocity,
            unit(futurePoint.x-ball.x, futurePoint.y-ball.y), ballPhysics
          );
          if (Math.abs(nextFlight - interceptFlight) < 0.012) {
            interceptFlight = nextFlight;
            break;
          }
          interceptFlight = nextFlight;
        }
        futurePoint = predictPlayer(mate, interceptFlight + 0.04);
        const v = safeVelocity(mate.velocity);
        const forwardRun = clamp(v.x * attack, -180, 260);
        // FuturePoint already accounts for the receiver's movement; add only
        // a small lead into space rather than stacking a second large lead.
        const leadX = clamp(8 + Math.max(0, forwardRun) * 0.045, 8, 22);
        const spacePoint = {
          x: boundX(futurePoint.x + attack * leadX, 14),
          y: boundY(futurePoint.y + clamp(v.y * 0.035, -10, 10), 14)
        };

        // Compare a pass to the current position, a predicted reception point,
        // and a lead pass into the teammate's running space.
        addCandidate(mate, "direct-pass", mate.pos);
        addCandidate(mate, "future-pass", futurePoint);
        addCandidate(mate, "space-pass", spacePoint);

        // Try a wall bank only when the straight route is congested.
        const directLane = laneSafety(ball, futurePoint,
          clamp(dist(ball, futurePoint) / 560, 0.13, 0.9), opponents, ballAt);
        if (directLane.blocked || directLane.minimum < 38) {
          for (const wall of [-activeBounds.halfY + 11, activeBounds.halfY - 11]) {
            const mirrored = { x: futurePoint.x, y: 2 * wall - futurePoint.y };
            addCandidate(mate, "bank-pass", futurePoint, mirrored, wall);
          }
        }

        // Cross from an advanced wide area into a central shooting pocket.
        // The teammate must be able to reach the target around ball arrival.
        const progressFromOwnGoal = (ballSoon.x - ourGoal.x) * attack;
        const inCrossingZone = cornerZone || (progressFromOwnGoal > activeBounds.halfX * 1.20
          && (Math.abs(ballSoon.y) > activeBounds.halfY * 0.22
            || dist(ballSoon, theirGoal) < 300));
        if (inCrossingZone) {
          const crossPoint = {
            x: boundX(theirGoal.x - attack * 112, 18),
            y: boundY(clamp(futurePoint.y * 0.24,
              -Math.min(82, activeBounds.goalHalf + 38),
              Math.min(82, activeBounds.goalHalf + 38)), 18)
          };
          if ((crossPoint.x - ball.x) * attack > 12) {
            addCandidate(mate, "center-pass", crossPoint);
          }
        }
      }
      return results.sort((a, b) => b.score - a.score);
    }

    function safeClearanceCandidates(origin = ball) {
      // Do not target the own goal or a player-occupied zone. Exclude the
      // current carrier and ERV itself from the starting part of the lane.
      const blockers = [...own, ...opponents].filter(p =>
        p.id !== selfId && (!owner || p.id !== owner.id)
      );
      const results = [];
      const angles = [-1.30,-1.02,-0.76,-0.48,-0.22,0,0.22,0.48,0.76,1.02,1.30];
      for (const angle of angles) {
        const direction = {x:attack*Math.cos(angle),y:Math.sin(angle)};
        for (const length of [155,205,250]) {
          const point = {
            x:boundX(origin.x + direction.x*length,25),
            y:boundY(origin.y + direction.y*length,17)
          };
          const forward = (point.x-origin.x)*attack;
          const awayFromGoal = dist(point,ourGoal)-dist(origin,ourGoal);
          if (forward < 28 || awayFromGoal < 36) continue;
          const travel = estimateKickFlight(dist(origin,point), ballVelocity, unit(point.x-origin.x, point.y-origin.y), ballPhysics);
          const lane = laneSafety(origin,point,travel,blockers,ballAt);
          const room = closestDistance(blockers,point,travel);
          const score = Math.min(lane.minimum,135)*0.92
            + Math.min(room,190)*0.88
            + Math.min(forward,230)*0.34
            + Math.min(awayFromGoal,240)*0.30
            - (lane.blocked?82:0)
            - (room<48?48:0);
          results.push({point,score,lane:lane.minimum,room,forward,awayFromGoal,blocked:lane.blocked,travel});
        }
      }
      return results
        .filter(candidate => !candidate.blocked && candidate.lane > 12 && candidate.room > 38)
        .sort((a,b)=>b.score-a.score);
    }

    function shotCandidates() {
      const options = [];
      const goalDistance = dist(ballSoon, theirGoal);
      const goalie = opponents.filter(p => Math.abs(p.pos.x - theirGoal.x) < 175)
        .sort((a, b) => dist(predictPlayer(a, 0.18), theirGoal) - dist(predictPlayer(b, 0.18), theirGoal))[0] || null;
      const mouth = Math.max(18, activeBounds.goalHalf - 8);
      const goalYs = [-0.96,-0.88,-0.80,-0.70,-0.60,-0.48,-0.36,-0.22,-0.08,0.08,0.22,0.36,0.48,0.60,0.70,0.80,0.88,0.96]
        .map(k => k * mouth);
      const cornerApproach = (ballSoon.x - ourGoal.x) * attack > activeBounds.halfX * 1.10
        && Math.abs(ballSoon.y) > activeBounds.halfY * 0.48;
      function addShot(aimPoint, goalPoint, type, bankWall = null) {
        const flight = estimateKickFlight(dist(ballSoon, aimPoint), ballVelocity,
          unit(aimPoint.x-ballSoon.x, aimPoint.y-ballSoon.y), ballPhysics);
        const safety = laneSafety(ballSoon, aimPoint, flight, opponents, ballAt, bankWall);
        const keeperPos = goalie ? predictPlayer(goalie, flight) : null;
        const keeperGap = keeperPos ? dist(keeperPos, goalPoint) : 220;
        const keeperAwayFromLine = goalie ? Math.max(0, dist(keeperPos, theirGoal) - 28) : 180;
        const angleCost = Math.abs(goalPoint.y - ballSoon.y) * 0.075;
        const distanceCost = Math.max(0, goalDistance - 230) * 0.055;
        const cornerBonus = Math.abs(goalPoint.y) > mouth * 0.68 ? 9 : 0;
        const bankBonus = type === "bank-shot" ? (cornerApproach ? 18 : 5) : 0;
        const emptyNetBonus = !goalie ? 88 : 0;
        const keeperOutBonus = goalie && keeperAwayFromLine > 75 ? 42 : 0;
        const score = Math.min(safety.minimum, 150) * 1.02
          + Math.min(keeperGap, 190) * 0.82 + emptyNetBonus + keeperOutBonus
          + cornerBonus + bankBonus - angleCost - distanceCost
          - (safety.blocked ? 105 : 0);
        const laneFactor = clamp((safety.minimum - 18) / 118, 0, 1);
        const keeperFactor = goalie ? clamp((keeperGap - 18) / 120, 0, 1) : 1;
        const distanceFactor = clamp(1 - Math.max(0, goalDistance - 155) / 650, 0.18, 1);
        const angleFactor = clamp(1 - Math.abs(goalPoint.y - ballSoon.y) / (goalDistance + 75), 0.30, 1);
        let successProbability = 8 + laneFactor * 38 + keeperFactor * 30
          + distanceFactor * 18 + angleFactor * 6;
        if (safety.blocked) successProbability -= 28;
        if (safety.minimum < 28) successProbability -= 8;
        if (type === "bank-shot") successProbability -= 5;
        successProbability = Math.round(clamp(successProbability, 2, 98));
        options.push({point:aimPoint,goalPoint,type,bankWall,score,lane:safety.minimum,
          keeper:keeperGap,keeperAway:keeperAwayFromLine,hasGoalie:Boolean(goalie),
          blocked:safety.blocked,flight,successProbability});
      }
      for (const y of goalYs) {
        const goalPoint = {x:theirGoal.x,y};
        addShot(goalPoint,goalPoint,"direct-shot");
        if (cornerApproach) {
          for (const wall of [-activeBounds.halfY+14,activeBounds.halfY-14]) {
            const canReachWall = wall > 0 ? ballSoon.y < wall-7 : ballSoon.y > wall+7;
            if (!canReachWall) continue;
            const mirroredGoal = {x:theirGoal.x,y:2*wall-y};
            if ((mirroredGoal.y-ballSoon.y)*(wall-ballSoon.y)<=0) continue;
            addShot(mirroredGoal,goalPoint,"bank-shot",wall);
          }
        }
      }
      return options.sort((a,b)=>b.score-a.score);
    }
    if (ownGoalIncoming) {
      if (selfCanSave && ownGoalSavePoint) {
        target = ownGoalSavePoint;
        role = "own-goal-save";
        reason = "interceptar la trayectoria antes de que cruce nuestra línea de gol";
        prediction.ownGoalSavePoint = ownGoalSavePoint;
        prediction.ownGoalSaveTime = Number(ownGoalSaveTime.toFixed(2));
        if (dist(mine,ball) < 39) {
          const clear = safeClearanceCandidates(ball)[0];
          const clearPoint = clear?.point || {
            x:boundX(ball.x+attack*210,25),
            y:boundY(ball.y+(ball.y>=0?-140:140),17)
          };
          aimPoint = clearPoint;
          const aim = unit(clearPoint.x-ball.x,clearPoint.y-ball.y);
          if (dot(unit(ball.x-mine.x),aim)>0.30) {
            kick = true;
            target = {x:ball.x+aim.x*75,y:ball.y+aim.y*75};
            role = "own-goal-clear";
            reason = "sacar la pelota hacia un espacio libre después de recuperarla";
          } else {
            target = {x:ball.x-aim.x*26,y:ball.y-aim.y*26};
          }
          prediction.clearanceTarget = clearPoint;
        }
      } else if ((goalCoverDuty || isLastDefender) && !oursHaveBall && (theyHaveBall || opponentFirst || opponentShotThreat)) {
        target = {
          x:ourGoal.x + attack*32,
          y:clamp((ownGoalHitPoint||ballSoon).y*0.82,-activeBounds.goalHalf+5,activeBounds.goalHalf-5)
        };
        role = "goal-cover";
        reason = "cerrar el arco porque la trayectoria no da tiempo para disputar la pelota";
        prediction.ownGoalUnsaveable = true;
      } else if (ownGoalSaver && ownGoalSaver.player) {
        target = {x:ballSoon.x+attack*65,y:boundY(ballSoon.y,25)};
        role = "supporting-save";
        reason = "dejar libre la línea del defensor que llega a salvar y cubrir el pase de rebote";
      } else {
        target = {
          x:ourGoal.x+attack*32,
          y:clamp((ownGoalHitPoint||ballSoon).y*0.82,-48,48)
        };
        role = "goal-cover";
        reason = "proteger la portería ante una trayectoria que no se alcanza a interceptar";
      }
      planCount = 8;
    } else if (selfHasBall || (!owner && dist(mine, ball) < 38)) {
      const passes = passCandidates();
      const shots = shotCandidates();
      const bestPass = passes[0] || null;
      const bestShot = shots[0] || null;
      planCount = passes.length + shots.length + 5;

      const goalDistance = dist(ballSoon, theirGoal);
      const ownGoalDistance = dist(ballSoon, ourGoal);
      const emergencyDanger = ownGoalDepth < 245
        && (ownGoalDistance < 175 || pressure < 122 || movingTowardOwnGoal || opponentShotThreat);
      const clearOptions = emergencyDanger ? safeClearanceCandidates(ballSoon) : [];
      const bestClear = clearOptions[0] || null;
      const safePassOut = bestPass && own.length > 1
        && bestPass.lane > 30 && bestPass.open > 62
        && bestPass.forward > 18 && !bestPass.blocked;
      const nearestOpponentToBall = closestDistance(opponents, ballSoon, 0.18);
      const keeperEmergency = isLastDefender && ownGoalDistance < 260
        && (pressure < 220 || nearestOpponentToBall < 160);
      const goalie = opponents.filter(p => Math.abs(p.pos.x - theirGoal.x) < 145)
        .sort((a,b)=>dist(a.pos,theirGoal)-dist(b.pos,theirGoal))[0] || null;
      const goalieGap = goalie ? dist(predictPlayer(goalie,0.22),theirGoal) : 180;
      const closeToGoal = goalDistance < 620;
      const strongShot = bestShot && !bestShot.blocked
        && bestShot.lane > 22 && bestShot.score > 92;
      const keeperOut = Boolean(goalie && goalieGap > 72);
      const emptyNetShot = Boolean(bestShot && !bestShot.hasGoalie
        && !bestShot.blocked && bestShot.lane > 24 && goalDistance < 700);
      const keeperBeatenShot = Boolean(bestShot && bestShot.hasGoalie
        && bestShot.keeper > 66 && bestShot.lane > 28 && !bestShot.blocked
        && goalDistance < 500);
      const soloShotWindow = closeToGoal && nearestOpponentToBall > 78
        && strongShot && (keeperOut || bestShot.keeper > 62 || bestShot.lane > 48);
      const teammateInFrontOfGoal = bestPass
        && bestPass.forward > 75 && bestPass.open > 48
        && bestPass.lane > 12 && !bestPass.blocked
        && Math.abs(bestPass.point.y) < 112
        && dist(bestPass.point,theirGoal) < 245;
      const keeperPulledOut = Boolean(goalie && (
        dist(predictPlayer(goalie,0.22),theirGoal) > 72
        || dist(predictPlayer(goalie,0.22),ballSoon) < 108
      ));
      const keeperDrawPass = teammateInFrontOfGoal && keeperPulledOut
        && bestPass.lane > 12 && !bestPass.blocked;
      const freeRunner = bestPass && bestPass.unmarkedRunner && bestPass.forward > 65
        && bestPass.lane > 27 && !bestPass.blocked;
      const requestedFree = bestPass && bestPass.requested && bestPass.alone
        && bestPass.lane > 25 && !bestPass.blocked;
      // A clear teammate request is a strong tactical signal, even when the
      // receiver has a nearby marker; prefer a safe direct/bank lane over ignoring it.
      const requestedPass = bestPass && bestPass.requested
        && bestPass.successProbability >= 50
        && bestPass.lane > 8 && bestPass.open > 22 && !bestPass.blocked;
      const safeAvailablePass = bestPass && own.length > 1
        && bestPass.successProbability >= 56
        && bestPass.lane > 12 && bestPass.open > 34 && !bestPass.blocked
        && bestPass.length > 42 && bestPass.length < 360;
      const cornerCross = cornerZone && bestPass
        && bestPass.kind === "center-pass" && bestPass.successProbability >= 55
        && bestPass.open > 52 && bestPass.lane > 18 && !bestPass.blocked;
      // Reward a clean combination pass when the receiver is already moving
      // into space. The old rule often kept dribbling under pressure because
      // it treated a nearby opponent as a reason NOT to release the ball.
      const easyCombination = bestPass && own.length > 1
        && bestPass.successProbability >= 56 && bestPass.open > 58
        && bestPass.lane > 24 && !bestPass.blocked
        && bestPass.length < 260;
      const passIsClearlyBetter = bestPass && (
        cornerCross || freeRunner || requestedFree || requestedPass || keeperDrawPass || easyCombination ||
        (safeAvailablePass && bestPass.score > 42
          && (pressure < 115 || bestPass.forward > 24 || bestPass.open > 82))
      );
      // A genuinely open net is a high-value, time-sensitive chance.
      // Do not let a low-value sideways pass or another dribble override it.
      const shotClearlyWins = bestShot && (
        emptyNetShot || keeperBeatenShot || soloShotWindow
        || (closeToGoal && strongShot && bestShot.score >= (bestPass ? bestPass.score - 8 : 0))
      );
      const shotOpportunity = Boolean(bestShot && !bestShot.blocked
        && bestShot.lane > 22 && bestShot.successProbability >= 55
        && goalDistance < 650
        && (nearestOpponentToBall > 34 || bestShot.successProbability >= 70));
      const shotOverridesPass = !passIsClearlyBetter || shotClearlyWins
        || (shotOpportunity && bestShot.successProbability >= 68
          && bestShot.score >= (bestPass ? bestPass.score - 8 : 0));
      const shootNow = Boolean(shotClearlyWins || shotOpportunity)
        && (!requestedPass || bestShot.successProbability >= 82)
        && (!keeperDrawPass || bestShot.successProbability >= 84)
        && shotOverridesPass;

      if (ownGoalDistance < 155 || emergencyDanger || keeperEmergency) {
        if (keeperEmergency && bestClear) {
          aimPoint = bestClear.point;
          role = "safe-clearance";
          reason = "despeje prioritario del último defensor: alejar la pelota del arco propio";
          prediction.clearanceTarget = bestClear.point;
          prediction.clearanceSpace = Number.isFinite(bestClear.room) ? Math.round(bestClear.room) : 999;
        } else if (safePassOut) {
          aimPoint = bestPass.point;
          role = "danger-pass";
          reason = "salir de la presión con un compañero libre y una línea de pase despejada";
          prediction.receiver = bestPass.receiverId;
        } else if (bestClear) {
          aimPoint = bestClear.point;
          role = "safe-clearance";
          reason = "despejar hacia una zona libre, lejos del propio arco y de los jugadores";
          prediction.clearanceTarget = bestClear.point;
          prediction.clearanceSpace = Number.isFinite(bestClear.room)?Math.round(bestClear.room):999;
        } else {
          aimPoint = {
            x:boundX(ballSoon.x + attack * 210,25),
            y:boundY(ballSoon.y >= 0 ? 145 : -145,17)
          };
          role = "safe-clearance";
          reason = "salir de la zona de peligro hacia delante y a banda";
          prediction.clearanceTarget = aimPoint;
        }
      } else if (shootNow) {
        aimPoint = bestShot.point;
        role = "shooting";
        reason = "oportunidad de remate detectada: "+bestShot.successProbability+"% estimado, línea "+(Number.isFinite(bestShot.lane)?Math.round(bestShot.lane):"libre");
        prediction.shotSuccessProbability = bestShot.successProbability;
      } else if (passIsClearlyBetter) {
        aimPoint = bestPass.point;
        role = bestPass.kind === "bank-pass" ? "bank-passing" : "passing";
        reason = bestPass.requested
          ? "compañero pidió la pelota y el pase supera el 50% de éxito estimado"
          : (bestPass.kind === "center-pass"
            ? "centro al espacio central donde el compañero puede llegar y rematar"
            : bestPass.kind === "space-pass"
              ? "pase adelantado al espacio calculando la carrera del compañero y los defensores"
              : bestPass.kind === "direct-pass"
                ? "pase directo al compañero con línea y recepción seguras"
                : freeRunner ? "compañero adelantado y sin marca: pase al futuro" : "pase con mejor valor que avanzar individualmente");
      } else if (safeAvailablePass && bestPass.score > 48) {
        aimPoint = bestPass.point;
        role = bestPass.kind === "bank-pass" ? "bank-passing" : "passing";
        reason = "conservar la posesión con una opción que supera el 50% de éxito estimado";
      } else {
        const dribbleOptions = [];
        // Search a wider fan of carries/cuts, then choose the path with the safest exit.
        for (const angle of [-1.38,-1.18,-0.98,-0.80,-0.62,-0.46,-0.30,-0.15,0,0.15,0.30,0.46,0.62,0.80,0.98,1.18,1.38]) {
          const d = {x:attack*Math.cos(angle),y:Math.sin(angle)};
          const end = {
            x:boundX(ballSoon.x + d.x * 118,25),
            y:boundY(ballSoon.y + d.y * 118,17)
          };
          const lane = laneSafety(ballSoon, end, 0.34, opponents, ballAt);
          const space = closestDistance(opponents, end, 0.42);
          const nextSpace = closestDistance(opponents, {
            x:boundX(end.x+d.x*52,20),y:boundY(end.y+d.y*52,15)
          },0.58);
          const forward = (end.x - ballSoon.x) * attack;
          const cutAway = opponents.reduce((best,o)=>{
            const rel={x:ballSoon.x-o.pos.x,y:ballSoon.y-o.pos.y};
            return Math.max(best,dot(d,unit(rel.x,rel.y)));
          },-1);
          const score = forward * 0.54 + Math.min(lane.minimum, 125) * 0.88
            + Math.min(space, 145) * 0.7 + Math.min(nextSpace,150) * 0.24
            + cutAway * 18 - (lane.blocked ? 78 : 0);
          dribbleOptions.push({ end, score, lane: lane.minimum });
        }
        dribbleOptions.sort((a, b) => b.score - a.score);
        const bestCarry = dribbleOptions[0];

        let bestSelfPass = null;
        const nearestDefender = opponents.reduce((best,o) =>
          Math.min(best,dist(o.pos,ballSoon)),Infinity);
        const frontDefenderDistance = opponents.reduce((best,o) => {
          const forward=(o.pos.x-ballSoon.x)*attack;
          return forward>-8&&forward<125?Math.min(best,dist(o.pos,ballSoon)):best;
        },Infinity);
        // 1v1 skill layer inspired by HaxballGym's self-play approach:
        // evaluate deceptive lateral exits against the defender's predicted
        // movement, instead of always selecting the straightest carry.
        let bestFeint = null;
        if (opponents.length >= 1 && frontDefenderDistance < 132
          && own.filter(p => p.id !== selfId).every(p => dist(p.pos, ballSoon) > 88)) {
          const defender = opponents[0];
          const defenderNow = defender.pos;
          const defenderSoon = predictPlayer(defender, 0.22);
          const defenderMotion = unit(defenderSoon.x - defenderNow.x, defenderSoon.y - defenderNow.y);
          for (const side of [-1, 1]) {
            for (const length of [82, 108, 132]) {
              const exitDirection = unit(attack * 0.76, side * 0.66);
              const exit = {
                x: boundX(ballSoon.x + exitDirection.x * length, 25),
                y: boundY(ballSoon.y + exitDirection.y * length, 18)
              };
              const fakeDirection = unit(attack * 0.92, -side * 0.38);
              const fakePoint = {
                x: boundX(ballSoon.x + fakeDirection.x * 34, 24),
                y: boundY(ballSoon.y + fakeDirection.y * 34, 18)
              };
              const flight = estimateKickFlight(length, ballVelocity, exitDirection, ballPhysics);
              const lane = laneSafety(ballSoon, exit, flight, opponents, ballAt);
              const exitSpace = closestDistance(opponents, exit, flight + 0.12);
              const predictedDefender = predictPlayer(defender, flight);
              const defenderToExit = dist(predictedDefender, exit);
              const defenderCommit = dot(defenderMotion, unit(fakePoint.x - defenderNow.x, fakePoint.y - defenderNow.y));
              const forward = (exit.x - ballSoon.x) * attack;
              const score = Math.min(lane.minimum, 140) * 0.92
                + Math.min(exitSpace, 170) * 0.92
                + Math.min(defenderToExit, 180) * 0.58
                + Math.min(forward, 150) * 0.30
                + Math.max(0, defenderCommit) * 24
                - (lane.blocked ? 92 : 0)
                - (exitSpace < 42 ? 72 : 0)
                - length * 0.08;
              if (!bestFeint || score > bestFeint.score) {
                bestFeint = { exit, fakePoint, score, lane: lane.minimum, exitSpace, side, length, blocked: lane.blocked };
              }
            }
          }
        }
        // In 1v1, release a controlled diagonal self-pass when the defender
        // steps into the forward lane instead of repeatedly touching into them.
        if (frontDefenderDistance < 105 && (own.length === 1 || pressure < 92)) {
          for (const angle of [-1.05,-0.88,-0.70,-0.52,-0.35,-0.18,0,0.18,0.35,0.52,0.70,0.88,1.05]) {
            const direction = {x:attack*Math.cos(angle),y:Math.sin(angle)};
            for (const length of [72,98,128]) {
              const end = {
                x:boundX(ballSoon.x+direction.x*length,25),
                y:boundY(ballSoon.y+direction.y*length,17)
              };
              const forward = (end.x-ballSoon.x)*attack;
              if (forward < 24) continue;
              const flight = estimateKickFlight(length, ballVelocity, direction, ballPhysics);
              const lane = laneSafety(ballSoon,end,flight,opponents,ballAt);
              const room = closestDistance(opponents,end,flight+0.12);
              const defenderGap = opponents.reduce((best,o) =>
                Math.min(best,dist(predictPlayer(o,flight+0.12),end)),Infinity);
              const score = Math.min(lane.minimum,130)*0.82
                + Math.min(room,165)*0.82
                + Math.min(defenderGap,170)*0.36
                + Math.min(forward,130)*0.28
                - length*0.12
                - (lane.blocked?95:0)
                - (room<48?70:0);
              if (!bestSelfPass || score > bestSelfPass.score) {
                bestSelfPass={end,score,lane:lane.minimum,room,forward,length,blocked:lane.blocked};
              }
            }
          }
        }
        let wallSelfPass = null;
        const nearestMateToBall=own.filter(p=>p.id!==selfId)
          .reduce((best,p)=>Math.min(best,dist(p.pos,ballSoon)),Infinity);
        // Dynamic wall-run: works in 1v1 through 4v4, but avoid stealing a
        // teammate's nearby possession or sending the ball into a crowded lane.
        if (frontDefenderDistance < 132 && nearestMateToBall > 72) {
          const wallY=Math.max(52,activeBounds.halfY-13);
          for (const wall of [-wallY,wallY]) {
            const wallPoint={x:boundX(ballSoon.x+attack*Math.min(105,activeBounds.halfX*0.22),60),y:wall};
            const landing={x:boundX(ballSoon.x+attack*Math.min(185,activeBounds.halfX*0.38),35),y:boundY(wall>0?ballSoon.y-62:ballSoon.y+62,25)};
            const flight=estimateKickFlight(dist(ballSoon,landing),ballVelocity,unit(landing.x-ballSoon.x,landing.y-ballSoon.y),ballPhysics);
            const lane=laneSafety(ballSoon,wallPoint,flight*0.72,opponents,ballAt);
            const landingRoom=closestDistance(opponents,landing,flight);
            const score=Math.min(lane.minimum,120)*0.8+Math.min(landingRoom,170)*0.95
              +(landing.x-ballSoon.x)*attack*0.22-(lane.blocked?105:0)
              -(landingRoom<48?85:0);
            if(!wallSelfPass||score>wallSelfPass.score)wallSelfPass={wallPoint,landing,score,lane,landingRoom};
          }
        }
        const oneVsOneEscape = own.length === 1
          && frontDefenderDistance < 92
          && bestSelfPass && bestSelfPass.room > 56 && bestSelfPass.lane > 24;
        const directSelfPassGood=bestSelfPass&&!bestSelfPass.blocked
          && bestSelfPass.room>58&&bestSelfPass.lane>28;
        const smartFeintGood = bestFeint && !bestFeint.blocked
          && bestFeint.lane > 25 && bestFeint.exitSpace > 54
          && bestFeint.score > bestCarry.score + 22
          && (!bestSelfPass || bestFeint.score > bestSelfPass.score + 8);
        let feintSequence = feintSequenceMemory.get(slotKey);
        if (feintSequence && slotNow - feintSequence.startedAt > 520) {
          feintSequenceMemory.delete(slotKey);
          feintSequence = null;
        }
        if (smartFeintGood && !feintSequence) {
          feintSequence = {
            startedAt: slotNow,
            fakePoint: bestFeint.fakePoint,
            exit: bestFeint.exit,
            side: bestFeint.side,
            space: bestFeint.exitSpace
          };
          feintSequenceMemory.set(slotKey, feintSequence);
        }
        if (feintSequence) {
          const phase = slotNow - feintSequence.startedAt;
          if (phase < 115) {
            aimPoint = feintSequence.fakePoint;
            role = "feint-fake";
            reason = "primer movimiento del amague: vender la salida hacia un lado";
          } else {
            aimPoint = feintSequence.exit;
            role = "feint-exit";
            reason = "cambio de dirección después del amague para superar al defensor";
          }
          prediction.feintExit = feintSequence.exit;
          prediction.feintSide = feintSequence.side;
          prediction.feintPhase = phase < 115 ? "fake" : "exit";
          prediction.feintSpace = Math.round(feintSequence.space);
        } else if (directSelfPassGood
          && (bestSelfPass.score > bestCarry.score + 8 || oneVsOneEscape)) {
          aimPoint = bestSelfPass.end;
          role = "self-pass";
          reason = "toque corto al espacio libre y carrera para superar al defensor sin perder el control";
          prediction.selfPassTarget = bestSelfPass.end;
          prediction.selfPassSpace = Math.round(bestSelfPass.room);
        } else if(wallSelfPass&&!wallSelfPass.lane.blocked&&wallSelfPass.landingRoom>72
          && wallSelfPass.score>bestCarry.score+12) {
          aimPoint=wallSelfPass.wallPoint;
          role="wall-self-pass";
          reason="autopase contra la pared para rodear al defensor y recuperar la pelota";
          prediction.selfPassTarget=wallSelfPass.landing;
          prediction.selfPassSpace=Math.round(wallSelfPass.landingRoom);
        } else {
          aimPoint = bestCarry.end;
          role = "dribbling";
          reason = "conducir y esquivar al defensor por el carril con más espacio";
        }
        planCount += dribbleOptions.length + (bestSelfPass ? 39 : 0) + (bestFeint ? 12 : 0) + (wallSelfPass ? 2 : 0);
      }

      // Safety guard: near our own goal, never deliberately kick back toward it.
      // Replace a backward aim with a forward clearance into open central space.
      const ownGoalwardAim = (aimPoint.x - ball.x) * attack < -12;
      if (ownGoalDepth < 250 && ownGoalwardAim) {
        aimPoint = {
          x: boundX(ball.x + attack * 220, 25),
          y: boundY(ball.y === 0 ? 0 : -Math.sign(ball.y) * Math.min(105, activeBounds.halfY * 0.52), 18)
        };
        role = "own-goal-clear";
        reason = "despeje de seguridad: no devolver la pelota hacia el propio arco";
      }

      // Do not collide/body the defender. Get to the correct side of the ball
      // so the kick impulse sends it toward the chosen target.
      const aim = unit(aimPoint.x - ball.x, aimPoint.y - ball.y);
      const playerToBall = unit(ball.x - mine.x, ball.y - mine.y);
      const alignment = dot(playerToBall, aim);
      const playerBallDistance = dist(mine, ball);
      const behindBall = {
        x: ball.x - aim.x * 31,
        y: ball.y - aim.y * 31
      };
      const deliberateKick = [
        "shooting","passing","bank-passing","danger-pass",
        "safe-clearance","defensive-clearance","own-goal-clear",
        "self-pass","wall-self-pass"
      ].includes(role);
      const contactDistance = role === "shooting" ? 46
        : (role === "passing" || role === "bank-passing" || role === "danger-pass") ? 43 : 42;
      const alignmentThreshold = role === "shooting" ? 0.24
        : (role === "passing" || role === "bank-passing" || role === "danger-pass") ? 0.32
        : 0.34;
      if (playerBallDistance < contactDistance && alignment > alignmentThreshold) {
        // A kick is only sent for a selected shot/pass/clearance. Every one of
        // those roles must be allowed to execute its chosen action; previously
        // clearances and self-passes were planned but never actually kicked.
        const kickFlight = estimateKickFlight(dist(ball, aimPoint), ballVelocity, unit(aimPoint.x-ball.x, aimPoint.y-ball.y), ballPhysics);
        const selectedBankWall = role === "shooting"
          ? (bestShot && bestShot.bankWall)
          : (role === "bank-passing" && bestPass ? bestPass.bankWall : null);
        const kickLane = laneSafety(ball, aimPoint, kickFlight, opponents, ballAt, selectedBankWall);
        const minimumLane = role === "shooting" ? 9
          : (role === "passing" || role === "bank-passing" || role === "danger-pass") ? 10 : 7;
        const clearKickLane = !kickLane.blocked && kickLane.minimum > minimumLane;
        const viableShotThroughTraffic = role === "shooting" && bestShot
          && bestShot.successProbability >= 64 && kickLane.minimum > 13;
        if (deliberateKick && (clearKickLane || viableShotThroughTraffic)) {
          kick = true;
          target = { x: ball.x + aim.x * 95, y: ball.y + aim.y * 95 };
        } else {
          kick = false;
          target = behindBall;
        }
      } else {
        target = behindBall;
        if (playerBallDistance > 95) {
          target = { x: ballSoon.x - aim.x * 28, y: ballSoon.y - aim.y * 28 };
        }
      }
      if (role === "passing" || role === "bank-passing" || role === "danger-pass") {
        prediction.receiver = bestPass && bestPass.receiverId;
        prediction.passType = bestPass && bestPass.kind;
        prediction.passRequested = Boolean(bestPass && bestPass.requested);
        prediction.passSuccessProbability = bestPass && bestPass.successProbability;
        prediction.passReceiverEta = bestPass && Number(bestPass.receiverEta.toFixed(2));
      }
      if (role === "shooting") {
        prediction.shotTarget = bestShot?.goalPoint || aimPoint;
        prediction.shotAimPoint = aimPoint;
        prediction.shotType = bestShot?.type || "direct-shot";
        prediction.shotSuccessProbability = bestShot?.successProbability ?? null;
      }
      prediction.cornerZone = cornerZone;
      prediction.possessionIntent = ["dribbling","self-pass","wall-self-pass","feint-fake","feint-exit"].includes(role);
    } else if (teammateHasBall) {
      // If the carrier has played a pass toward us, receive it instead of
      // continuing to run away into a support lane. Require a real forward
      // ball trajectory and a reachable intercept before changing role.
      const receiver = own.find(p => String(p.id) === String(selfId));
      const incoming = chooseInterceptPoint(receiver, [0.05,0.09,0.14,0.20,0.28,0.38,0.52]);
      const toSelf = unit(mine.x - ball.x, mine.y - ball.y);
      const ballSpeed = Math.hypot(ballVelocity.x, ballVelocity.y);
      const towardSelf = dot(ballVelocity, toSelf);
      const receiverCanReach = incoming && incoming.time <= 0.52
        && incoming.arrival <= incoming.time + 0.12
        && incoming.rivalArrival > incoming.arrival + 0.035;
      const receiveLane = incoming ? laneSafety(ball, incoming.point,
        Math.max(0.08, incoming.time), opponents, ballAt) : null;
      const clearReceive = receiverCanReach && receiveLane
        && !receiveLane.blocked && receiveLane.minimum > 24
        && ballSpeed > 72 && towardSelf > 38;
      if (clearReceive) {
        target = incoming.point;
        role = "receiving-pass";
        reason = "atacar la trayectoria del pase y ofrecer una recepción alcanzable, sin esquivar la pelota";
        prediction.receivePoint = incoming.point;
        prediction.receiveTime = Number(incoming.time.toFixed(2));
      } else {
        target = chooseSupportSpot(rank);
        role = "support-run";
        reason = "desmarque lateral: ofrecer línea de pase sin cruzarse delante del portador ni bloquear el remate";
      }
      planCount = 7;
    } else if (theyHaveBall || opponentFirst) {
      if (own.length === 1) {
        // In 1v1 the only defender must actively track the attacker and ball.
        // Keep a goal-side approach, then increase pressure as the attacker
        // approaches shooting range or separates the ball from their body.
        const carrier = owner && owner.team !== team ? owner : threatPlayer;
        const bodyNow = carrier ? carrier.pos : threatPos;
        const bodyFuture = carrier ? predictPlayer(carrier, 0.16) : threatPos;
        const attackerBallGap = dist(bodyNow, ballSoon);
        const attackerGoalDistance = dist(bodyFuture, ourGoal);
        const ballGoalDistance = dist(ballSoon, ourGoal);
        const attackerVelocity = carrier ? safeVelocity(carrier.velocity) : {x:0,y:0};
        const attackerTowardGoal = dot(attackerVelocity, {x:-attack,y:0});
        const attackerFacingGoal = attackerTowardGoal > 24;
        const shotRange = attackerGoalDistance < 270 || ballGoalDistance < 245;
        const immediateThreat = shotRange && (attackerFacingGoal || attackerBallGap < 42);
        const myBallDistance = dist(mine, ballSoon);
        const ballLoose = attackerBallGap > 38;
        // In 1v1, protecting the direct route to goal takes priority over
        // chasing a ball that is still controlled near our goal. Only step
        // out when the attacker is farther away or the ball is clearly loose.
        const emergencyLooseRecovery = ballLoose && myBallDistance < 48;
        const canWinBall = emergencyLooseRecovery
          || (attackerGoalDistance > 185 && myBallDistance < 42
            && attackerBallGap > 48);
        const pressureLevel = immediateThreat ? "full"
          : (canWinBall && attackerGoalDistance > 185 ? "high" : "contain");

        // Permanent 1v1 goal-side rule: ERV first occupies the direct lane
        // between the carrier and the centre of its own goal. It never dives
        // past the carrier just because the ball is nearby.
        const linePoint = lerp(ourGoal, bodyFuture, 0.60);
        // Close the gap instead of retreating toward the goal line. ERV keeps
        // its body between the attacker and goal, but actively walks up to contest.
        const goalSideOffset = clamp(attackerGoalDistance * 0.16, 24, 58);
        const bodyGoalSide = {
          x: bodyFuture.x - attack * goalSideOffset,
          y: clamp(linePoint.y * 0.72 + bodyFuture.y * 0.12,
            -activeBounds.goalHalf - 36, activeBounds.goalHalf + 36)
        };
        const ballChallenge = {
          x: ballSoon.x - attack * 22,
          y: ballSoon.y * 0.88
        };
        // Press the carrier even while they still control the ball. The target
        // stays goal-side (never crosses the attacker), but closes to tackling
        // distance instead of waiting passively beside the goal.
        const blend = immediateThreat ? 0.28 : (canWinBall ? 0.82 : 0.64);
        target = {
          x: bodyGoalSide.x * (1 - blend) + ballChallenge.x * blend,
          y: bodyGoalSide.y * (1 - blend) + ballChallenge.y * blend
        };
        const carrierGoalSideLimit = bodyFuture.x - attack * 22;
        if ((target.x - carrierGoalSideLimit) * attack > 0) {
          target.x = carrierGoalSideLimit;
        }
        target.x = boundX(target.x, 24);
        target.y = boundY(target.y, 18);

        role = canWinBall ? "1v1-controlled-press"
          : (immediateThreat ? "1v1-shot-lane" : "1v1-active-press");
        reason = canWinBall
          ? "1v1: presionar y disputar la pelota desde el lado del arco"
          : (immediateThreat
            ? "1v1: cerrar el ángulo de remate sin quedarse pegado a la línea"
            : "1v1: acercarse al portador para forzar el error, manteniendo la cobertura del arco");
        prediction.pressureLevel = pressureLevel;
        prediction.attackerBallGap = Math.round(attackerBallGap);
        prediction.attackerGoalDistance = Math.round(attackerGoalDistance);
        prediction.attackerFacingGoal = attackerFacingGoal;
        prediction.goalSidePoint = bodyGoalSide;
        prediction.ballLoose = ballLoose;
        prediction.canWinBall = canWinBall;
      } else if (goalCoverDuty && dist(mine, ball) > 42 && !selfCanSave) {
        // Keep the last defender goal-side and shade toward the predicted shot lane.
        // Shadow the attacker from the goal side. Do not retreat onto the
        // goal line or stand behind the carrier: occupy the shooting lane
        // between the carrier and our goal, adjusting laterally to their path.
        const carrierPoint = owner && owner.team !== team
          ? predictPlayer(owner, 0.20)
          : threatPos;
        const goalSideOffset = own.length === 2
          ? clamp(dist(carrierPoint, ourGoal) * 0.12, 28, 52)
          : clamp(dist(carrierPoint, ourGoal) * 0.24, 48, 104);
        const coverPoint = {
          x: carrierPoint.x - attack * goalSideOffset,
          y: carrierPoint.y * 0.38
        };
        const coverY = ownGoalIncoming && ownGoalHitPoint
          ? ownGoalHitPoint.y * 0.72
          : coverPoint.y;
        target = {
          x: boundX(coverPoint.x, 24),
          y: boundY(clamp(coverY, -activeBounds.goalHalf - 28, activeBounds.goalHalf + 28), 18)
        };
        role = "goal-cover";
        reason = opponentShotThreat
          ? "bloquear el ángulo directo al arco sin abandonar la portería"
          : "guardar el arco; el defensor asignado sale a presionar";
      } else if (shouldPress) {
        // Stable defender: track both the carrier's body and the ball instead
        // of repeatedly switching between distant interception forecasts.
        const carrier = owner && owner.team !== team ? owner : threatPlayer;
        const body = carrier ? predictPlayer(carrier, 0.12) : threatPos;
        const bodyVelocity = carrier ? safeVelocity(carrier.velocity) : {x:0,y:0};
        const gap = dist(body, ballSoon);
        const ballToBody = unit(body.x - ballSoon.x, body.y - ballSoon.y);
        const myDistanceToBall = dist(mine, ballSoon);
        const myDistanceToBody = dist(mine, body);
        const rivalBallSpeed = Math.hypot(safeVelocity(ballVelocity).x, safeVelocity(ballVelocity).y);
        const carrierMoving = Math.hypot(bodyVelocity.x, bodyVelocity.y) > 18;
        const looseBall = gap > 43 || (gap > 31 && rivalBallSpeed > 95);
        const stealReachable = myDistanceToBall < 92
          && (looseBall || (gap > 48 && myDistanceToBall < 42));
        const pressOffset = own.length === 2
          ? clamp(dist(body, ourGoal) * 0.12, 18, 42)
          : clamp(dist(body, ourGoal) * 0.20, 28, 72);
        const goalSide = {
          x: body.x - attack * pressOffset,
          y: body.y * 0.72 + (ballSoon.y - body.y) * 0.18
        };
        const ballSide = {
          x: ballSoon.x - attack * 20,
          y: ballSoon.y * 0.78 + body.y * 0.22
        };
        // Stay goal-side and keep the carrier in front. Only attack the ball
        // decisively when it is separated and our arrival window is favourable.
        target = stealReachable
          ? {x: ballSoon.x - attack * 18, y: ballSoon.y * 0.86 + body.y * 0.14}
          : {
              x: goalSide.x * (own.length === 2 ? 0.55 : 0.72)
                + ballSide.x * (own.length === 2 ? 0.45 : 0.28),
              y: goalSide.y * 0.72 + ballSide.y * 0.28
            };
        target.x = boundX(target.x, 24);
        target.y = boundY(target.y, 18);
        role = stealReachable ? "ball-winning-press" : "carrier-shadow";
        reason = stealReachable
          ? "robar: pelota separada y llegada favorable; atacar el balón sin perder de vista al rival"
          : "marcar al poseedor desde el lado del arco, siguiendo cuerpo y pelota sin entrar en un vaivén";
        prediction.carrierId = carrier?.id ?? null;
        prediction.carrierBody = body;
        prediction.carrierBallGap = Math.round(gap);
        prediction.ballLoose = looseBall;
        prediction.stealReachable = stealReachable;
        prediction.carrierMoving = carrierMoving;
        prediction.pressTarget = target;
        if (stealReachable && myDistanceToBall < 44) {
          const clear = safeClearanceCandidates(ball)[0];
          const clearTarget = clear?.point || {
            x:boundX(ball.x + attack * 205,25),
            y:boundY(ball.y + (ball.y >= 0 ? -135 : 135),17)
          };
          aimPoint = clearTarget;
          const aim = unit(clearTarget.x-ball.x, clearTarget.y-ball.y);
          if (dot(unit(ball.x-mine.x), aim) > 0.34) {
            kick = true;
            target = {x:ball.x+aim.x*78,y:ball.y+aim.y*78};
            role = "defensive-clearance";
            reason = "recuperación conseguida: despejar a espacio libre";
          }
          prediction.clearanceTarget = clearTarget;
        }
      } else {
        // After losing possession, recover goal-side first. Only step out when
        // the carrier is close enough or the passing lane can be intercepted.
        const threats = opponents.map(opponent => {
          const future = predictPlayer(opponent, 0.38);
          const goalThreat = 1 / (42 + dist(future, ourGoal));
          const progress = (future.x - ourGoal.x) * attack;
          const unmarked = closestDistance(own.filter(p => p.id !== selfId), future, 0.25);
          const carrierBonus = owner && owner.id === opponent.id ? 38 : 0;
          return { opponent, future, score: goalThreat * 2700 + progress * 0.32 - unmarked * 0.10 + carrierBonus };
        }).sort((a, b) => b.score - a.score);
        const mark = threats[Math.min(Math.max(0,rank-1), threats.length-1)];
        const carrier = owner && owner.team !== team ? owner : (mark && mark.opponent);
        const carrierFuture = carrier ? predictPlayer(carrier,0.24) : ballSoon;
        const carrierDistance = dist(mine,carrierFuture);
        const goalSidePoint = carrier
          ? lerp(carrierFuture,ourGoal,0.30)
          : {x:ballSoon.x-attack*95,y:ballSoon.y*0.55};
        const laneThreat = carrier ? laneSafety(carrierFuture,ourGoal,0.35,[],ballAt) : {minimum:0};
        const canPressSafely = carrier && carrierDistance < 118
          && (!isLastDefender || carrierDistance < 62 || laneThreat.minimum < 28);
        if(canPressSafely){
          target={x:carrierFuture.x-attack*24,y:boundY(carrierFuture.y,25)};
          role="pressing";
          reason="presionar al poseedor cuando la distancia permite recuperar sin regalar el arco";
        }else{
          target={
            x:boundX(goalSidePoint.x,35),
            y:boundY(goalSidePoint.y,25)
          };
          role="covering-lane";
          reason="perdió la pelota: recuperar posición entre el rival y el arco y cerrar su avance";
        }
      }
      planCount = 6;
    } else {
      if (rank === 0) {
        // The first defender must engage the live ball, not chase a distant
        // long-horizon forecast that may be invalidated by the next touch.
        const bestIntercept = chooseInterceptPoint(own[0],
          [0.03,0.06,0.10,0.14,0.18,0.24,0.32,0.42,0.55]);
        const chosenPoint = bestIntercept ? bestIntercept.point : ballNow;
        const chosenTime = bestIntercept ? bestIntercept.time : 0;
        const forecastDrift = dist(chosenPoint, ballNow);
        const ballSpeed = Math.hypot(ballVelocity.x, ballVelocity.y);
        target = (forecastDrift > 105 || (ballSpeed < 95 && chosenTime > 0.24))
          ? ballNow : chosenPoint;
        role = "direct-ball-press";
        reason = "jugador más cercano: atacar la pelota actual o una intercepción cercana; no perseguir pronósticos lejanos";
        if (bestIntercept) {
          prediction.interceptTime = Number(chosenTime.toFixed(2));
          prediction.interceptMargin = Number(bestIntercept.margin.toFixed(2));
          prediction.interceptRivalArrival = Number(bestIntercept.rivalArrival.toFixed(2));
        }
        prediction.forecastDrift = Math.round(forecastDrift);
      } else {
        target = chooseSupportSpot(rank);
        role = "supporting";
        reason = "abrir una línea de pase y evitar amontonarse";
      }
      planCount = 7;
    }

    target = {
      x: boundX(target.x, 10),
      y: boundY(target.y, 10)
    };

    const lookTime = clamp(ownEta[0] ? ownEta[0].eta : 0.24, 0.08, 0.6);
    prediction.lookPoint = ballAt(lookTime);
    prediction.lookFrom = {x:mine.x,y:mine.y};
    prediction.lookVector = unit(prediction.lookPoint.x-mine.x,prediction.lookPoint.y-mine.y);
    prediction.lookAngle = Math.atan2(prediction.lookVector.y,prediction.lookVector.x);
    prediction.lookTime = Number(lookTime.toFixed(2));
    prediction.ballTrail = [{t:0,pos:ball}, ...[0.06,0.12,0.18].map(t=>({t,pos:ballAt(t)}))];
    prediction.exactPhysics = ballSamples.length >= 1;
    prediction.opponentShotThreat = opponentShotThreat;
    prediction.openGoalLane = openGoalLane;
    prediction.ownGoalIncoming = ownGoalIncoming;
    prediction.ownGoalHitTime = Number.isFinite(ownGoalHitTime)?Number(ownGoalHitTime.toFixed(2)):null;
    prediction.ownGoalHitPoint = ownGoalHitPoint;
    prediction.ownGoalSavePoint = ownGoalSavePoint;
    prediction.ownGoalSaveTime = Number.isFinite(ownGoalSaveTime)?Number(ownGoalSaveTime.toFixed(2)):null;
    prediction.ownGoalSaverId = ownGoalSaver?.player?.id ?? null;
    prediction.selfCanSave = selfCanSave;
    prediction.plannedAlternatives = planCount;
    prediction.pressure = Number.isFinite(pressure) ? Math.round(pressure) : null;
    prediction.bestOwnArrival = ownEta[0] ? Number(ownEta[0].eta.toFixed(2)) : null;
    prediction.bestOpponentArrival = opponentEta[0] ? Number(opponentEta[0].eta.toFixed(2)) : null;

    return {
      target, aimPoint, kick, role, reason, owner, rank,
      teamSize: own.length, opponentCount: opponents.length,
      plannedAlternatives: planCount, prediction
    };
  }

  // Fast inertial steering: keep accelerating toward the target and only
  // counter-steer inside a short arrival zone. The previous stopping-distance
  // estimate was too conservative for live HaxBall velocity samples and made
  // the bot brake dozens of units before reaching its destination.
  function steer(target, position, velocity = {}) {
    const dx = target.x - position.x;
    const dy = target.y - position.y;
    const vx = clamp(Number(velocity.x) || 0, -650, 650) / TICKS_PER_SECOND;
    const vy = clamp(Number(velocity.y) || 0, -650, 650) / TICKS_PER_SECOND;
    const axis = (delta, speed) => {
      const gap = Math.abs(delta);
      const velocity = Math.abs(speed);
      // Cancel residual drift at the target, independently on each axis.
      if (gap < 2.5) {
        if (velocity < 0.12) return 0;
        return speed > 0 ? -1 : 1;
      }
      const movingToward = delta * speed > 0;
      // Estimate stopping distance from the game's per-tick acceleration and
      // add a small latency buffer. Braking only inside 9 units was too late
      // at high speed and made ERV slide past the ball/target.
      const stoppingDistance = (velocity * velocity) / (2 * PLAYER_ACCEL)
        + velocity * 1.5 + 3.5;
      if (movingToward && velocity > 0.18 && gap <= stoppingDistance) {
        return speed > 0 ? -1 : 1;
      }
      // If momentum points away from the target, accelerate toward it.
      return delta > 0 ? 1 : delta < 0 ? -1 : 0;
    };
    return { x: axis(dx, vx), y: axis(dy, vy) };
  }

  const api = { decide, steer };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (root) root.ERVTactics = api;
})(typeof window !== "undefined" ? window : globalThis);
