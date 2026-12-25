(function(root) {
  "use strict";
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const unit = (x, y) => {
    const len = Math.hypot(x, y);
    return len > 0.001 ? { x: x / len, y: y / len } : { x: 0, y: 0 };
  };
  const predict = (p, v, seconds) => ({
    x: p.x + v.x * seconds,
    y: p.y + v.y * seconds
  });
  function segmentDistance(p, a, b) {
    const dx = b.x - a.x, dy = b.y - a.y;
    const len2 = dx * dx + dy * dy;
    if (!len2) return dist(p, a);
    const t = clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / len2, 0, 1);
    return dist(p, { x: a.x + t * dx, y: a.y + t * dy });
  }

  function decide(input) {
    const team = input.team;
    const selfId = input.selfId;
    const mine = input.mine;
    const ball = input.ball;
    const ballVelocity = input.ballVelocity || { x: 0, y: 0 };
    const players = Array.isArray(input.players) ? input.players : [];
    const requestedIds = new Set((input.passRequests || []).filter(q => q && q.until > Date.now()).map(q => q.id));
    const attack = team === 1 ? 1 : -1;
    const goalX = Number(input.goalX) || 420;
    const ourGoal = { x: -attack * goalX, y: 0 };
    const theirGoal = { x: attack * goalX, y: 0 };
    const ballFuture = predict(ball, ballVelocity, 0.20);
    const own = [{
      id: selfId, team, pos: mine,
      velocity: input.mineVelocity || { x: 0, y: 0 }
    }];
    const opponents = [];

    for (const p of players) {
      if (!p || !p.pos || !Number.isFinite(p.pos.x) || !Number.isFinite(p.pos.y)) continue;
      if (p.team !== 1 && p.team !== 2) continue;
      if (p.id === selfId) continue;
      const item = {
        id: p.id, team: p.team, pos: p.pos,
        velocity: p.velocity || { x: 0, y: 0 }
      };
      item.future = predict(item.pos, item.velocity, 0.20);
      item.distance = dist(item.future, ballFuture);
      if (item.team === team) own.push(item);
      else opponents.push(item);
    }

    own[0].future = predict(mine, own[0].velocity, 0.20);
    for (const p of own) {
      p.distance = dist(p.future, ballFuture);
    }
    const ownSorted = own.slice().sort((a, b) => a.distance - b.distance);
    const oppSorted = opponents.slice().sort((a, b) => a.distance - b.distance);
    const rank = Math.max(0, ownSorted.findIndex(p => p.id === selfId));
    const closest = [...own, ...opponents].sort((a, b) =>
      dist(a.future || a.pos, ballFuture) - dist(b.future || b.pos, ballFuture)
    )[0];
    const owner = closest && dist(closest.future || closest.pos, ballFuture) < 44 ? closest : null;
    const oursHaveBall = Boolean(owner && owner.team === team);
    const theyHaveBall = Boolean(owner && owner.team !== team);
    const teammateHasBall = oursHaveBall && owner.id !== selfId;
    const pressure = opponents.reduce((m, p) => Math.min(m, dist(p.future, ballFuture)), Infinity);
    const laneClear = (a, b) => opponents.reduce((m, p) =>
      Math.min(m, segmentDistance(p.future, a, b)), Infinity
    );

    let target = { x: ballFuture.x, y: ballFuture.y };
    let aimPoint = theirGoal;
    let kick = false;
    let role = "supporting";

    function supportSpot(supportRank) {
      const candidates = [];
      const lanes = [-1, 1, 0, -1, 1];
      for (let i = 0; i < lanes.length; i++) {
        const y = clamp(ballFuture.y + lanes[i] * (78 + (supportRank % 2) * 30), -148, 148);
        const x = clamp(ballFuture.x + attack * (82 + (supportRank % 3) * 30), -350, 350);
        const spot = { x, y };
        const spaceOpp = opponents.reduce((m, p) => Math.min(m, dist(p.future, spot)), 160);
        const spaceMate = own.filter(p => p.id !== selfId).reduce((m, p) =>
          Math.min(m, dist(p.future, spot)), 180
        );
        const crowd = own.filter(p => p.id !== selfId && dist(p.future, spot) < 65).length;
        const score = Math.min(spaceOpp, 160) * 0.55
          + Math.min(spaceMate, 180) * 0.35
          + (x - ballFuture.x) * attack * 0.10
          - crowd * 34;
        candidates.push({ spot, score });
      }
      candidates.sort((a, b) => b.score - a.score);
      return candidates[0] ? candidates[0].spot : {
        x: ballFuture.x + attack * 95,
        y: clamp(ballFuture.y + 72, -145, 145)
      };
    }

    if (oursHaveBall && owner.id === selfId) {
      const passes = own.filter(p => p.id !== selfId).map(mate => {
        const lead = {
          x: mate.future.x + mate.velocity.x * 0.16,
          y: mate.future.y + mate.velocity.y * 0.16
        };
        const forward = (lead.x - ballFuture.x) * attack;
        const length = dist(ballFuture, lead);
        const clear = laneClear(ballFuture, lead);
        const open = opponents.reduce((v, p) => Math.min(v, dist(p.future, lead)), Infinity);
        const requested = requestedIds.has(mate.id);
        const score = forward * 0.30 + Math.min(clear, 150) * 0.62
          + Math.min(open, 140) * 0.22 - length * 0.11 + (requested ? 125 : 0);
        return { lead, forward, length, clear, open, score, requested, receiverId: mate.id };
      }).filter(p => (p.forward > 24 || p.requested) && p.length > 55 && p.length < 285
        && p.clear > 17 && p.open > 30).sort((a, b) => b.score - a.score);

      const shotOptions = [-34, -17, 0, 17, 34].map(y => ({ x: theirGoal.x, y }));
      const shot = shotOptions.map(point => ({
        point,
        clear: laneClear(ballFuture, point),
        open: opponents.reduce((m, p) => Math.min(m, dist(p.future, point)), Infinity)
      })).map(v => ({ ...v, score: v.clear * 0.72 + Math.min(v.open, 130) * 0.28 }))
        .sort((a, b) => b.score - a.score)[0];

      const goalDistance = dist(ballFuture, theirGoal);
      const ownGoalDistance = dist(ballFuture, ourGoal);
      const shouldShoot = goalDistance < 285 && shot && shot.clear > 19
        && (pressure > 28 || goalDistance < 165);
      const pass = passes[0];
      const shouldPass = pass && !shouldShoot && ((pass.requested && pass.clear > 22 && pass.open > 36)
        || (pass.score > 72 && (pressure < 108 || pass.score > 112)));

      if (shouldShoot) {
        aimPoint = shot.point;
        role = "shooting";
      } else if (shouldPass) {
        aimPoint = pass.lead;
        role = "passing";
      } else {
        const dribbleOptions = [
          { x: attack, y: 0 },
          { x: attack * 0.91, y: -0.42 },
          { x: attack * 0.91, y: 0.42 },
          { x: attack * 0.72, y: -0.70 },
          { x: attack * 0.72, y: 0.70 }
        ].map(v => {
          const d = unit(v.x, v.y);
          const end = { x: ballFuture.x + d.x * 118, y: ballFuture.y + d.y * 118 };
          const clear = laneClear(ballFuture, end);
          const open = opponents.reduce((m, p) => Math.min(m, dist(p.future, end)), 120);
          return { end, score: d.x * attack * 88 + Math.min(clear, 100) * 0.55
            + Math.min(open, 120) * 0.48 };
        }).sort((a, b) => b.score - a.score);
        aimPoint = dribbleOptions[0].end;
        role = pressure < 52 ? "shielding" : "dribbling";
        if (ownGoalDistance < 180) {
          aimPoint = {
            x: ballFuture.x + attack * 150,
            y: ballFuture.y >= 0 ? -155 : 155
          };
          role = "clearing-danger";
        }
      }

      const aim = unit(aimPoint.x - ballFuture.x, aimPoint.y - ballFuture.y);
      const toBall = unit(ball.x - mine.x, ball.y - mine.y);
      const alignment = toBall.x * aim.x + toBall.y * aim.y;
      const behind = { x: ball.x - aim.x * 24, y: ball.y - aim.y * 24 };
      const playerBallDistance = dist(mine, ball);
      if (playerBallDistance < 40 && (alignment > 0.42 || playerBallDistance < 13)) {
        kick = true;
        target = { x: ballFuture.x + aim.x * 90, y: ballFuture.y + aim.y * 90 };
      } else if (playerBallDistance < 55 && alignment <= 0.42) {
        target = behind;
      } else {
        target = { x: ballFuture.x - aim.x * 20, y: ballFuture.y - aim.y * 20 };
      }
    } else if (teammateHasBall) {
      target = supportSpot(rank);
      role = rank === 1 ? "support-run" : "open-passing-lane";
    } else if (theyHaveBall || (!owner && oppSorted.length)) {
      if (rank === 0) {
        const threat = owner && owner.team !== team ? owner : oppSorted[0];
        if (threat) {
          const towardGoal = unit(ourGoal.x - threat.future.x, ourGoal.y - threat.future.y);
          const bodySpot = {
            x: threat.future.x + towardGoal.x * 34,
            y: threat.future.y + towardGoal.y * 34
          };
          target = dist(mine, threat.future) < 92 ? bodySpot : {
            x: ballFuture.x + ballVelocity.x * 0.10,
            y: ballFuture.y + ballVelocity.y * 0.10
          };
          role = dist(mine, threat.future) < 78 ? "bodying" : "pressing";
          kick = dist(mine, ball) < 38 && dist(mine, threat.future) < 48;
        } else {
          target = ballFuture;
          role = "pressing";
        }
      } else if (opponents.length) {
        const threats = opponents.slice().sort((a, b) =>
          (dist(a.future, ourGoal) * 0.60 + dist(a.future, ballFuture) * 0.40)
          - (dist(b.future, ourGoal) * 0.60 + dist(b.future, ballFuture) * 0.40)
        );
        const mark = threats[Math.min(rank - 1, threats.length - 1)];
        if (mark) {
          const towardGoal = unit(ourGoal.x - mark.future.x, ourGoal.y - mark.future.y);
          target = {
            x: mark.future.x + towardGoal.x * 58,
            y: mark.future.y + towardGoal.y * 58
          };
          role = "marking";
        } else {
          target = { x: ballFuture.x - attack * 72, y: ballFuture.y * 0.55 };
          role = "covering";
        }
      }
    } else if (!owner) {
      if (rank === 0) {
        target = {
          x: ballFuture.x - ballVelocity.x * 0.08,
          y: ballFuture.y - ballVelocity.y * 0.08
        };
        role = "intercepting";
      } else {
        target = supportSpot(rank);
        role = "supporting";
      }
    } else {
      target = supportSpot(rank);
      role = "covering";
    }

    target = {
      x: clamp(target.x, -390, 390),
      y: clamp(target.y, -178, 178)
    };
    return { target, aimPoint, kick, role, owner, rank, teamSize: own.length, opponentCount: opponents.length };
  }

  const api = { decide };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (root) root.ERVTactics = api;
})(typeof window !== "undefined" ? window : globalThis);
