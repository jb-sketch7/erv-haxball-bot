const assert = require("node:assert/strict");
const { decide, steer } = require("../public/erv-tactics.js");

function input({ mine, ball, ballVelocity, players, selfId = 1 }) {
  return {
    team: 1,
    selfId,
    mine,
    mineVelocity: { x: 0, y: 0 },
    ball,
    ballVelocity,
    ballPhysics: { kickStrength: 5, damping: 0.99 },
    fieldBounds: { halfX: 420, halfY: 187, goalHalf: 43 },
    ballPredictions: [],
    players
  };
}

const support = decide(input({
  mine: { x: 140, y: 70 },
  ball: { x: 90, y: 0 },
  ballVelocity: { x: 0, y: 0 },
  players: [
    { id: 2, team: 1, pos: { x: 82, y: 0 }, velocity: { x: 0, y: 0 } },
    { id: 3, team: 2, pos: { x: 250, y: 100 }, velocity: { x: 0, y: 0 } },
    { id: 4, team: 2, pos: { x: 300, y: -100 }, velocity: { x: 0, y: 0 } }
  ]
}));
assert.equal(support.role, "support-run", "stationary teammate possession should create a support run");
assert.ok(Math.hypot(support.target.x - 90, support.target.y) > 70,
  "supporter must not crowd the ball carrier");
const laneGap = Math.abs(support.target.y);
assert.ok(laneGap > 35, "supporter must offer a lateral passing lane instead of standing in front of the carrier");

const receive = decide(input({
  mine: { x: 150, y: 0 },
  ball: { x: 0, y: 0 },
  ballVelocity: { x: 180, y: 0 },
  players: [
    { id: 2, team: 1, pos: { x: -15, y: 0 }, velocity: { x: 0, y: 0 } },
    { id: 3, team: 2, pos: { x: 300, y: 110 }, velocity: { x: 0, y: 0 } },
    { id: 4, team: 2, pos: { x: 330, y: -110 }, velocity: { x: 0, y: 0 } }
  ]
}));
assert.equal(receive.role, "receiving-pass",
  "a reachable pass aimed toward ERV must be intercepted rather than dodged");
assert.ok(receive.prediction.receivePoint, "receiving decision must expose an intercept point");
console.log("ERV tactics smoke test passed: non-blocking support and incoming-pass reception.");

const approach = steer({x:100,y:0},{x:0,y:0},{x:0,y:0});
assert.equal(approach.x,1,"accelerate toward a distant target");
const braking = steer({x:8,y:0},{x:0,y:0},{x:420,y:0});
assert.equal(braking.x,-1,"brake before momentum carries the player past a nearby target");
const lateral = steer({x:0,y:100},{x:0,y:0},{x:400,y:0});
assert.equal(lateral.x,-1,"cancel sideways momentum while moving toward a lateral target");
assert.equal(lateral.y,1,"continue accelerating toward the target on the free axis");
console.log("ERV steering smoke test passed: acceleration, predictive braking, and independent-axis control.");

const duel = decide(input({
  mine: { x: -20, y: 0 },
  ball: { x: 0, y: 0 },
  ballVelocity: { x: 0, y: 0 },
  players: [
    { id: 1, team: 1, pos: { x: -20, y: 0 }, velocity: { x: 0, y: 0 } },
    { id: 2, team: 2, pos: { x: 72, y: 0 }, velocity: { x: 0, y: 0 } }
  ]
}));
assert.ok(duel && duel.target && duel.role,
  "1v1 pressure must evaluate feints and self-passes without crashing");
console.log("ERV 1v1 pressure smoke test passed: feint/self-pass candidate evaluation.");

// Possession must remain with our carrier through a close body challenge,
// instead of flipping sides every tick and switching the planner to defense.
const stickyFirst = decide(input({
  mine: {x:-20,y:0}, ball:{x:0,y:0}, ballVelocity:{x:0,y:0},
  players:[{id:2,team:2,pos:{x:90,y:0},velocity:{x:0,y:0}}]
}));
assert.equal(stickyFirst.owner?.id,1,"our bot should own the ball before the challenge");
const stickySecond = decide(input({
  mine: {x:-31,y:0}, ball:{x:0,y:0}, ballVelocity:{x:0,y:0},
  players:[{id:2,team:2,pos:{x:22,y:0},velocity:{x:0,y:0}}]
}));
assert.equal(stickySecond.owner?.id,1,
  "a small distance advantage during body contact must not flip possession to the rival");
assert.ok(["dribbling","self-pass","wall-self-pass","feint-fake","feint-exit","shooting","passing","bank-passing","danger-pass"].includes(stickySecond.role),
  "the carrier must keep an attacking action while a defender is directly in front");
console.log("ERV possession/body-challenge regression passed: no false turnover on close contact.");


// 2v2 defensive roles: when the opponent controls the ball, one bot must
// stay goal-side and cover the keeper lane while the other closes the carrier.
const press2v2 = decide(input({
  selfId: 1,
  mine: { x: 50, y: 0 },
  ball: { x: 100, y: 0 },
  ballVelocity: { x: 0, y: 0 },
  players: [
    { id: 2, team: 1, pos: { x: -320, y: 0 }, velocity: { x: 0, y: 0 } },
    { id: 3, team: 2, pos: { x: 110, y: 0 }, velocity: { x: 0, y: 0 } },
    { id: 4, team: 2, pos: { x: 240, y: 100 }, velocity: { x: 0, y: 0 } }
  ]
}));
assert.ok(["carrier-shadow", "ball-winning-press"].includes(press2v2.role),
  "the closer 2v2 defender must actively pressure the ball carrier across the field");
assert.ok(press2v2.owner, "2v2 pressure decision must identify the rival carrier");
assert.ok(Math.hypot(
  press2v2.target.x - press2v2.owner.future.x,
  press2v2.target.y - press2v2.owner.future.y
) <= 55, "the 2v2 presser must close the carrier instead of leaving a large shooting gap");

const keeper2v2 = decide(input({
  selfId: 2,
  mine: { x: -320, y: 0 },
  ball: { x: 100, y: 0 },
  ballVelocity: { x: 0, y: 0 },
  players: [
    { id: 1, team: 1, pos: { x: 50, y: 0 }, velocity: { x: 0, y: 0 } },
    { id: 3, team: 2, pos: { x: 110, y: 0 }, velocity: { x: 0, y: 0 } },
    { id: 4, team: 2, pos: { x: 240, y: 100 }, velocity: { x: 0, y: 0 } }
  ]
}));
assert.equal(keeper2v2.role, "goal-cover",
  "the second 2v2 defender must cover the goal while the first defender presses");
assert.ok(Math.hypot(
  keeper2v2.target.x - keeper2v2.owner.future.x,
  keeper2v2.target.y - keeper2v2.owner.future.y
) <= 58, "the 2v2 goalkeeper must shade the carrier from closer range");
console.log("ERV 2v2 defensive-role regression passed: one presser, one goal-cover, close body pressure.");


// Attacking-corner finishing must evaluate goal-mouth lanes and publish the
// selected aim/probability instead of firing blindly toward the centre.
const cornerFinish = decide(input({
  mine: { x: 325, y: 150 },
  ball: { x: 350, y: 150 },
  ballVelocity: { x: 0, y: 0 },
  players: [
    { id: 2, team: 2, pos: { x: 405, y: 0 }, velocity: { x: 0, y: 0 } },
    { id: 3, team: 2, pos: { x: 372, y: 80 }, velocity: { x: 0, y: 0 } }
  ]
}));
assert.equal(cornerFinish.role, "shooting",
  "a controlled ball in the attacking corner with a shot route should produce a finish");
assert.equal(cornerFinish.prediction.cornerZone, true,
  "the attacking corner must be recognised as a corner decision zone");
assert.ok(["direct-shot", "bank-shot"].includes(cornerFinish.prediction.shotType),
  "the selected finish must be a scored direct or wall-bank trajectory");
assert.ok(Number.isFinite(cornerFinish.prediction.shotSuccessProbability),
  "the shot evaluator must expose its estimated success score");
assert.ok(cornerFinish.prediction.shotTarget,
  "the shot evaluator must expose the actual goal-mouth target");
console.log("ERV corner-finishing regression passed: shot lane, wall-bank candidate scoring and success estimate.");
