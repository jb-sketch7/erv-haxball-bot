# ERV Bot

Autonomous HaxBall client built with [node-haxball](https://github.com/wxyz-abcd/node-haxball).

## Render setup

Create a Node.js Web Service from this repository.

- Build command: `npm install`
- Start command: `npm start`
- Runtime: Node
- Node version: 20 or newer

Environment variables:

| Key | Required | Description |
|---|---:|---|
| `ROOM_ID` | Yes | HaxBall room ID from its room link |
| `BOT_NAME` | No | Name shown in the room; defaults to `ERV` |
| `BOT_AVATAR` | No | Avatar shown in the room; defaults to `17` |
| `BOT_AUTH_KEY` | No | Persistent HaxBall identity key. If omitted, a temporary identity is generated on startup. |

The service exposes `/health` for status checks.

## Current behavior

- Joins a real HaxBall room as a client player.
- Reads live player and ball state.
- Detects red/blue team automatically and follows team changes.
- Chooses between pressing the ball and moving into a support lane.
- Attempts a forward pass when a teammate is available, otherwise shoots toward the opponent's goal.

This is an initial rule-based version, not Titan and not a model with Titan's trained weights. The decision logic will need match testing and tuning across different stadiums.
