"""Public-observation tensor encoder, action masking, and frame-stacking wrappers.

Strictly operates on public agent observations emitted by the authoritative Rust
sensor boundary. Never accesses privileged evaluator metrics or world snapshots.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from .action_candidates import BASIC_ACTIONS, public_action_candidates
from .schemas import ActionRequest
from .slam_memory import EgocentricSLAMConfig, EgocentricSLAMMemory

NUM_DISCRETE_ACTIONS = 9
_FACING_TO_INDEX: dict[str, int] = {
    "north": 0,
    "south": 1,
    "east": 2,
    "west": 3,
}
_BASIC_SLOTS = {(action.type, action.direction): index for index, action in enumerate(BASIC_ACTIONS)}
OPEN_ACTION_INDEX = 6
PICKUP_ACTION_INDEX = 7
USE_ITEM_ACTION_INDEX = 8

NUM_SCALAR_FEATURES = 10
NUM_GRID_CHANNELS = 7


def action_to_discrete_index(action: ActionRequest) -> int:
    """Map a typed public ActionRequest to its canonical discrete slot [0, 8]."""
    slot = _BASIC_SLOTS.get((action.type, action.direction))
    if slot is not None and action.target_id is None and action.item_id is None and action.message is None:
        return slot
    if action.type == "open" and action.target_id:
        return OPEN_ACTION_INDEX
    if action.type == "pickup" and action.item_id:
        return PICKUP_ACTION_INDEX
    if action.type == "use_item" and action.item_id:
        return USE_ITEM_ACTION_INDEX
    raise ValueError("action is outside the canonical discrete action set")


def discrete_action_candidates(observation: dict[str, Any]) -> list[tuple[int, ActionRequest]]:
    """Return (slot_index, ActionRequest) pairs for locally plausible public actions."""
    return [(action_to_discrete_index(action), action) for action in public_action_candidates(observation)]


_MOVE_DIRECTION_DELTAS: dict[str, tuple[int, int]] = {
    "north": (0, -1),
    "south": (0, 1),
    "east": (1, 0),
    "west": (-1, 0),
}


def _blocked_relative_moves(observation: dict[str, Any]) -> set[str]:
    """Identify move directions directly blocked by an adjacent observed wall or closed door.

    Operates strictly on public ``visible_cells``; unobserved cells are treated
    as passable so partial observability is never violated.
    """
    cells: dict[tuple[int, int], dict[str, Any]] = {}
    for cell in observation.get("visible_cells", []):
        if not isinstance(cell, dict):
            continue
        rel = cell.get("relative_position", {})
        if isinstance(rel, dict) and isinstance(rel.get("x"), int) and isinstance(rel.get("y"), int):
            cells[(rel["x"], rel["y"])] = cell
    blocked: set[str] = set()
    for direction, delta in _MOVE_DIRECTION_DELTAS.items():
        adj = cells.get(delta)
        if adj is None:
            continue
        if adj.get("terrain") == "wall":
            blocked.add(direction)
            continue
        entities = adj.get("entities", [])
        if isinstance(entities, list) and any(
            isinstance(e, dict) and e.get("type") == "door" and e.get("state") != "open" for e in entities
        ):
            blocked.add(direction)
    return blocked


def discrete_action_mask(observation: dict[str, Any], *, mask_blocked_moves: bool = True) -> np.ndarray:
    """Return a float32 mask of shape (NUM_DISCRETE_ACTIONS,) with 1.0 for valid slots."""
    mask = np.zeros(NUM_DISCRETE_ACTIONS, dtype=np.float32)
    blocked = _blocked_relative_moves(observation) if mask_blocked_moves else set()
    for index, action in discrete_action_candidates(observation):
        if action.type == "move" and action.direction in blocked:
            continue
        mask[index] = 1.0
    if not np.any(mask):
        mask[5] = 1.0  # fallback to wait if observation lists no allowed actions
    return mask


def resolve_discrete_action(observation: dict[str, Any], action_index: int) -> ActionRequest:
    """Resolve a discrete action slot into a concrete public ActionRequest."""
    candidates = discrete_action_candidates(observation)
    for index, action in candidates:
        if index == action_index:
            return action
    if candidates:
        return candidates[0][1]
    return ActionRequest(type="wait")


@dataclass(frozen=True)
class ObservationEncoderConfig:
    """Configuration for fixed-shape public observation encoding."""

    grid_radius: int = 3
    max_status_effects: int = 4
    clip_value: float | None = 1.0

    def __post_init__(self) -> None:
        if self.grid_radius < 1 or self.grid_radius > 16:
            raise ValueError("grid_radius must be between 1 and 16")
        if self.max_status_effects < 1:
            raise ValueError("max_status_effects must be positive")
        if self.clip_value is not None and self.clip_value <= 0:
            raise ValueError("clip_value must be positive when set")


class ObservationEncoder:
    """Deterministic normalizer mapping public observations to fixed float32 arrays.

    Output vector layout (all values normalized to [0.0, 1.0]):
      - 10 scalar features:
          [health/100, energy/100, hydration/100, inventory_ratio,
           has_key_item, status_effect_ratio, facing_onehot(4)]
      - 7 x H x W egocentric local grid channels (H = W = 2 * grid_radius + 1):
          0: visible_mask
          1: wall
          2: floor
          3: item
          4: door_or_container (1.0 locked/closed, 0.5 open)
          5: hazard (1.0 active, 0.25 inactive)
          6: npc
    """

    def __init__(self, config: ObservationEncoderConfig | None = None) -> None:
        self.config = config or ObservationEncoderConfig()
        self.grid_size = 2 * self.config.grid_radius + 1

    @property
    def grid_shape(self) -> tuple[int, int, int]:
        return (NUM_GRID_CHANNELS, self.grid_size, self.grid_size)

    @property
    def feature_dim(self) -> int:
        return NUM_SCALAR_FEATURES + NUM_GRID_CHANNELS * self.grid_size * self.grid_size

    def encode_scalars(self, observation: dict[str, Any]) -> np.ndarray:
        """Encode normalized body vitals, inventory ratio, and facing one-hot."""
        scalars = np.zeros(NUM_SCALAR_FEATURES, dtype=np.float32)
        self._write_scalars(observation, scalars)
        return scalars

    def _write_scalars(self, observation: dict[str, Any], scalars: np.ndarray) -> None:
        agent = observation.get("agent", {}) if isinstance(observation, dict) else {}
        if not isinstance(agent, dict):
            agent = {}
        health = min(max(float(agent.get("health", 0.0)) / 100.0, 0.0), 1.0)
        energy = min(max(float(agent.get("energy", 0.0)) / 100.0, 0.0), 1.0)
        hydration = min(max(float(agent.get("hydration", 0.0)) / 100.0, 0.0), 1.0)
        inventory = agent.get("inventory", [])
        inv_list = inventory if isinstance(inventory, list) else []
        max_inv = max(int(agent.get("max_inventory", 4) or 4), 1)
        inv_ratio = min(max(len(inv_list) / max_inv, 0.0), 1.0)
        has_key = 1.0 if any("key" in str(item).lower() for item in inv_list) else 0.0
        effects = agent.get("status_effects", [])
        effect_count = len(effects) if isinstance(effects, list) else 0
        effect_ratio = min(max(effect_count / self.config.max_status_effects, 0.0), 1.0)

        scalars[0] = health
        scalars[1] = energy
        scalars[2] = hydration
        scalars[3] = inv_ratio
        scalars[4] = has_key
        scalars[5] = effect_ratio
        facing_idx = _FACING_TO_INDEX.get(str(agent.get("facing", "")).lower())
        if facing_idx is not None:
            scalars[6 + facing_idx] = 1.0

    def encode_grid(self, observation: dict[str, Any]) -> np.ndarray:
        """Encode visible_cells into an egocentric (C, H, W) float32 tensor."""
        grid = np.zeros(self.grid_shape, dtype=np.float32)
        self._write_grid(observation, grid)
        return grid

    def _write_grid(self, observation: dict[str, Any], grid: np.ndarray) -> None:
        radius = self.config.grid_radius
        visible_cells = observation.get("visible_cells", []) if isinstance(observation, dict) else []
        if not isinstance(visible_cells, list):
            return

        for cell in visible_cells:
            if not isinstance(cell, dict):
                continue
            rel = cell.get("relative_position", {})
            if not isinstance(rel, dict):
                continue
            rx = rel.get("x")
            ry = rel.get("y")
            if not isinstance(rx, int) or not isinstance(ry, int):
                continue
            gx = rx + radius
            gy = ry + radius
            if not (0 <= gx < self.grid_size and 0 <= gy < self.grid_size):
                continue

            grid[0, gy, gx] = 1.0  # visible
            terrain = cell.get("terrain")
            if terrain == "wall":
                grid[1, gy, gx] = 1.0
            elif terrain == "floor":
                grid[2, gy, gx] = 1.0

            entities = cell.get("entities", [])
            if not isinstance(entities, list):
                continue
            for entity in entities:
                if not isinstance(entity, dict):
                    continue
                etype = entity.get("type")
                estate = entity.get("state")
                if etype == "item":
                    grid[3, gy, gx] = 1.0
                elif etype in {"door", "container"}:
                    grid[4, gy, gx] = max(grid[4, gy, gx], 0.5 if estate == "open" else 1.0)
                elif etype == "hazard":
                    grid[5, gy, gx] = max(grid[5, gy, gx], 0.25 if estate == "inactive" else 1.0)
                elif etype == "npc":
                    grid[6, gy, gx] = 1.0

    def encode(self, observation: dict[str, Any]) -> np.ndarray:
        """Encode a public observation into a flat float32 feature vector."""
        # Each caller owns its output, even when vector workers share an encoder.
        vec = np.zeros(self.feature_dim, dtype=np.float32)
        self._write_scalars(observation, vec[:NUM_SCALAR_FEATURES])
        self._write_grid(observation, vec[NUM_SCALAR_FEATURES:].reshape(self.grid_shape))
        if self.config.clip_value is not None and self.config.clip_value < 1.0:
            np.clip(vec, -self.config.clip_value, self.config.clip_value, out=vec)
        return vec


class FrameStack:
    """Fixed-memory ring buffer stacking the most recent K observation arrays."""

    def __init__(self, num_frames: int) -> None:
        if num_frames < 1:
            raise ValueError("num_frames must be >= 1")
        self.num_frames = num_frames
        self._frames: deque[np.ndarray] = deque(maxlen=num_frames)

    def reset(self, initial_frame: np.ndarray) -> np.ndarray:
        """Initialize the stack by repeating the initial frame num_frames times."""
        frame = np.asarray(initial_frame, dtype=np.float32)
        self._frames.clear()
        for _ in range(self.num_frames):
            self._frames.append(frame)
        return self.stacked()

    def push(self, frame: np.ndarray) -> np.ndarray:
        """Append a new frame, evicting the oldest, and return stacked array."""
        if not self._frames:
            return self.reset(frame)
        self._frames.append(np.asarray(frame, dtype=np.float32))
        return self.stacked()

    def stacked(self) -> np.ndarray:
        if not self._frames:
            raise RuntimeError("FrameStack.reset must be called before reading frames")
        return np.concatenate(list(self._frames), axis=0).astype(np.float32, copy=False)


class EncodedEnvWrapper:
    """Composable wrapper adding normalized observation tensors, frame stacking,
    action masks, and optional reward scaling/clipping over any EmbodiedEnv.

    Preserves the raw public observation dict and authoritative reward without
    exposing privileged ``info["evaluator"]`` state to the policy.
    """

    def __init__(
        self,
        env: Any,
        *,
        encoder: ObservationEncoder | None = None,
        num_frames: int = 1,
        reward_scale: float = 1.0,
        reward_clip: float | None = None,
        use_slam_memory: bool = False,
        slam_radius: int = 5,
        mask_blocked_moves: bool = True,
        intrinsic_reward_coef: float = 0.0,
    ) -> None:
        if reward_scale <= 0 or not np.isfinite(reward_scale):
            raise ValueError("reward_scale must be a positive finite number")
        if reward_clip is not None and (reward_clip <= 0 or not np.isfinite(reward_clip)):
            raise ValueError("reward_clip must be a positive finite number when set")
        if intrinsic_reward_coef < 0 or not np.isfinite(intrinsic_reward_coef):
            raise ValueError("intrinsic_reward_coef must be a non-negative finite number")
        self.env = env
        self.encoder = encoder or ObservationEncoder()
        self.slam: EgocentricSLAMMemory | None = (
            EgocentricSLAMMemory(EgocentricSLAMConfig(map_radius=slam_radius)) if use_slam_memory else None
        )
        self.frame_stack = FrameStack(num_frames)
        self.reward_scale = float(reward_scale)
        self.reward_clip = float(reward_clip) if reward_clip is not None else None
        self.mask_blocked_moves = bool(mask_blocked_moves)
        self.intrinsic_reward_coef = float(intrinsic_reward_coef)

    @property
    def single_frame_dim(self) -> int:
        return self.encoder.feature_dim + (self.slam.feature_dim if self.slam is not None else 0)

    @property
    def observation_dim(self) -> int:
        return self.single_frame_dim * self.frame_stack.num_frames

    @property
    def action_dim(self) -> int:
        return NUM_DISCRETE_ACTIONS

    def _encode_frame(self, observation: dict[str, Any]) -> np.ndarray:
        base = self.encoder.encode(observation)
        if self.slam is None:
            return base
        return np.concatenate([base, self.slam.encode()]).astype(np.float32, copy=False)

    def reset(self, *, seed: int = 42, options: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        if options is not None:
            observation, info = self.env.reset(seed=seed, options=options)
        else:
            observation, info = self.env.reset(seed=seed)
        if self.slam is not None:
            self.slam.reset(observation)
        encoded = self.frame_stack.reset(self._encode_frame(observation))
        wrapped_info = dict(info)
        wrapped_info["encoded_observation"] = encoded
        wrapped_info["action_mask"] = discrete_action_mask(observation, mask_blocked_moves=self.mask_blocked_moves)
        return observation, wrapped_info

    def step(self, action: ActionRequest | dict[str, Any]) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        observation, raw_reward, terminated, truncated, info = self.env.step(action)
        if self.slam is not None:
            action_valid = info.get("action_valid")
            self.slam.update(
                action,
                observation,
                action_valid=action_valid if isinstance(action_valid, bool) else None,
            )
        scaled_reward = float(raw_reward) * self.reward_scale
        intrinsic_reward = (
            self.slam.intrinsic_bonus(self.intrinsic_reward_coef) if (self.slam is not None and self.intrinsic_reward_coef > 0.0) else 0.0
        )
        total_reward = scaled_reward + intrinsic_reward
        if self.reward_clip is not None:
            total_reward = float(np.clip(total_reward, -self.reward_clip, self.reward_clip))
        encoded = self.frame_stack.push(self._encode_frame(observation))
        wrapped_info = dict(info)
        wrapped_info["raw_reward"] = float(raw_reward)
        wrapped_info["intrinsic_reward"] = intrinsic_reward
        wrapped_info["encoded_observation"] = encoded
        wrapped_info["action_mask"] = discrete_action_mask(observation, mask_blocked_moves=self.mask_blocked_moves)
        return observation, total_reward, terminated, truncated, wrapped_info

    def close(self) -> None:
        if hasattr(self.env, "close"):
            self.env.close()

    def __enter__(self) -> EncodedEnvWrapper:
        self.env.__enter__()
        return self

    def __exit__(self, *args: object) -> None:
        self.env.__exit__(*args)
