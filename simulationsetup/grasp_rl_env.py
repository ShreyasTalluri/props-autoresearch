"""Gymnasium four-command pick task and regular (unfactorized) ProPS policy."""
from __future__ import annotations

import math
from typing import Sequence

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from grasp_env import (CUBE_Z, DEMO_LOWER_START, ELBOW_GRASP, ELBOW_PRE,
                       GRASP_ROLL_RAD, GraspEnvironment, LIFT_HEIGHT_M,
                       WRIST_BEND, WRIST_PRE_RAD)

ACTION_NAMES = ("lift_elbow_torque_nm", "pitch_wrist_torque_nm",
                "aim_wrist_torque_nm", "gripper_ctrl")
ACTION_LOW = np.array([-25.0, -15.0, -10.0, 0.0], dtype=np.float64)
ACTION_HIGH = np.array([25.0, 15.0, 10.0, 255.0], dtype=np.float64)

DESCEND_START = DEMO_LOWER_START
CLOSE_START = 1.75
LIFT_START = 2.65

TOUCH_REWARD = 10.0
PROXIMITY_REWARD = 20.0
GRASP_REWARD = 20.0
LIFT_REWARD = 30.0
SMOOTHNESS_PENALTY_WEIGHT = 0.20
COLLISION_STEP_PENALTY = 0.02

# Rows are ordinary ProPS state features.  The first three let the policy
# schedule the descend, close and lift phases; the gravity rows support
# feed-forward holding; the error/speed rows support smooth joint feedback;
# the last two report task progress (pinch alignment and cube elevation).
FEATURE_NAMES = (
    "descend_window_0.55_to_1.75_s",
    "close_window_1.75_to_2.65_s",
    "lift_window_after_2.65_s",
    "elbow_gravity_nm",
    "pitch_gravity_nm",
    "roll_gravity_nm",
    "elbow_error_from_hover_rad",
    "elbow_error_from_grasp_rad",
    "elbow_speed_rad_s",
    "pitch_error_from_hover_rad",
    "pitch_error_from_grasp_rad",
    "pitch_speed_rad_s",
    "roll_error_rad",
    "roll_speed_rad_s",
    "pinch_distance_m",
    "cube_height_above_table_m",
)

# Starting matrix: gravity compensation plus mild holds keep the arm at the
# universal hover pose with the fingers open.  It never descends, closes or
# lifts, so every useful behaviour must be discovered by the search.
DEFAULT_MATRIX = np.array([
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [40.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [-8.0, 0.0, 0.0, 0.0],
    [0.0, 20.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [0.0, -5.0, 0.0, 0.0],
    [0.0, 0.0, 12.0, 0.0],
    [0.0, 0.0, -4.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
], dtype=np.float64)


def positive_grasp_reward(min_pinch_distance_m: float, cube_touched: bool,
                          lift_fraction: float, grasped: bool) -> dict:
    """Return the terminal positive components of the task reward."""
    pinch = float(min_pinch_distance_m)
    fraction = float(lift_fraction)
    if not math.isfinite(pinch) or pinch < 0:
        raise ValueError("min_pinch_distance_m must be finite and nonnegative")
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("lift_fraction must be between zero and one")
    touched = bool(cube_touched)
    return {
        "touch": TOUCH_REWARD if touched else 0.0,
        "proximity": PROXIMITY_REWARD / (1.0 + 4.0 * pinch) if touched else 0.0,
        "grasp": GRASP_REWARD if grasped else 0.0,
        "lift": LIFT_REWARD * fraction if grasped else 0.0,
    }


class MatrixGraspPolicy:
    """A regular ProPS linear policy, ``action = state @ W`` (no factors)."""

    def __init__(self, matrix: Sequence[Sequence[float]] | np.ndarray = DEFAULT_MATRIX):
        self.update(matrix)

    def update(self, matrix: Sequence[Sequence[float]] | np.ndarray) -> None:
        candidate = np.asarray(matrix, dtype=np.float64)
        expected = (len(FEATURE_NAMES), len(ACTION_NAMES))
        if candidate.shape != expected:
            raise ValueError(f"matrix must have shape {expected}")
        if not np.all(np.isfinite(candidate)):
            raise ValueError("matrix entries must be finite")
        self.matrix = candidate.copy()

    def action(self, observation: np.ndarray) -> np.ndarray:
        features = np.asarray(observation, dtype=np.float64)
        if features.shape != (len(FEATURE_NAMES),) or not np.all(np.isfinite(features)):
            raise ValueError("observation must be a finite feature vector")
        commands = features @ self.matrix
        return np.clip(commands, ACTION_LOW, ACTION_HIGH).astype(np.float32)


class GraspRLEnv(gym.Env):
    """Deterministic pick episode with Gymnasium's current API.

    The arm starts braked-free at the universal hover pose with the fingers
    open.  Positive task quality (touch, proximity, grasp, lift) is terminal;
    smoothness and unwanted-contact penalties are returned incrementally.
    ``info['reward_components']`` exposes the complete breakdown each step.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, duration_s: float = 5.0, frame_skip: int = 10,
                 render_mode: str | None = None, camera: str = "grasp"):
        super().__init__()
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'")
        if not math.isfinite(duration_s) or duration_s <= 1.1:
            raise ValueError("duration_s must be finite and greater than 1.1")
        if not isinstance(frame_skip, int) or frame_skip < 1:
            raise ValueError("frame_skip must be a positive integer")
        self.render_mode = render_mode
        self.camera = camera
        self.sim = GraspEnvironment()
        self.duration_s = float(duration_s)
        self.frame_skip = frame_skip
        self.action_space = spaces.Box(
            low=ACTION_LOW.astype(np.float32),
            high=ACTION_HIGH.astype(np.float32),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(len(FEATURE_NAMES),), dtype=np.float32
        )
        self._renderer = None
        self._done = False

    def _features(self) -> np.ndarray:
        observation = self.sim.observe()
        t = observation["time_s"]
        features = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        features[0] = float(DESCEND_START <= t < CLOSE_START)
        features[1] = float(CLOSE_START <= t < LIFT_START)
        features[2] = float(t >= LIFT_START)
        elbow_dof = int(self.sim.model.joint("joint2").dofadr[0])
        pitch_dof = int(self.sim.model.joint("joint3").dofadr[0])
        roll_dof = int(self.sim.model.joint("joint4").dofadr[0])
        features[3] = float(self.sim.data.qfrc_bias[elbow_dof])
        features[4] = float(self.sim.data.qfrc_bias[pitch_dof])
        features[5] = float(self.sim.data.qfrc_bias[roll_dof])
        elbow_angle = observation["elbow_angle_rad"]
        roll_angle = observation["wrist_angle_rad"]
        pitch_angle = float(self.sim.data.joint("joint3").qpos[0])
        features[6] = ELBOW_PRE - elbow_angle
        features[7] = ELBOW_GRASP - elbow_angle
        features[8] = float(self.sim.data.joint("joint2").qvel[0])
        features[9] = WRIST_PRE_RAD - pitch_angle
        features[10] = WRIST_BEND - pitch_angle
        features[11] = float(self.sim.data.joint("joint3").qvel[0])
        features[12] = GRASP_ROLL_RAD - roll_angle
        features[13] = float(self.sim.data.joint("joint4").qvel[0])
        features[14] = float(observation["pinch_distance_m"])
        features[15] = float(observation["cube_height_m"]) - CUBE_Z
        return features

    def _lift_fraction(self) -> float:
        span = LIFT_HEIGHT_M - CUBE_Z
        return float(np.clip((self._max_height_m - CUBE_Z) / span, 0.0, 1.0))

    def _reward_components(self) -> dict:
        positive = self._terminal_components.copy()
        return {
            **positive,
            "smoothness_penalty": -self._smoothness_penalty,
            "collision_penalty": -self._collision_penalty,
            "total": (
                sum(positive.values())
                - self._smoothness_penalty
                - self._collision_penalty
            ),
        }

    def _info(self) -> dict:
        return {
            **self.sim.observe(),
            "lift_height_target_m": LIFT_HEIGHT_M,
            "reward_components": self._reward_components(),
        }

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.sim.reset()
        self._max_height_m = CUBE_Z
        self._previous_action = np.zeros(len(ACTION_NAMES), dtype=np.float64)
        self._smoothness_penalty = 0.0
        self._collision_penalty = 0.0
        self._last_collision_steps = 0
        self._terminal_components = {
            "touch": 0.0, "proximity": 0.0, "grasp": 0.0, "lift": 0.0
        }
        self._done = False
        return self._features(), self._info()

    def step(self, action):
        if self._done:
            raise RuntimeError("episode ended; call reset() before step()")
        values = np.asarray(action, dtype=np.float64)
        if values.shape != (len(ACTION_NAMES),) or not np.all(np.isfinite(values)):
            raise ValueError("action must contain four finite commands")
        values = np.clip(values, ACTION_LOW, ACTION_HIGH)
        span = ACTION_HIGH - ACTION_LOW
        normalized_delta = (values - self._previous_action) / span
        smoothness_delta = SMOOTHNESS_PENALTY_WEIGHT * float(
            normalized_delta @ normalized_delta
        )
        self._smoothness_penalty += smoothness_delta
        self._previous_action = values.copy()
        observation = self.sim.observe()
        for _ in range(self.frame_skip):
            observation = self.sim.step(values)
            self._max_height_m = max(self._max_height_m, observation["cube_height_m"])
            if observation["time_s"] >= self.duration_s:
                break
        new_collision_steps = self.sim.collision_steps - self._last_collision_steps
        collision_delta = COLLISION_STEP_PENALTY * new_collision_steps
        self._collision_penalty += collision_delta
        self._last_collision_steps = self.sim.collision_steps
        info = self._info()
        terminated = bool(info["grasped"])
        truncated = not terminated and info["time_s"] >= self.duration_s
        self._done = terminated or truncated
        reward = -smoothness_delta - collision_delta
        if self._done:
            self._terminal_components = positive_grasp_reward(
                info["min_pinch_distance_m"], info["cube_touched"],
                self._lift_fraction(), info["grasped"]
            )
            reward += sum(self._terminal_components.values())
            info = self._info()
        return self._features(), float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.sim.model, height=480, width=640)
        self._renderer.update_scene(self.sim.data, camera=self.camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self.sim = None


gym.register(id="GraspPick-v0", entry_point="grasp_rl_env:GraspRLEnv")