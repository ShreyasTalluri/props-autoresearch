"""MuJoCo grasp environment: raw action interface, no policy inside.
Like golf_env.py, this file only defines the physics interface and the
diagnostics used for reward/termination later:
  * ``step`` accepts raw commands (elbow torque, wrist-pitch torque,
    wrist-roll torque, gripper ctrl) -- the same kind of raw interface the
    golf env exposes (position torque, swing torque).
  * ``reset`` restores the keyframe exactly; every episode starts identical.
  * ``observe`` returns task diagnostics (pinch distance, cube height,
    touched/grasped/lifted flags) for future reward functions.
No trajectory, target sequence or successful policy is stored here; the
demo-only example sequence lives in grasp_demo_controller.py (the exact
counterpart of golf's demo_controller.py), and the learned policy will live
in the RL wrapper (grasp_rl_env.py, added later).

FIXED, NEVER-ALTERED SIM2REAL HARDWARE (do not change):
  pedestal base slab 0.6064 x 0.6064 x 0.10 m, centred column
  0.1524 x 0.1524 x 0.70 m (0.2270 m margin each side), arm link lengths,
  and the Menagerie tool-plate chain link6 -> attachment -> base_mount.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np

SCENE = Path(__file__).resolve().parent / "grasp_scene.xml"
DEMO_LOWER_START = 0.55  # allow the wrist to settle before descending
ACTION_JOINT_NAMES = ("joint2", "joint3", "joint4")

# Joints whose XML "servo-hold" brakes exist only so a bare MuJoCo viewer
# (no controller running == servos on, zero command) displays the held
# pre-grasp pose.  Runtime activation lives on mjData.eq_active (the model
# only stores the compile-time default eq_active0), and reset re-copies
# eq_active0, so they are released here after every reset.
VIEWER_HOLD_JOINTS = (2, 3, 4)

# Gripper tendon is a position servo: ctrl 0 holds the fingers open and
# ctrl 255 closes them (equilibrium tendon length = 0.3137255 * ctrl / 100).
GRIPPER_OPEN_CTRL = 0.0
GRIPPER_CLOSE_CTRL = 255.0

# ---------------------------------------------------------------- geometry
UPPER_ARM = 0.425
FOREARM = 0.3922
SHOULDER_Z = 0.80 + 0.0213 + 0.0679          # world z of joint1 (elbow base)
# Tool-chain drop measured along the flange normal from the wrist centre,
# with the Menagerie coaxial mount and the tool pointing straight down
# (wrist2 = -90 deg, wrist1 co-commanded so alpha3 = -pi/2):
# link6 x-offset (0.04165) + attachment (0.04) + base (0.0038) + pinch (0.145).
WRIST_DROP = 0.04165 + 0.04 + 0.0038 + 0.145          # = 0.23045
# Lateral (world +Y) offset of the tool axis from the elbow plane:
# link5 z (0.05305) + link6 z (0.04165).
WRIST_LAT = 0.04165 + 0.05305                          # = 0.0947

# Lateral chain offsets cancelled by the base placement (link2..link5 x).
ROBOT_X = 0.0663 + 0.008 - 0.0173 + 0.05325 + 0.04165   # = 0.1519
# Cube sits directly on the table (no riser); its x is under the realized
# pinch (tool axis is offset -0.05325 in x from the base axis).
CUBE_X = ROBOT_X - 0.05325                               # = 0.09865

# Payload: a standard 3x3x3 Rubik's cube (official MuJoCo / OpenAI spec).
CUBE_SIDE = 0.057
CUBE_HALF = CUBE_SIDE / 2
CUBE_MASS = 0.0685
TABLE_TOP_Z = 0.02
CUBE_Z = TABLE_TOP_Z + CUBE_HALF                         # cube on the floor
TABLE_CENTER_Y = 0.62                        # table keeps its current position

# Three-phase demo geometry (hover, near-vertical drop with the tool straight
# down, pinch).  UPPER_ARM_ANGLE is braked at the value whose tube clears the
# FIXED centred column top edge; THETA_GRASP (forearm pitch, theta = q1 - q2)
# solves the pinch height on the table from
#   pinch_z = SHOULDER_Z + UPPER_ARM*cos(U) + FOREARM*cos(theta) - WRIST_DROP
# i.e. cos(theta) = (pinch_z - SHOULDER_Z - UPPER_ARM*cos(U) + WRIST_DROP)
#                   / FOREARM   (negative: forearm pitched down-forward).
# wrist1 = pi/2 - theta keeps the tool vertical throughout the drop.
PINCH_GRASP_Z = 0.045
DESCENT_TILT = 0.33
GRASP_ROLL_RAD = -math.pi / 2                # wrist2: tool straight down
UPPER_ARM_ANGLE = 2.18                       # 124.9 deg: column-clearing tilt

THETA_GRASP = math.acos(
    min(1.0, max(-1.0, (PINCH_GRASP_Z - SHOULDER_Z
                        - UPPER_ARM * math.cos(UPPER_ARM_ANGLE)
                        + WRIST_DROP) / FOREARM))
)
THETA_PRE = THETA_GRASP - DESCENT_TILT
WRIST_BEND = math.pi / 2 - THETA_GRASP       # wrist1 at the grasp pose
WRIST_PRE_RAD = math.pi / 2 - THETA_PRE      # wrist1 at the hover pose

ELBOW_PRE = UPPER_ARM_ANGLE - THETA_PRE      # joint2 at the hover pose
ELBOW_GRASP = UPPER_ARM_ANGLE - THETA_GRASP  # joint2 at the grasp pose

REACH_Y = (UPPER_ARM * math.sin(UPPER_ARM_ANGLE)
           + FOREARM * math.sin(THETA_GRASP))

ROBOT_Y = 0.2083
CUBE_Y = ROBOT_Y + REACH_Y + WRIST_LAT
# Pedestal EXACTLY the fixed sim2real table: base slab 0.6064 x 0.6064 x 0.10
# and column 0.1524 x 0.1524 x 0.70 centred on the arm base axis (margins
# 0.2270 each side); never altered.
PEDESTAL_Y = ROBOT_Y
LIFT_HEIGHT_M = CUBE_Z + 0.06                # cube must rise off the table


class GraspEnvironment:
    """Accept (elbow, wrist-pitch, wrist-roll, gripper) and report diagnostics.

    ``step((elbow_torque, pitch_torque, wrist_torque, gripper_ctrl), substeps)``
    advances MuJoCo.  Joints 0/1/5 are braked (task design, like golf's braked
    first four joints); joints 2/3/4 are torque-controlled and the gripper is
    a position servo.  Reset always restores the exact same state.
    """

    def __init__(self, scene_path=SCENE):
        self.model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.data = mujoco.MjData(self.model)
        self.cube_geom = self.model.geom("cube_geom").id
        self.pad_geoms = {
            self.model.geom("right_pad1").id, self.model.geom("right_pad2").id,
            self.model.geom("left_pad1").id, self.model.geom("left_pad2").id,
        }
        robot_bodies = self._descendant_body_ids(self.model.body("base_link").id)
        self.robot_geom_ids = {
            geom_id
            for geom_id, body_id in enumerate(self.model.geom_bodyid)
            if int(body_id) in robot_bodies
        }
        self.reset()

    def _descendant_body_ids(self, root_id: int) -> set[int]:
        descendants = set()
        for body_id in range(self.model.nbody):
            cursor = body_id
            while cursor:
                if cursor == root_id:
                    descendants.add(body_id)
                    break
                cursor = int(self.model.body_parentid[cursor])
        return descendants

    def _release_viewer_hold(self):
        # Runtime equality activation is mjData.eq_active in this MuJoCo
        # version (mjModel only stores the eq_active0 compile-time default).
        for idx in VIEWER_HOLD_JOINTS:
            eq_id = self.model.equality(f"brake_joint{idx}").id
            self.data.eq_active[eq_id] = 0

    def reset(self):
        mujoco.mj_resetDataKeyframe(
            self.model, self.data, self.model.key("pre_grasp").id)
        self._release_viewer_hold()
        mujoco.mj_forward(self.model, self.data)
        self.grasped = False
        self.touched = False
        self.min_pinch_distance_m = float("inf")
        self.collision_steps = 0
        return self.observe()

    def _record_contacts(self) -> None:
        unwanted_this_step = 0
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            pair = {int(contact.geom1), int(contact.geom2)}
            if self.cube_geom in pair:
                other = pair - {self.cube_geom}
                if other.issubset(self.pad_geoms):
                    self.touched = True
                elif other & self.robot_geom_ids:
                    unwanted_this_step += 1
        if unwanted_this_step:
            self.collision_steps += 1

    def observe(self):
        cube = self.data.body("cube").xpos
        pinch = self.data.site("pinch").xpos
        dx = float(pinch[0] - cube[0])
        dy = float(pinch[1] - cube[1])
        distance = math.hypot(dx, dy)
        self.min_pinch_distance_m = min(self.min_pinch_distance_m, distance)
        height = float(cube[2])
        gripper_ctrl = float(self.data.ctrl[3])
        lifted = height > LIFT_HEIGHT_M
        if lifted and gripper_ctrl > 200.0:   # closed fingers while lifted
            self.grasped = True
        return {
            "time_s": float(self.data.time),
            "cube_position_m": (float(cube[0]), float(cube[1]), height),
            "pinch_distance_m": distance,
            "min_pinch_distance_m": self.min_pinch_distance_m,
            "cube_height_m": height,
            "lifted": lifted,
            "grasped": self.grasped,
            "cube_touched": self.touched,
            "elbow_angle_rad": float(self.data.joint("joint2").qpos[0]),
            "wrist_angle_rad": float(self.data.joint("joint4").qpos[0]),
            "gripper_ctrl": gripper_ctrl,
            "collision_steps": self.collision_steps,
        }

    def step(self, commands: Sequence[float], substeps: int = 1):
        values = np.asarray(commands, dtype=np.float64)
        if values.shape != (4,) or not np.all(np.isfinite(values)):
            raise ValueError(
                "commands must contain "
                "(elbow_torque, pitch_torque, wrist_torque, gripper_ctrl)")
        if not isinstance(substeps, int) or substeps < 1:
            raise ValueError("substeps must be a positive integer")
        self.data.ctrl[:] = values
        for _ in range(substeps):
            mujoco.mj_step(self.model, self.data)
            self._record_contacts()
            self.observe()
        return self.observe()