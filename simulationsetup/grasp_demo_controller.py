"""Demo-only example sequence: hover open above the cube, drop gently with
the wrist keeping the pads vertical, close, lift.  Exactly like golf's
demo_controller.py this file is NOT the policy: it only supplies one example
command stream so the scene can be demonstrated.  The learned policy (basic
action matrix -> prompted policy search) will replace this file's role via
the RL wrapper added later; the environment itself stays raw.
"""
from grasp_env import (DEMO_LOWER_START, ELBOW_GRASP, ELBOW_PRE,
                       GRIPPER_CLOSE_CTRL, GRIPPER_OPEN_CTRL, GRASP_ROLL_RAD,
                       WRIST_BEND, WRIST_PRE_RAD)

CLOSE_DELAY = 0.90           # s allowed for the fingers to close before lifting
HOLD_KP = 150.0              # gentle N m / rad on the elbow
HOLD_KD = 25.0               # gentle N m s / rad on the elbow
PITCH_KP = 80.0              # gentle N m / rad on the wrist pitch
PITCH_KD = 12.0              # gentle N m s / rad on the wrist pitch
POSITION_KP = 12.0           # gentle N m / rad on the wrist roll
POSITION_KD = 4.0            # gentle N m s / rad on the wrist roll
ELBOW_TORQUE_LIMIT = 25.0    # matches scene forcerange (sim2real safety)
PITCH_TORQUE_LIMIT = 15.0
ROLL_TORQUE_LIMIT = 10.0


class DemoGraspController:
    def __init__(self, lower_torque=ELBOW_TORQUE_LIMIT, pulse_time=1.2):
        self.elbow_limit = lower_torque
        self.pulse_time = pulse_time
        self.close_time = DEMO_LOWER_START + pulse_time
        self.lift_time = self.close_time + CLOSE_DELAY

    def command(self, env):
        data = env.data
        elbow_joint = data.joint("joint2")
        pitch_joint = data.joint("joint3")
        wrist_joint = data.joint("joint4")
        elbow_dof = env.model.joint("joint2").dofadr[0]
        pitch_dof = env.model.joint("joint3").dofadr[0]
        wrist_dof = env.model.joint("joint4").dofadr[0]

        if data.time < DEMO_LOWER_START:
            elbow_target, pitch_target = ELBOW_PRE, WRIST_PRE_RAD
        elif data.time < self.lift_time:
            elbow_target, pitch_target = ELBOW_GRASP, WRIST_BEND
        else:
            elbow_target, pitch_target = ELBOW_PRE, WRIST_PRE_RAD

        elbow_torque = (
            float(data.qfrc_bias[elbow_dof])
            + HOLD_KP * (elbow_target - float(elbow_joint.qpos[0]))
            - HOLD_KD * float(elbow_joint.qvel[0])
        )
        pitch_torque = (
            float(data.qfrc_bias[pitch_dof])
            + PITCH_KP * (pitch_target - float(pitch_joint.qpos[0]))
            - PITCH_KD * float(pitch_joint.qvel[0])
        )
        wrist_torque = (
            float(data.qfrc_bias[wrist_dof])
            + POSITION_KP * (GRASP_ROLL_RAD - float(wrist_joint.qpos[0]))
            - POSITION_KD * float(wrist_joint.qvel[0])
        )
        gripper = (GRIPPER_CLOSE_CTRL if data.time >= self.close_time
                   else GRIPPER_OPEN_CTRL)
        return (self._clip(elbow_torque, self.elbow_limit),
                self._clip(pitch_torque, PITCH_TORQUE_LIMIT),
                self._clip(wrist_torque, ROLL_TORQUE_LIMIT), gripper)

    @staticmethod
    def _clip(torque, limit):
        return max(-limit, min(limit, torque))