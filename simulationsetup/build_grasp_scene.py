"""Build the grasp task from the supplied UR5 MuJoCo model.
All lengths are in metres.  The source robot model is left intact so it can
still be used on its own.  Run this file after changing ur5_arm_only.xml.
Scene/design constants only; no policy or trajectory is stored here.
"""
from pathlib import Path
import math
import xml.etree.ElementTree as ET

from grasp_env import (CUBE_HALF, CUBE_MASS, CUBE_SIDE, CUBE_X, CUBE_Y, CUBE_Z,
                       ELBOW_PRE, ELBOW_GRASP, GRASP_ROLL_RAD,
                       GRIPPER_OPEN_CTRL, PEDESTAL_Y, ROBOT_X, ROBOT_Y,
                       TABLE_CENTER_Y, UPPER_ARM_ANGLE, WRIST_BEND,
                       WRIST_PRE_RAD, VIEWER_HOLD_JOINTS)

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "ur5_arm_only.xml"
GRIPPER = HERE / "2f85.xml"
OUTPUT = HERE / "grasp_scene.xml"

ARM_BASE_Z = 0.80

# ---------------------------------------------------------------------------
# Tool-plate connection in the exact format of ian-chuang/homestri-ur5e-rl /
# MuJoCo Menagerie (ur5e + robotiq_2f85 merge): an intermediate "attachment"
# body sits on the wrist_3 flange face with the Menagerie attachment quat,
# and base_mount hangs in that frame with quat "1 0 0 1" (90 deg roll about
# the tool axis).
ATTACH_POS = "-0.04 0 0"
ATTACH_QUAT = "0.70710678 0 -0.70710678 0"
BASE_MOUNT_QUAT = "1 0 0 1"          # Menagerie's exact base_mount quat
# ---------------------------------------------------------------------------

# Gentle, hardware-style actuator force limits (N m) for sim2real safety.
ELBOW_FORCE_LIMIT = 25.0
PITCH_FORCE_LIMIT = 15.0
ROLL_FORCE_LIMIT = 10.0

# Rubik's-cube look: black body plus one massless, non-colliding sticker per
# face (solved-cube colour scheme).  Physics comes only from cube_geom.
STICKER_HALF_T = 0.0006
STICKER_HALF = 0.0272
STICKERS = (  # (name, rgba, pos, size)
    ("sticker_r", "0.60 0.02 0.02 1", (CUBE_HALF, 0, 0),
     (STICKER_HALF_T, STICKER_HALF, STICKER_HALF)),
    ("sticker_l", "0.90 0.30 0.00 1", (-CUBE_HALF, 0, 0),
     (STICKER_HALF_T, STICKER_HALF, STICKER_HALF)),
    ("sticker_f", "0.00 0.45 0.15 1", (0, CUBE_HALF, 0),
     (STICKER_HALF, STICKER_HALF_T, STICKER_HALF)),
    ("sticker_b", "0.00 0.15 0.60 1", (0, -CUBE_HALF, 0),
     (STICKER_HALF, STICKER_HALF_T, STICKER_HALF)),
    ("sticker_u", "0.90 0.90 0.90 1", (0, 0, CUBE_HALF),
     (STICKER_HALF, STICKER_HALF, STICKER_HALF_T)),
    ("sticker_d", "0.85 0.70 0.00 1", (0, 0, -CUBE_HALF),
     (STICKER_HALF, STICKER_HALF, STICKER_HALF_T)),
)

# Stiff constraint solver settings for the joint brakes so the held pose
# matches the designed pose (task design, like golf's brakes).
BRAKE_SOLREF = "0.004 1"
BRAKE_SOLIMP = "0.99 0.999 0.001"


def sub(parent, tag, **attributes):
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attributes.items()})


def indent(element, level=0):
    """Pretty-print XML on Python versions before ElementTree.indent."""
    prefix = "\n" + "  " * level
    if len(element):
        if not element.text or not element.text.strip():
            element.text = prefix + "  "
        for child in element:
            indent(child, level + 1)
            if not child.tail or not child.tail.strip():
                child.tail = prefix
    if level and (not element.tail or not element.tail.strip()):
        element.tail = prefix


def graft_gripper(root, gripper_root):
    defaults = root.find("default")
    defaults.append(list(gripper_root.find("default"))[0])
    asset = root.find("asset")
    for node in gripper_root.find("asset"):
        if node.tag == "mesh":
            node.set("file", f"robotiq_2f85/{node.get('file')}")
        elif node.tag == "material" and node.get("name") == "black":
            node.set("name", "black_2f85")
        asset.append(node)
    # Menagerie/repo format: wrist_3_link (link6) -> attachment (flange face)
    # -> base_mount (quat 1 0 0 1) -> base -> four-bar fingers.
    link6 = root.find(".//body[@name='link6']")
    attach = sub(link6, "body", name="attachment",
                 pos=ATTACH_POS, quat=ATTACH_QUAT)
    sub(attach, "site", name="attachment_site", rgba="1 0 0 1",
        size="0.01", group="1")
    for body in gripper_root.find("worldbody"):
        body.attrib.pop("pos", None)          # flange face == attachment origin
        body.set("quat", BASE_MOUNT_QUAT)
        for geom in body.iter("geom"):
            if geom.get("material") == "black":
                geom.set("material", "black_2f85")
        attach.append(body)
    contact = sub(root, "contact")
    for ex in gripper_root.find("contact"):
        contact.append(ex)
    sub(contact, "exclude", name="wrist3_gripper_base",
        body1="link6", body2="base")
    root.append(gripper_root.find("tendon"))
    return gripper_root.find("equality")


def build():
    tree = ET.parse(SOURCE)
    root = tree.getroot()
    root.set("model", "ur5_grasp")
    option = root.find("option")
    option.set("timestep", "0.002")
    option.set("gravity", "0 0 -9.81")
    option.set("impratio", "10")   # sim2real: pads must not slip under load
    asset = root.find("asset")
    sub(asset, "material", name="table", rgba="0.55 0.55 0.59 1")
    sub(asset, "material", name="cube", rgba="0.05 0.05 0.05 1")  # black body
    for name, rgba, _, _ in STICKERS:
        sub(asset, "material", name=name, rgba=rgba)
    world = root.find("worldbody")
    robot = world.find("body[@name='base_link']")
    robot.set("pos", f"{ROBOT_X:.9f} {ROBOT_Y:.9f} {ARM_BASE_Z:.9f}")
    robot.set("euler", "0 0 0")
    # This scene's joint commands are physical angles.  The source model's
    # nonzero ref values only relabel those angles, so remove them here.
    for joint in robot.findall(".//joint"):
        joint.attrib.pop("ref", None)
    robot.find(".//joint[@name='joint2']").set("damping", "0.10")
    robot.find(".//joint[@name='joint3']").set("damping", "0.10")
    robot.find(".//joint[@name='joint4']").set("damping", "0.10")
    sub(world, "geom", name="table_surface", type="box",
        pos=f"0 {TABLE_CENTER_Y:.9f} 0", size="1.0 1.0 0.02",
        material="table", friction="0.8 0.001 0.001", condim="6")
    # Cube sits DIRECTLY on the table (riser removed per request).
    cube = sub(world, "body", name="cube",
               pos=f"{CUBE_X:.9f} {CUBE_Y:.9f} {CUBE_Z:.9f}")
    sub(cube, "freejoint", name="cube_freejoint")
    sub(cube, "geom", name="cube_geom", type="box",
        size=f"{CUBE_HALF} {CUBE_HALF} {CUBE_HALF}", mass=f"{CUBE_MASS}",
        material="cube", friction="0.9 0.005 0.001", condim="6", solref="0.005 1")
    for name, _, pos, size in STICKERS:
        sub(cube, "geom", name=name, type="box",
            pos=" ".join(f"{v:.6f}" for v in pos),
            size=" ".join(f"{v:.6f}" for v in size),
            mass="0", contype="0", conaffinity="0", material=name)
    gripper_root = ET.parse(GRIPPER).getroot()
    grip_equality = graft_gripper(root, gripper_root)
    sub(world, "light", name="sun", pos="0 0 4", dir="0 0 -1",
        diffuse="0.9 0.9 0.9")
    sub(world, "camera", name="overview", pos=f"-1.4 {CUBE_Y - 2.4:.3f} 1.8",
        xyaxes="0.86 -0.51 0 0.28 0.47 0.84")
    sub(world, "camera", name="grasp", pos=f"-0.6 {CUBE_Y + 0.75:.3f} 0.45",
        xyaxes="-0.781 -0.625 0 0.239 -0.299 0.921", fovy="45")
    # Pedestal EXACTLY the fixed sim2real table: base slab 0.6064 x 0.6064 x
    # 0.10 and column 0.1524 x 0.1524 x 0.70 centred on the arm base axis
    # (0.2270 m margins each side).  NEVER alter these measurements.
    base = sub(world, "body", name="pedestal_base",
               pos=f"{ROBOT_X:.9f} {PEDESTAL_Y:.9f} 0")
    sub(base, "geom", name="pedestal_base_geom", type="box", pos="0 0 0.05",
        size="0.3032 0.3032 0.05", material="table")
    sub(base, "geom", name="pedestal_column_geom", type="box", pos="0 0 0.45",
        size="0.0762 0.0762 0.35", material="table")
    # Task-design brakes on joints 0/1/5 (like golf's braked first four
    # joints).  Joints 2/3/4 stay free and torque-controlled for the policy.
    equality = sub(root, "equality")
    held_angles = [0.0, UPPER_ARM_ANGLE, 0.0]
    brake_indices = [0, 1, 5]
    for idx, angle in zip(brake_indices, held_angles):
        sub(equality, "joint", name=f"brake_joint{idx}", joint1=f"joint{idx}",
            polycoef=f"{angle:.9f} 0 0 0 0",
            solref=BRAKE_SOLREF, solimp=BRAKE_SOLIMP)
    # Servo-hold brakes on the three powered joints at the NEW pre-grasp
    # (tool-down) pose: ACTIVE in the XML so a bare `python -m mujoco.viewer`
    # displays exactly the same held pose as the demo; the environment
    # releases them at reset via data.eq_active.
    hold_angles = {2: ELBOW_PRE, 3: WRIST_PRE_RAD, 4: GRASP_ROLL_RAD}
    for idx in VIEWER_HOLD_JOINTS:
        sub(equality, "joint", name=f"brake_joint{idx}", joint1=f"joint{idx}",
            polycoef=f"{hold_angles[idx]:.9f} 0 0 0 0",
            solref=BRAKE_SOLREF, solimp=BRAKE_SOLIMP, active="true")
    for node in grip_equality:
        equality.append(node)
    actuators = root.find("actuator")
    actuators.clear()
    sub(actuators, "motor", name="lift_elbow", joint="joint2", gear="1",
        forcerange=f"-{ELBOW_FORCE_LIMIT} {ELBOW_FORCE_LIMIT}")
    sub(actuators, "motor", name="pitch_wrist", joint="joint3", gear="1",
        forcerange=f"-{PITCH_FORCE_LIMIT} {PITCH_FORCE_LIMIT}")
    sub(actuators, "motor", name="aim_wrist", joint="joint4", gear="1",
        forcerange=f"-{ROLL_FORCE_LIMIT} {ROLL_FORCE_LIMIT}")
    actuators.append(list(gripper_root.find("actuator"))[0])
    keyframe = sub(root, "keyframe")
    qpos = [0.0, UPPER_ARM_ANGLE, ELBOW_PRE, WRIST_PRE_RAD, GRASP_ROLL_RAD, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            CUBE_X, CUBE_Y, CUBE_Z, 1.0, 0.0, 0.0, 0.0]
    ctrl = [0.0, 0.0, 0.0, GRIPPER_OPEN_CTRL]   # fingers start OPEN
    sub(keyframe, "key", name="pre_grasp",
        qpos=" ".join(f"{v:.9f}" for v in qpos),
        ctrl=" ".join(f"{v:.9f}" for v in ctrl))
    indent(root)
    tree.write(OUTPUT, encoding="utf-8", xml_declaration=True)
    print(f"Wrote {OUTPUT}")
    print(f"Robot base: ({ROBOT_X:.4f}, {ROBOT_Y:.4f}, {ARM_BASE_Z:.4f}) m")
    print(f"Pedestal centre: ({ROBOT_X:.4f}, {PEDESTAL_Y:.4f}) m "
          "(fixed 0.6064/0.1524 m sections, 0.2270 m margins)")
    print(f"Cube position: ({CUBE_X:.4f}, {CUBE_Y:.4f}, {CUBE_Z:.4f}) m "
          "(directly on the table, no riser)")
    print(f"Cube spec: {CUBE_SIDE * 1000:.1f} mm side, {CUBE_MASS * 1000:.1f} g "
          "(Rubik's cube sim2real spec)")
    print(f"Upper arm tilt: {math.degrees(UPPER_ARM_ANGLE):.1f} deg; "
          f"elbow pre/grasp: {ELBOW_PRE:.4f} / {ELBOW_GRASP:.4f} rad; "
          f"wrist2 hold: {GRASP_ROLL_RAD:.4f} rad (tool straight down)")


if __name__ == "__main__":
    build()