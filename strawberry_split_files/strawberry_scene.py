import xml.etree.ElementTree as ET

import mujoco

from strawberry_config import (
    ROBOT_MODEL,
    STRAWBERRY_DIR,
    STRAWBERRY_CENTER,
    STRAWBERRY_HALF_HEIGHT,
    TABLE_POS,
    TABLE_SIZE,
    STRAWBERRY_XY,
    FRONT_CAMERA_POS,
    FRONT_CAMERA_XYAXES,
    LEFT_WRIST_CAMERA_POS,
    RIGHT_WRIST_CAMERA_POS,
)


def _vec(values):
    return " ".join(str(float(v)) for v in values)


def build_model():
    """Build the fixed-pelvis strawberry tabletop scene."""

    root = ET.parse(ROBOT_MODEL).getroot()

    root.find("visual/global").set("offwidth", "960")
    root.find("visual/global").set("offheight", "720")

    root.find("compiler").set(
        "meshdir",
        str(ROBOT_MODEL.parent / "meshes"),
    )

    ET.SubElement(
        root,
        "option",
        timestep="0.001",
        integrator="implicitfast",
    )

    # Fixed pelvis for manipulation-only experiments.
    pelvis = root.find(".//body[@name='pelvis']")
    free_joint = pelvis.find("joint[@type='free']")
    if free_joint is not None:
        pelvis.remove(free_joint)

    for joint in root.findall(".//joint"):
        joint.set(
            "armature",
            "0.002"
            if "hand" in joint.get("name", "")
            else "0.02",
        )

    # Convert motors to position actuators.
    for motor in root.find("actuator"):
        hand = "hand" in motor.get("name", "")

        motor.tag = "position"
        motor.set("kp", "18" if hand else "150")
        motor.set("kv", "0.5" if hand else "12")

    asset = root.find("asset")

    ET.SubElement(
        asset,
        "mesh",
        name="ycb_strawberry",
        file=str(STRAWBERRY_DIR / "textured.obj"),
    )

    ET.SubElement(
        asset,
        "texture",
        name="strawberry_texture",
        type="2d",
        file=str(STRAWBERRY_DIR / "texture_map.png"),
    )

    ET.SubElement(
        asset,
        "material",
        name="strawberry_material",
        texture="strawberry_texture",
        specular="0.15",
        shininess="0.15",
    )

    world = root.findall("worldbody")[-1]

    # Cameras.
    ET.SubElement(
        world,
        "camera",
        name="front",
        pos=FRONT_CAMERA_POS,
        xyaxes=FRONT_CAMERA_XYAXES,
        fovy="55",
    )

    left_wrist = root.find(
        ".//body[@name='left_wrist_yaw_link']"
    )

    ET.SubElement(
        left_wrist,
        "camera",
        name="left_wrist",
        pos=LEFT_WRIST_CAMERA_POS,
        quat="1 0 0 0",
        fovy="70",
    )

    right_wrist = root.find(
        ".//body[@name='right_wrist_yaw_link']"
    )

    ET.SubElement(
        right_wrist,
        "camera",
        name="right_wrist",
        pos=RIGHT_WRIST_CAMERA_POS,
        quat="1 0 0 0",
        fovy="70",
    )

    # Table.
    ET.SubElement(
        world,
        "geom",
        name="table",
        type="box",
        pos=_vec(TABLE_POS),
        size=_vec(TABLE_SIZE),
        rgba="0.93 0.93 0.93 1",
    )

    for x in (0.34, 0.62):
        for y in (-0.45, 0.21):
            ET.SubElement(
                world,
                "geom",
                type="box",
                pos=f"{x} {y} 0.445",
                size="0.018 0.018 0.445",
                rgba="0.2 0.23 0.26 1",
            )

    # Basket / tray.
    ET.SubElement(
        world,
        "geom",
        name="tray_floor",
        type="box",
        pos="0.43 0.0 0.925",
        size="0.13 0.10 0.01",
        rgba="0.13 0.42 0.62 1",
    )

    for name, pos, size in (
        ("left", "0.30 0.0 0.96", "0.01 0.11 0.025"),
        ("right", "0.56 0.0 0.96", "0.01 0.11 0.025"),
        ("front", "0.43 -0.10 0.96", "0.12 0.01 0.025"),
        ("back", "0.43 0.10 0.96", "0.12 0.01 0.025"),
    ):
        ET.SubElement(
            world,
            "geom",
            name=f"tray_{name}",
            type="box",
            pos=pos,
            size=size,
            rgba="0.13 0.42 0.62 1",
        )

    # Strawberry.
    table_top_z = TABLE_POS[2] + TABLE_SIZE[2]

    strawberry_z = (
        table_top_z
        + STRAWBERRY_HALF_HEIGHT
        + 0.001
    )

    fruit = ET.SubElement(
        world,
        "body",
        name="fruit",
        pos=(
            f"{STRAWBERRY_XY[0]} "
            f"{STRAWBERRY_XY[1]} "
            f"{strawberry_z}"
        ),
    )

    ET.SubElement(
        fruit,
        "freejoint",
        name="fruit_free",
    )

    ET.SubElement(
        fruit,
        "geom",
        name="fruit_geom",
        type="mesh",
        mesh="ycb_strawberry",
        pos=" ".join(
            map(str, -STRAWBERRY_CENTER)
        ),
        material="strawberry_material",
        density="500",
        friction="1.5 0.02 0.002",
        condim="4",
        solref="0.004 1",
        solimp="0.99 0.999 0.001",
        priority="1",
    )

    # Better hand-object contact.
    for geom in root.findall(".//geom"):
        if geom.get("mesh", "").startswith("right_hand"):
            geom.set(
                "friction",
                "1.5 0.02 0.002",
            )
            geom.set("condim", "4")

    return mujoco.MjModel.from_xml_string(
        ET.tostring(
            root,
            encoding="unicode",
        )
    )
