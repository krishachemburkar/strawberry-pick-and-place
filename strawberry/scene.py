import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from config import (
    ROBOT_MODEL,
    STRAWBERRY_OBJ,
    STRAWBERRY_TEXTURE,
    TABLE_POS,
    TABLE_SIZE,
    STRAWBERRY_XY,
    BASKET_CENTER,
    BASKET_HALF_X,
    BASKET_HALF_Y,
    BASKET_WALL_THICKNESS,
    BASKET_WALL_HEIGHT,
    WRIST_CAM_POS,
    WRIST_CAM_QUAT,
)


def vec_string(v):
    return " ".join(str(float(x)) for x in v)


def check_files():
    """Checks existence of required files."""
    files = {
        "Robot model": ROBOT_MODEL,
        "Strawberry OBJ": STRAWBERRY_OBJ,
        "Strawberry texture": STRAWBERRY_TEXTURE,
    }

    for name, path in files.items():
        print(f"{name}: {path}")
        if not path.exists():
            raise FileNotFoundError(f"{name} not found: {path}")


def get_obj_bounds(obj_path):
    """Gets vertices or meshes and finds centre of the obj."""
    vertices = []

    with open(obj_path, "r") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                vertices.append([
                    float(parts[1]),
                    float(parts[2]),
                    float(parts[3]),
                ])

    if not vertices:
        raise RuntimeError(f"No vertices found in {obj_path}")

    vertices = np.asarray(vertices)

    min_xyz = vertices.min(axis=0)
    max_xyz = vertices.max(axis=0)

    center_xy = np.array([
        (min_xyz[0] + max_xyz[0]) / 2.0,
        (min_xyz[1] + max_xyz[1]) / 2.0,
    ])

    return min_xyz, max_xyz, center_xy



def add_cameras(worldbody):
    ET.SubElement(
        worldbody,
        "camera",
        name="front",
        pos="1.45 -1.45 1.45",
        xyaxes="0.707 0.707 0 -0.25 0.25 0.935",
        fovy="55",
    )

    left_wrist = worldbody.find(
        ".//body[@name='left_wrist_yaw_link']"
    )

    right_wrist = worldbody.find(
        ".//body[@name='right_wrist_yaw_link']"
    )

    if left_wrist is not None:
        ET.SubElement(
            left_wrist,
            "camera",
            name="left_wrist",
            pos=vec_string(WRIST_CAM_POS),
            quat=vec_string(WRIST_CAM_QUAT),
            fovy="70",
        )

    if right_wrist is not None:
        ET.SubElement(
            right_wrist,
            "camera",
            name="right_wrist",
            pos=vec_string(WRIST_CAM_POS),
            quat=vec_string(WRIST_CAM_QUAT),
            fovy="70",
        )

def add_palm_site(root):
    wrist_body = root.find(".//body[@name='right_wrist_yaw_link']")

    if wrist_body is None:
        raise ValueError("right_wrist_yaw_link body not found")

    ET.SubElement(
        wrist_body,
        "site",
        name="right_palm_site",
        type="sphere",
        pos="0.10 0 0",
        size="0.012",
        rgba="0 1 0 1",
    )


def build_model():
    check_files()

    root = ET.parse(ROBOT_MODEL).getroot()

    visual_global = root.find("visual/global")

    #setting cam width and height
    if visual_global is not None:
        visual_global.set("offwidth", "960")
        visual_global.set("offheight", "720")

    # add_palm_site(root)

    compiler = root.find("compiler")

    if compiler is None:
        compiler = ET.Element("compiler")
        root.insert(0, compiler)

    compiler.set(
        "meshdir",
        str(ROBOT_MODEL.parent / "meshes"),
    )

    option = root.find("option")

    if option is None:
        option = ET.SubElement(root, "option")

    option.set("timestep", "0.001")
    option.set("integrator", "implicitfast")

    worldbody = root.find("worldbody")

    if worldbody is None:
        raise RuntimeError("No worldbody found")

    pelvis = worldbody.find(".//body[@name='pelvis']")

    if pelvis is None:
        raise RuntimeError("Could not find pelvis")

    # removes any free joints of pelvis
    for child in list(pelvis):
        if child.tag == "freejoint":
            pelvis.remove(child)
        elif child.tag == "joint" and child.get("type") == "free":
            pelvis.remove(child)

    for joint in root.findall(".//joint"):
        name = joint.get("name", "")
        #higher armature -> harder to rapidly accelerate the joint 
        if "hand" in name:
            joint.set("armature", "0.002")
        else:
            joint.set("armature", "0.02")

    actuator_root = root.find("actuator")

    if actuator_root is None:
        raise RuntimeError("No actuator section found")

    for actuator in actuator_root:
        name = actuator.get("name", "")
        hand = "hand" in name

        #changes actuator from motor to position 
        ## motor controls effort/torque; position controls joint angles
        actuator.tag = "position"

        # kp = how strongly the joint tries to reach the target position
        # kv = how much damping it uses to stop oscillating
        actuator.set("kp", "12" if hand else "150")
        actuator.set("kv", "0.3" if hand else "12")

    asset = root.find("asset")

    if asset is None:
        asset = ET.SubElement(root, "asset")

    ET.SubElement(
        asset,
        "mesh",
        name="ycb_strawberry",
        file=str(STRAWBERRY_OBJ),
    )

    ET.SubElement(
        asset,
        "texture",
        name="strawberry_texture",
        type="2d",
        file=str(STRAWBERRY_TEXTURE),
    )

    ET.SubElement(
        asset,
        "material",
        name="strawberry_material",
        texture="strawberry_texture",
        specular="0.15",
        shininess="0.15",
    )

    ET.SubElement(
        worldbody,
        "geom",
        name="table",
        type="box",
        pos=vec_string(TABLE_POS),
        size=vec_string(TABLE_SIZE),
        rgba="1 1 1 1",
        friction="1 0.005 0.0001",
    )

    min_xyz, max_xyz, center_xy = get_obj_bounds(
        STRAWBERRY_OBJ
    )

    print("Strawberry bounds:")
    print("min:", min_xyz)
    print("max:", max_xyz)

    table_top_z = TABLE_POS[2] + TABLE_SIZE[2]

    # basket_floor_z = table_top_z + 0.01
    # basket_wall_z = basket_floor_z + BASKET_WALL_HEIGHT / 2.0

    # ET.SubElement(
    #     worldbody,
    #     "geom",
    #     name="basket_floor",
    #     type="box",
    #     pos=vec_string([
    #         BASKET_CENTER[0],
    #         BASKET_CENTER[1],
    #         basket_floor_z,
    #     ]),
    #     size=vec_string([
    #         BASKET_HALF_X,
    #         BASKET_HALF_Y,
    #         0.01,
    #     ]),
    #     rgba="0.2 0.45 0.8 1",
    # )

    # ET.SubElement(
    #     worldbody,
    #     "geom",
    #     name="basket_left",
    #     type="box",
    #     pos=vec_string([
    #         BASKET_CENTER[0] - BASKET_HALF_X,
    #         BASKET_CENTER[1],
    #         basket_wall_z,
    #     ]),
    #     size=vec_string([
    #         BASKET_WALL_THICKNESS,
    #         BASKET_HALF_Y,
    #         BASKET_WALL_HEIGHT / 2.0,
    #     ]),
    #     rgba="0.2 0.45 0.8 1",
    # )

    # ET.SubElement(
    #     worldbody,
    #     "geom",
    #     name="basket_right",
    #     type="box",
    #     pos=vec_string([
    #         BASKET_CENTER[0] + BASKET_HALF_X,
    #         BASKET_CENTER[1],
    #         basket_wall_z,
    #     ]),
    #     size=vec_string([
    #         BASKET_WALL_THICKNESS,
    #         BASKET_HALF_Y,
    #         BASKET_WALL_HEIGHT / 2.0,
    #     ]),
    #     rgba="0.2 0.45 0.8 1",
    # )

    # ET.SubElement(
    #     worldbody,
    #     "geom",
    #     name="basket_front",
    #     type="box",
    #     pos=vec_string([
    #         BASKET_CENTER[0],
    #         BASKET_CENTER[1] - BASKET_HALF_Y,
    #         basket_wall_z,
    #     ]),
    #     size=vec_string([
    #         BASKET_HALF_X,
    #         BASKET_WALL_THICKNESS,
    #         BASKET_WALL_HEIGHT / 2.0,
    #     ]),
    #     rgba="0.2 0.45 0.8 1",
    # )

    # ET.SubElement(
    #     worldbody,
    #     "geom",
    #     name="basket_back",
    #     type="box",
    #     pos=vec_string([
    #         BASKET_CENTER[0],
    #         BASKET_CENTER[1] + BASKET_HALF_Y,
    #         basket_wall_z,
    #     ]),
    #     size=vec_string([
    #         BASKET_HALF_X,
    #         BASKET_WALL_THICKNESS,
    #         BASKET_WALL_HEIGHT / 2.0,
    #     ]),
    #     rgba="0.2 0.45 0.8 1",
    # )


    add_basket(worldbody, table_top_z)

    strawberry = ET.SubElement(
        worldbody,
        "body",
        name="strawberry",
        pos=vec_string([
            STRAWBERRY_XY[0],
            STRAWBERRY_XY[1],
            table_top_z + 0.002,
        ]),
    )

    ET.SubElement(
        strawberry,
        "freejoint",
        name="strawberry_freejoint",
    )

    #recentering strawberry 
    mesh_offset = np.array([
        -center_xy[0],
        -center_xy[1],
        -min_xyz[2],
    ])

    ET.SubElement(
        strawberry,
        "geom",
        name="strawberry_geom",
        type="mesh",
        mesh="ycb_strawberry",
        material="strawberry_material",
        pos=vec_string(mesh_offset),
        density="500",
        friction="1.5 0.02 0.002",
        condim="4",
        solref="0.004 1",
        solimp="0.99 0.999 0.001",
        priority="1",
    )


    #changing right had friction settings to have better contact 
    for geom in root.findall(".//geom"):
        mesh_name = geom.get("mesh", "")

        if mesh_name.startswith("right_hand"):
            geom.set("friction", "1.5 0.02 0.002")
            geom.set("condim", "4")

    add_cameras(worldbody)

    model = mujoco.MjModel.from_xml_string(
        ET.tostring(root, encoding="unicode")
    )

    print("MuJoCo model compiled successfully.")

    return model


def add_basket(worldbody, table_top_z):
    floor_z = table_top_z + 0.01

    wall_z = (
        floor_z
        + BASKET_WALL_HEIGHT / 2.0
    )

    color = "0.2 0.45 0.8 1"

    ET.SubElement(
        worldbody,
        "geom",
        name="basket_floor",
        type="box",
        pos=vec_string([
            BASKET_CENTER[0],
            BASKET_CENTER[1],
            floor_z,
        ]),
        size=vec_string([
            BASKET_HALF_X,
            BASKET_HALF_Y,
            0.01,
        ]),
        rgba=color,
    )

    ET.SubElement(
        worldbody,
        "geom",
        name="basket_left",
        type="box",
        pos=vec_string([
            BASKET_CENTER[0]
            - BASKET_HALF_X,
            BASKET_CENTER[1],
            wall_z,
        ]),
        size=vec_string([
            BASKET_WALL_THICKNESS,
            BASKET_HALF_Y,
            BASKET_WALL_HEIGHT / 2,
        ]),
        rgba=color,
    )

    ET.SubElement(
        worldbody,
        "geom",
        name="basket_right",
        type="box",
        pos=vec_string([
            BASKET_CENTER[0]
            + BASKET_HALF_X,
            BASKET_CENTER[1],
            wall_z,
        ]),
        size=vec_string([
            BASKET_WALL_THICKNESS,
            BASKET_HALF_Y,
            BASKET_WALL_HEIGHT / 2,
        ]),
        rgba=color,
    )

    ET.SubElement(
        worldbody,
        "geom",
        name="basket_front",
        type="box",
        pos=vec_string([
            BASKET_CENTER[0],
            BASKET_CENTER[1]
            - BASKET_HALF_Y,
            wall_z,
        ]),
        size=vec_string([
            BASKET_HALF_X,
            BASKET_WALL_THICKNESS,
            BASKET_WALL_HEIGHT / 2,
        ]),
        rgba=color,
    )

    ET.SubElement(
        worldbody,
        "geom",
        name="basket_back",
        type="box",
        pos=vec_string([
            BASKET_CENTER[0],
            BASKET_CENTER[1]
            + BASKET_HALF_Y,
            wall_z,
        ]),
        size=vec_string([
            BASKET_HALF_X,
            BASKET_WALL_THICKNESS,
            BASKET_WALL_HEIGHT / 2,
        ]),
        rgba=color,
    )

    ET.SubElement(
        worldbody,
        "site",
        name="basket_target",
        type="sphere",
        pos=vec_string([
            BASKET_CENTER[0],
            BASKET_CENTER[1],
            floor_z + 0.04,
        ]),
        size="0.01",
        rgba="0 1 0 0",
    )