import numpy as np
import mujoco


# Approximate center of the open right hand, expressed in the
# right_wrist_yaw_link frame. This is the point we make IK track.
HAND_GRASP_LOCAL_OFFSET = np.array([0.145, -0.003, 0.0], dtype=float)

# The strawberry body origin is at the bottom of the mesh in scene.py.
# The YCB strawberry is ~4.55 cm tall, so its center is ~2.3 cm above that.
STRAWBERRY_CENTER_Z = 0.023

RIGHT_HAND_OPEN = {
    "right_hand_thumb_0_joint": 0.0,
    "right_hand_thumb_1_joint": 0.0,
    "right_hand_thumb_2_joint": 0.0,
    "right_hand_index_0_joint": 0.0,
    "right_hand_index_1_joint": 0.0,
    "right_hand_middle_0_joint": 0.0,
    "right_hand_middle_1_joint": 0.0,
}

RIGHT_HAND_CLOSE = {
    "right_hand_thumb_0_joint": 0.55,
    "right_hand_thumb_1_joint": -0.60,
    "right_hand_thumb_2_joint": -1.00,
    "right_hand_index_0_joint": 1.00,
    "right_hand_index_1_joint": 1.20,
    "right_hand_middle_0_joint": 1.00,
    "right_hand_middle_1_joint": 1.20,
}


def home_pose(model):
    pose = np.zeros(model.nu)
    ids = {model.actuator(i).name: i for i in range(model.nu)}

    pose[ids["left_shoulder_pitch_joint"]] = 0.5
    pose[ids["left_shoulder_roll_joint"]] = 0.18
    pose[ids["right_shoulder_roll_joint"]] = -0.18
    pose[ids["left_elbow_joint"]] = 0.25
    pose[ids["right_elbow_joint"]] = 0.25

    # Hands start open.
    for name, value in RIGHT_HAND_OPEN.items():
        if name in ids:
            pose[ids[name]] = value

    return pose


def _actuator_ids(model):
    return {model.actuator(i).name: i for i in range(model.nu)}


def set_hand_pose(model, pose, hand_values):
    pose = pose.copy()
    ids = _actuator_ids(model)

    for name, value in hand_values.items():
        if name not in ids:
            continue

        actuator_id = ids[name]
        joint_id = model.actuator_trnid[actuator_id, 0]

        if model.jnt_limited[joint_id]:
            lo, hi = model.jnt_range[joint_id]
            value = float(np.clip(value, lo, hi))

        pose[actuator_id] = value

    return pose


def _grasp_point(model, data, wrist_body_id):
    wrist_pos = data.xpos[wrist_body_id]
    wrist_rot = data.xmat[wrist_body_id].reshape(3, 3)
    return wrist_pos + wrist_rot @ HAND_GRASP_LOCAL_OFFSET


def ik(model, seed, grasp_point_target):
    """
    Position-only IK for the actual hand grasp point.

    Important: wrist joints are NOT used by IK. They stay at the seed pose,
    which prevents the wrist/hand from twisting into strange configurations.
    """
    data = mujoco.MjData(model)

    joint_ids = model.actuator_trnid[:, 0]
    qpos_addresses = model.jnt_qposadr[joint_ids]

    name_to_act = _actuator_ids(model)

    ik_names = [
        "waist_yaw_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
    ]

    ik_act = np.array([name_to_act[name] for name in ik_names], dtype=int)
    ik_dofs = model.jnt_dofadr[joint_ids[ik_act]]

    data.qpos[qpos_addresses] = seed
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    wrist_body_id = model.body("right_wrist_yaw_link").id
    jacp = np.zeros((3, model.nv))
    eye3 = np.eye(3)
    eye_n = np.eye(len(ik_act))

    home = seed[ik_act].copy()

    for _ in range(800):
        mujoco.mj_forward(model, data)

        point = _grasp_point(model, data, wrist_body_id)
        error = np.asarray(grasp_point_target, dtype=float) - point

        if np.linalg.norm(error) < 0.002:
            result = data.qpos[qpos_addresses].copy()
            # Keep the hand exactly as it was in the seed.
            hand_ids = [
                i for i in range(model.nu)
                if "right_hand" in model.actuator(i).name
            ]
            result[hand_ids] = seed[hand_ids]
            return result

        mujoco.mj_jac(
            model,
            data,
            jacp,
            None,
            point,
            wrist_body_id,
        )

        J = jacp[:, ik_dofs]

        # Damped least-squares pseudoinverse.
        damping = 0.04
        J_pinv = J.T @ np.linalg.inv(J @ J.T + damping**2 * eye3)

        dq = J_pinv @ error

        # Mild pull toward the original, safe arm posture.
        current = data.qpos[qpos_addresses[ik_act]]
        null_pull = 0.02 * (home - current)
        dq += (eye_n - J_pinv @ J) @ null_pull

        dq = np.clip(dq, -0.04, 0.04)
        data.qpos[qpos_addresses[ik_act]] += dq

        for actuator_id in ik_act:
            joint_id = joint_ids[actuator_id]
            if model.jnt_limited[joint_id]:
                lo, hi = model.jnt_range[joint_id]
                qadr = model.jnt_qposadr[joint_id]
                data.qpos[qadr] = np.clip(data.qpos[qadr], lo + 0.001, hi - 0.001)

    mujoco.mj_forward(model, data)
    final_point = _grasp_point(model, data, wrist_body_id)
    raise RuntimeError(
        "IK failed. target="
        f"{np.asarray(grasp_point_target)} final={final_point} "
        f"error={np.linalg.norm(np.asarray(grasp_point_target) - final_point):.4f}"
    )


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def make_pick_targets(model, seed, strawberry_pos, basket_center, table_top_z):
    """
    Build the complete pick-and-place sequence.

    Crucial differences from the old version:
    - READY and APPROACH are ABOVE the strawberry.
    - ALIGN targets the CENTER of the strawberry, not its bottom origin.
    - GRASP actually closes the fingers.
    - LIFT / TRANSFER / LOWER / RELEASE / RETREAT are real targets.
    """
    strawberry_center = np.asarray(strawberry_pos, dtype=float).copy()
    strawberry_center[2] += STRAWBERRY_CENTER_Z

    # Stay vertically above the strawberry for READY -> APPROACH -> ALIGN.
    ready_point = strawberry_center + np.array([0.0, 0.0, 0.24])
    approach_point = strawberry_center + np.array([0.0, 0.0, 0.10])
    align_point = strawberry_center.copy()
    lift_point = strawberry_center + np.array([0.0, 0.0, 0.18])

    # Basket floor top is around table_top_z + 0.02 and the walls reach
    # ~table_top_z + 0.07. Keep the fruit safely above the walls first,
    # then lower into the basket before opening the fingers.
    transfer_point = np.array([
        basket_center[0],
        basket_center[1],
        table_top_z + 0.16,
    ])

    lower_point = np.array([
        basket_center[0],
        basket_center[1],
        table_top_z + 0.095,
    ])

    retreat_point = np.array([
        basket_center[0],
        basket_center[1],
        table_top_z + 0.22,
    ])

    # Solve from nearby targets in sequence so IK stays on the same arm branch.
    ready = ik(model, seed, ready_point)
    ready = set_hand_pose(model, ready, RIGHT_HAND_OPEN)

    approach = ik(model, ready, approach_point)
    approach = set_hand_pose(model, approach, RIGHT_HAND_OPEN)

    align = ik(model, approach, align_point)
    align = set_hand_pose(model, align, RIGHT_HAND_OPEN)

    grasp = set_hand_pose(model, align, RIGHT_HAND_CLOSE)

    lift = ik(model, grasp, lift_point)
    lift = set_hand_pose(model, lift, RIGHT_HAND_CLOSE)

    transfer = ik(model, lift, transfer_point)
    transfer = set_hand_pose(model, transfer, RIGHT_HAND_CLOSE)

    lower = ik(model, transfer, lower_point)
    lower = set_hand_pose(model, lower, RIGHT_HAND_CLOSE)

    release = set_hand_pose(model, lower, RIGHT_HAND_OPEN)

    retreat = ik(model, release, retreat_point)
    retreat = set_hand_pose(model, retreat, RIGHT_HAND_OPEN)

    return {
        "READY": ready,
        "APPROACH": approach,
        "ALIGN": align,
        "GRASP": grasp,
        "LIFT": lift,
        "TRANSFER": transfer,
        "LOWER": lower,
        "RELEASE": release,
        "RETREAT": retreat,
    }
