import numpy as np
import mujoco

def home_pose(model):
    pose = np.zeros(model.nu)

    ids = {
        model.actuator(i).name: i
        for i in range(model.nu)
    }

    pose[ids["left_shoulder_pitch_joint"]] = 0.5
    pose[ids["left_shoulder_roll_joint"]] = 0.18
    pose[ids["right_shoulder_roll_joint"]] = -0.18
    pose[ids["left_elbow_joint"]] = 0.25
    pose[ids["right_elbow_joint"]] = 0.25

    return pose

def ik(model, seed, position):
    data = mujoco.MjData(model)

    joints = model.actuator_trnid[:, 0]
    qpos_addresses = model.jnt_qposadr[joints]

    arm = np.array([
        i for i in range(model.nu)
        if model.actuator(i).name.startswith("right_")
        and "hand" not in model.actuator(i).name
        and any(
            part in model.actuator(i).name
            for part in ("shoulder", "elbow", "wrist")
        )
    ])

    dofs = model.jnt_dofadr[
        joints[arm]
    ]

    data.qpos[qpos_addresses] = seed

    body = model.body(
        "right_wrist_yaw_link"
    ).id

    jacobian = np.zeros(
        (3, model.nv)
    )

    for _ in range(400):
        mujoco.mj_forward(
            model,
            data,
        )

        error = (
            position
            - data.xpos[body]
        )

        if np.linalg.norm(error) < 1e-5:
            return data.qpos[
                qpos_addresses
            ].copy()

        mujoco.mj_jacBody(
            model,
            data,
            jacobian,
            None,
            body,
        )

        J = jacobian[:, dofs]

        delta = (
            J.T
            @ np.linalg.solve(
                J @ J.T
                + 0.001 * np.eye(3),
                error,
            )
        )

        data.qpos[
            qpos_addresses[arm]
        ] += np.clip(
            delta,
            -0.08,
            0.08,
        )

        data.qpos[
            qpos_addresses[arm]
        ] = np.clip(
            data.qpos[
                qpos_addresses[arm]
            ],
            model.jnt_range[
                joints[arm], 0
            ] + 0.001,
            model.jnt_range[
                joints[arm], 1
            ] - 0.001,
        )

    raise RuntimeError(
        f"IK failed: {error}"
    )

def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def make_pick_targets(model, seed, strawberry_pos):
    """
    Build a safe sequence for the right arm:

        READY      : high and slightly behind the strawberry
        APPROACH   : directly above the grasp point
        ALIGN      : final grasp height

    Important:
    We solve IK in the SAME order the robot will execute the motion.
    This keeps successive joint configurations on a much more continuous
    IK branch.
    """

    # Offset from right_wrist_yaw_link to where we want the hand/palm
    # relative to the strawberry.
    grasp_offset = np.array([
        0.135,
        0.045,
        -0.015,
    ])

    # Final wrist position for grasp alignment.
    align_position = (
        strawberry_pos
        - grasp_offset
    )

    # Come from ABOVE instead of sliding toward the strawberry at table height.
    approach_position = (
        align_position
        + np.array([
            0.0,
            0.0,
            0.22,
        ])
    )

    # READY is both behind the fruit and safely above the tabletop.
    ready_position = (
        align_position
        + np.array([
            -0.12,
            0.0,
            0.30,
        ])
    )

    # Solve in execution order for continuity.
    ready = ik(
        model,
        seed,
        ready_position,
    )

    approach = ik(
        model,
        ready,
        approach_position,
    )

    align = ik(
        model,
        approach,
        align_position,
    )

    return {
        "READY": ready,
        "APPROACH": approach,
        "ALIGN": align,
    }
