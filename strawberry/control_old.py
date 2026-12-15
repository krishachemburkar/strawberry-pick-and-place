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
    grasp_offset = np.array([
        0.135,
        0.045,
        -0.015,
    ])

    align_position = (
        strawberry_pos
        - grasp_offset
    )

    approach_position = (
        align_position
        + np.array([
            -0.08,
            0.0,
            0.0,
        ])
    )

    ready_position = (
        align_position
        + np.array([
            -0.16,
            0.0,
            0.0,
        ])
    )

    align = ik(
        model,
        seed,
        align_position,
    )

    approach = ik(
        model,
        align,
        approach_position,
    )

    ready = ik(
        model,
        approach,
        ready_position,
    )

    return {
        "READY": ready,
        "APPROACH": approach,
        "ALIGN": align,
    }