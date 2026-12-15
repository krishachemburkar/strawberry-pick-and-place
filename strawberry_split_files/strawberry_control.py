import mujoco
import numpy as np


def home_pose(model):
    pose = np.zeros(model.nu)

    ids = {
        model.actuator(i).name: i
        for i in range(model.nu)
    }

    pose[
        ids["left_shoulder_pitch_joint"]
    ] = 0.5

    pose[
        ids["left_shoulder_roll_joint"]
    ] = 0.18

    pose[
        ids["right_shoulder_roll_joint"]
    ] = -0.18

    pose[
        ids["left_elbow_joint"]
    ] = 0.25

    pose[
        ids["right_elbow_joint"]
    ] = 0.25

    return pose


def ik(model, seed, position):
    """Damped least-squares IK for right wrist pose."""

    data = mujoco.MjData(model)

    joints = model.actuator_trnid[:, 0]
    qpos_addresses = model.jnt_qposadr[joints]

    arm = np.array([
        i
        for i in range(model.nu)
        if model.actuator(i).name.startswith("right_")
        and "hand" not in model.actuator(i).name
        and any(
            part in model.actuator(i).name
            for part in (
                "shoulder",
                "elbow",
                "wrist",
            )
        )
    ])

    dofs = model.jnt_dofadr[joints[arm]]

    data.qpos[qpos_addresses] = seed

    body = model.body(
        "right_wrist_yaw_link"
    ).id

    position_jacobian = np.zeros(
        (3, model.nv)
    )

    rotation_jacobian = np.zeros(
        (3, model.nv)
    )

    for _ in range(400):
        mujoco.mj_forward(
            model,
            data,
        )

        rotation = data.xmat[
            body
        ].reshape(3, 3)

        rotation_error = sum(
            np.cross(
                rotation[:, i],
                np.eye(3)[:, i],
            )
            for i in range(3)
        ) / 2

        error = np.r_[
            position - data.xpos[body],
            rotation_error,
        ]

        if np.linalg.norm(error) < 1e-5:
            return data.qpos[
                qpos_addresses
            ].copy()

        mujoco.mj_jacBody(
            model,
            data,
            position_jacobian,
            rotation_jacobian,
            body,
        )

        jacobian = np.vstack([
            position_jacobian[:, dofs],
            rotation_jacobian[:, dofs],
        ])

        delta = (
            jacobian.T
            @ np.linalg.solve(
                jacobian @ jacobian.T
                + 0.001 * np.eye(6),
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
