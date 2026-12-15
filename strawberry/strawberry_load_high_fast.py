import argparse
import time

import mujoco
import mujoco.viewer

from config import STRAWBERRY_ROOT
from scene import build_model
from control import home_pose, make_pick_targets, smoothstep
from data_collection import create_recorder


def print_camera_info(model):
    print("\n========== CAMERAS ==========")

    for name in [
        "front",
        "left_wrist",
        "right_wrist",
    ]:
        camera_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_CAMERA,
            name,
        )

        print(f"{name}: id={camera_id}")


def main(args):
    model = build_model()
    data = mujoco.MjData(model)

    # tells us which joint each actuator controls
    actuated_joint_ids = model.actuator_trnid[:, 0]

    # qpos_addresses = indices for joint positions
    qpos_addresses = model.jnt_qposadr[
        actuated_joint_ids
    ]

    # dof_addresses = indices for joint velocities / forces
    dof_addresses = model.jnt_dofadr[
        actuated_joint_ids
    ]

    seed = home_pose(model)

    # Forward once so MuJoCo gives us the strawberry world position.
    data.qpos[qpos_addresses] = seed
    data.ctrl[:] = seed
    mujoco.mj_forward(model, data)

    strawberry_pos = data.body(
        "strawberry"
    ).xpos.copy()

    targets = make_pick_targets(
        model,
        seed,
        strawberry_pos,
    )

    # IMPORTANT:
    # Start directly from the safe READY configuration.
    # This avoids beginning with the right arm underneath the table.
    data.qpos[qpos_addresses] = targets["READY"]
    data.qvel[:] = 0.0
    data.ctrl[:] = targets["READY"]
    mujoco.mj_forward(model, data)

    print("Strawberry:", strawberry_pos)
    print("Pick targets calculated")
    print("Starting directly from safe READY pose")

    print("\nRobot initialized in upright pose")
    print("nq:", model.nq)
    print("nv:", model.nv)
    print("nu:", model.nu)

    print_camera_info(model)

    recorder = None

    if args.record:
        recorder = create_recorder(
            args,
            model,
        )

        print("\nRecording enabled")
        print("Dataset:", args.dataset_root)

    record_period = 1.0 / args.record_fps
    next_record_time = 0.0
    recorded_frames = 0
    simulation_steps = 0
    episode_completed = False

    ready_duration = 0.4
    approach_duration = 1.0
    align_duration = 1.0

    last_state = None

    try:
        with mujoco.viewer.launch_passive(
            model,
            data,
        ) as viewer:

            viewer.cam.lookat[:] = [
                0.22,
                -0.12,
                0.85,
            ]

            viewer.cam.distance = 2.4
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -18

            while viewer.is_running():
                start = time.time()

                t = data.time

                if t < ready_duration:
                    state = "READY"

                    # We already start in READY.
                    # Hold here briefly before moving above the strawberry.
                    action = targets["READY"].copy()

                elif t < (
                    ready_duration
                    + approach_duration
                ):
                    state = "APPROACH"

                    phase_time = (
                        t
                        - ready_duration
                    )

                    alpha = smoothstep(
                        phase_time
                        / approach_duration
                    )

                    action = (
                        targets["READY"]
                        + alpha
                        * (
                            targets["APPROACH"]
                            - targets["READY"]
                        )
                    )

                elif t < (
                    ready_duration
                    + approach_duration
                    + align_duration
                ):
                    state = "ALIGN"

                    phase_time = (
                        t
                        - ready_duration
                        - approach_duration
                    )

                    alpha = smoothstep(
                        phase_time
                        / align_duration
                    )

                    action = (
                        targets["APPROACH"]
                        + alpha
                        * (
                            targets["ALIGN"]
                            - targets["APPROACH"]
                        )
                    )

                else:
                    state = "ALIGN"

                    action = targets[
                        "ALIGN"
                    ].copy()

                if state != last_state:
                    print(state)
                    last_state = state

                data.ctrl[:] = action

                data.qfrc_applied[:] = 0.0
                data.qfrc_applied[
                    dof_addresses
                ] = data.qfrc_bias[
                    dof_addresses
                ]

                if (
                    recorder is not None
                    and data.time
                    >= next_record_time
                ):
                    recorder.add_frame(
                        data=data,
                        action=action,
                    )

                    recorded_frames += 1
                    next_record_time += (
                        record_period
                    )

                mujoco.mj_step(
                    model,
                    data,
                )

                simulation_steps += 1

                viewer.sync()

                remaining = (
                    model.opt.timestep
                    - (
                        time.time()
                        - start
                    )
                )

                if remaining > 0:
                    time.sleep(
                        remaining
                    )

            episode_completed = True

            if (
                recorder is not None
                and recorded_frames > 0
            ):
                recorder.save_episode()
                print("Episode saved")

    except KeyboardInterrupt:
        print("\nSimulation interrupted")

    finally:
        if recorder is not None:
            if (
                not episode_completed
                and recorded_frames > 0
            ):
                recorder.discard_episode()
                print(
                    "Incomplete episode discarded"
                )

            recorder.finalize()
            print("Dataset finalized")

        print(
            "Simulation steps:",
            simulation_steps,
        )

        print(
            "Recorded frames:",
            recorded_frames,
        )

        print(
            "Simulation time:",
            round(data.time, 2),
            "s",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--record",
        action="store_true",
    )

    parser.add_argument(
        "--dataset-root",
        type=str,
        default=str(
            STRAWBERRY_ROOT
            / "outputs"
            / "strawberry_demos"
        ),
    )

    parser.add_argument(
        "--repo-id",
        type=str,
        default="local/strawberry_pick_place",
    )

    parser.add_argument(
        "--record-fps",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--cameras",
        nargs="+",
        default=[
            "front",
            "left_wrist",
            "right_wrist",
        ],
    )

    main(parser.parse_args())