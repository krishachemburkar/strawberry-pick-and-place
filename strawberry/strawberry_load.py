import argparse
import time

import numpy as np
import mujoco
import mujoco.viewer

from config import (
    STRAWBERRY_ROOT,
    BASKET_CENTER,
    TABLE_POS,
    TABLE_SIZE,
)
from scene import build_model
from control import home_pose, make_pick_targets, smoothstep
from data_collection import create_recorder


# How long each commanded motion gets.
DURATION = {
    "READY": 0.8,
    "APPROACH": 2.5,
    "ALIGN": 1.5,
    "GRASP": 1.5,
    "LIFT": 2.0,
    "TRANSFER": 2.5,
    "LOWER": 1.5,
    "RELEASE": 1.2,
    "RETREAT": 1.5,
}


def print_camera_info(model):
    print("\n========== CAMERAS ==========")
    for name in ["front", "left_wrist", "right_wrist"]:
        camera_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_CAMERA,
            name,
        )
        print(f"{name}: id={camera_id}")


def strawberry_hand_contacts(model, data):
    """Return unique right-hand bodies currently touching the strawberry."""
    strawberry_geom = model.geom("strawberry_geom").id
    bodies = set()

    for contact in data.contact:
        if strawberry_geom not in (contact.geom1, contact.geom2):
            continue

        if contact.dist > 0.002:
            continue

        other_geom = (
            contact.geom2
            if contact.geom1 == strawberry_geom
            else contact.geom1
        )

        body_id = model.geom_bodyid[other_geom]
        body_name = model.body(body_id).name

        if body_name.startswith("right_hand") or body_name == "right_wrist_yaw_link":
            bodies.add(body_name)

    return sorted(bodies)


def main(args):
    model = build_model()
    data = mujoco.MjData(model)

    actuated_joint_ids = model.actuator_trnid[:, 0]
    qpos_addresses = model.jnt_qposadr[actuated_joint_ids]
    dof_addresses = model.jnt_dofadr[actuated_joint_ids]

    seed = home_pose(model)

    # First only use the seed to read the strawberry position and solve targets.
    data.qpos[qpos_addresses] = seed
    data.ctrl[:] = seed
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    strawberry_pos = data.body("strawberry").xpos.copy()
    initial_strawberry_z = float(strawberry_pos[2])
    table_top_z = float(TABLE_POS[2] + TABLE_SIZE[2])

    targets = make_pick_targets(
        model=model,
        seed=seed,
        strawberry_pos=strawberry_pos,
        basket_center=BASKET_CENTER,
        table_top_z=table_top_z,
    )

    # THIS is the important start fix:
    # do NOT show the home pose and move from under the table to READY.
    # Put the robot directly in READY before the viewer opens.
    data.qpos[qpos_addresses] = targets["READY"]
    data.ctrl[:] = targets["READY"]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    print("Strawberry:", strawberry_pos)
    print("Robot STARTS directly in READY above the table")
    print("Pick-and-place targets calculated")

    print("\nRobot initialized")
    print("nq:", model.nq)
    print("nv:", model.nv)
    print("nu:", model.nu)
    print_camera_info(model)

    recorder = None
    if args.record:
        recorder = create_recorder(args, model)
        print("\nRecording enabled")
        print("Dataset:", args.dataset_root)

    record_period = 1.0 / args.record_fps
    next_record_time = 0.0
    recorded_frames = 0
    simulation_steps = 0
    episode_completed = False

    state = "READY"
    state_start_time = float(data.time)
    state_start_action = targets["READY"].copy()
    action = targets["READY"].copy()
    task_finished = False
    grasp_wait_limit = 4.0

    def transition(next_state):
        nonlocal state, state_start_time, state_start_action
        state = next_state
        state_start_time = float(data.time)
        # Start the next interpolation from the ACTUAL current joint position.
        state_start_action = data.qpos[qpos_addresses].copy()
        print(f"\n>>> {state}")

    print("\n>>> READY")

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:] = [0.42, -0.08, 0.95]
            viewer.cam.distance = 2.2
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -18

            while viewer.is_running():
                wall_start = time.time()
                elapsed = float(data.time - state_start_time)

                if state == "FAILED":
                    action = data.qpos[qpos_addresses].copy()

                elif state == "DONE":
                    action = targets["RETREAT"].copy()

                else:
                    duration = DURATION[state]
                    alpha = smoothstep(elapsed / duration)
                    action = (
                        state_start_action
                        + alpha * (targets[state] - state_start_action)
                    )

                    # ---------------- state transitions ----------------
                    if state == "READY" and elapsed >= duration:
                        transition("APPROACH")

                    elif state == "APPROACH" and elapsed >= duration:
                        transition("ALIGN")

                    elif state == "ALIGN" and elapsed >= duration:
                        transition("GRASP")

                    elif state == "GRASP":
                        contacts = strawberry_hand_contacts(model, data)

                        # Once fingers have had time to close, require real contact.
                        if elapsed >= duration and len(contacts) >= 1:
                            print("Grasp contact:", contacts)
                            transition("LIFT")

                        elif elapsed >= grasp_wait_limit:
                            print("\nFAILED: fingers closed but did not contact strawberry")
                            print("Current contacts:", contacts)
                            print("Do NOT continue to lift a strawberry that is not grasped.")
                            state = "FAILED"

                    elif state == "LIFT" and elapsed >= duration:
                        strawberry_z = float(data.body("strawberry").xpos[2])
                        lifted = strawberry_z > initial_strawberry_z + 0.05

                        print(
                            "Lift check: strawberry dz =",
                            round(strawberry_z - initial_strawberry_z, 4),
                        )

                        if lifted:
                            transition("TRANSFER")
                        else:
                            print("\nFAILED: hand moved up but strawberry did not lift")
                            state = "FAILED"

                    elif state == "TRANSFER" and elapsed >= duration:
                        transition("LOWER")

                    elif state == "LOWER" and elapsed >= duration:
                        transition("RELEASE")

                    elif state == "RELEASE" and elapsed >= duration:
                        # Give gravity a moment after opening the hand.
                        transition("RETREAT")

                    elif state == "RETREAT" and elapsed >= duration:
                        strawberry_xyz = data.body("strawberry").xpos.copy()
                        print("\nDONE")
                        print("Final strawberry position:", strawberry_xyz)
                        print("Basket center XY:", BASKET_CENTER)
                        state = "DONE"
                        task_finished = True

                data.ctrl[:] = action

                # Keep the same gravity/bias compensation you were already using.
                data.qfrc_applied[:] = 0.0
                data.qfrc_applied[dof_addresses] = data.qfrc_bias[dof_addresses]

                if recorder is not None and data.time >= next_record_time:
                    recorder.add_frame(data=data, action=action)
                    recorded_frames += 1
                    next_record_time += record_period

                mujoco.mj_step(model, data)
                simulation_steps += 1
                viewer.sync()

                remaining = model.opt.timestep - (time.time() - wall_start)
                if remaining > 0:
                    time.sleep(remaining)

            episode_completed = task_finished

            if recorder is not None and recorded_frames > 0 and task_finished:
                recorder.save_episode()
                print("Episode saved")

    except KeyboardInterrupt:
        print("\nSimulation interrupted")

    finally:
        if recorder is not None:
            if not episode_completed and recorded_frames > 0:
                recorder.discard_episode()
                print("Incomplete episode discarded")

            recorder.finalize()
            print("Dataset finalized")

        print("Simulation steps:", simulation_steps)
        print("Recorded frames:", recorded_frames)
        print("Simulation time:", round(data.time, 2), "s")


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
        default=["front", "left_wrist", "right_wrist"],
    )

    main(parser.parse_args())
