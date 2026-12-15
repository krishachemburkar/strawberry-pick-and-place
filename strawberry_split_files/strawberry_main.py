"""Run the strawberry pick-and-place policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import mujoco

from strawberry_config import (
    ROOT,
    VIEWER_LOOKAT,
    VIEWER_DISTANCE,
    VIEWER_AZIMUTH,
    VIEWER_ELEVATION,
)
from strawberry_scene import (
    build_model,
)
from strawberry_control import (
    home_pose,
)
from strawberry_policy import (
    PickPlacePolicy,
    observe,
)
from strawberry_recording import (
    create_recorder,
    safe_discard_episode,
)


def run(args):
    model = build_model()
    data = mujoco.MjData(model)

    joints = model.actuator_trnid[:, 0]

    qpos_addresses = (
        model.jnt_qposadr[
            joints
        ]
    )

    dof_addresses = (
        model.jnt_dofadr[
            joints
        ]
    )

    # Initial pose used as IK seed.
    seed = home_pose(model)

    data.qpos[
        qpos_addresses
    ] = seed

    data.ctrl[:] = seed

    mujoco.mj_forward(
        model,
        data,
    )

    policy = PickPlacePolicy(
        model,
        seed,
        data.body(
            "fruit"
        ).xpos.copy(),
    )

    # Start DIRECTLY in READY,
    # not from the home pose.
    data.qpos[
        qpos_addresses
    ] = policy.targets[
        "READY"
    ]

    data.ctrl[:] = policy.targets[
        "READY"
    ]

    mujoco.mj_forward(
        model,
        data,
    )

    policy.start_action = (
        data.qpos[
            qpos_addresses
        ].copy()
    )

    policy.initial_fruit_height = float(
        data.body(
            "fruit"
        ).xpos[2]
    )

    recorder = None

    if args.record:
        recorder = create_recorder(
            args,
            model,
        )

    viewer = None

    if not args.headless:
        from mujoco import (
            viewer as mjviewer,
        )

        viewer = (
            mjviewer.launch_passive(
                model,
                data,
            )
        )

        viewer.cam.lookat[:] = (
            VIEWER_LOOKAT
        )

        viewer.cam.distance = (
            VIEWER_DISTANCE
        )

        viewer.cam.azimuth = (
            VIEWER_AZIMUTH
        )

        viewer.cam.elevation = (
            VIEWER_ELEVATION
        )

    max_time = 40.0

    last_state = None

    wall_start = (
        time.monotonic()
    )

    # Dataset recording FPS is independent
    # of the 1000 Hz MuJoCo timestep.
    record_period = (
        1.0
        / args.record_fps
    )

    next_record_time = float(
        data.time
    )

    try:
        while (
            policy.state
            not in (
                "SUCCESS",
                "FAILED",
            )
            and data.time
            < max_time
        ):
            observation = observe(
                model,
                data,
                qpos_addresses,
            )

            if (
                policy.state
                != last_state
            ):
                print(
                    policy.state,
                    flush=True,
                )

                last_state = (
                    policy.state
                )

            action = policy.act(
                observation,
                model.opt.timestep,
            )

            data.ctrl[:] = action

            if (
                recorder is not None
                and data.time
                >= next_record_time
            ):
                recorder.add_frame(
                    data=data,
                    action=action,
                )

                next_record_time += (
                    record_period
                )

            # Gravity/bias compensation.
            data.qfrc_applied[:] = 0.0

            data.qfrc_applied[
                dof_addresses
            ] = data.qfrc_bias[
                dof_addresses
            ]

            mujoco.mj_step(
                model,
                data,
            )

            if (
                viewer is not None
                and int(
                    data.time
                    / model.opt.timestep
                )
                % 16
                == 0
            ):
                if not viewer.is_running():
                    policy.failed_reason = (
                        "viewer closed"
                    )
                    break

                viewer.sync()

                time.sleep(
                    max(
                        0.0,
                        wall_start
                        + data.time
                        - time.monotonic(),
                    )
                )

        final = observe(
            model,
            data,
            qpos_addresses,
        )

        final_task_placement = (
            final.placement[
                "inside_tray"
            ]
            and final.placement[
                "tray_floor_contact"
            ]
            and not final.placement[
                "hand_contact"
            ]
        )

        passed = (
            policy.state
            == "SUCCESS"
            and final_task_placement
        )

        if recorder is not None:
            if passed:
                print(
                    "Saving successful "
                    "LeRobot episode..."
                )

                recorder.save_episode()

            else:
                print(
                    "Discarding failed "
                    "episode..."
                )

                safe_discard_episode(
                    recorder
                )

        report = {
            "demo": (
                "rule_based_policy_pick_place"
            ),
            "policy": (
                "closed-loop feedback "
                "state machine"
            ),
            "learned": False,
            "observation_source": (
                "oracle MuJoCo state "
                "(no camera)"
            ),
            "fixed_pelvis": True,
            "visible_fixture": False,
            "final_state": policy.state,
            "failure_reason": (
                policy.failed_reason
            ),
            "simulation_time_s": float(
                data.time
            ),
            "transitions": (
                policy.transitions
            ),
            "final_placement": (
                final.placement
            ),
            "warnings": int(
                sum(
                    warning.number
                    for warning
                    in data.warning
                )
            ),
            "passed": bool(
                passed
                and sum(
                    warning.number
                    for warning
                    in data.warning
                )
                == 0
            ),
        }

        if args.report:
            args.report.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            args.report.write_text(
                json.dumps(
                    report,
                    indent=2,
                )
                + "\n"
            )

        print(
            json.dumps(
                report,
                indent=2,
            )
        )

        return (
            0
            if report["passed"]
            else 1
        )

    finally:
        if recorder is not None:
            recorder.finalize()

        if viewer is not None:
            viewer.close()


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
    )

    parser.add_argument(
        "--headless",
        action="store_true",
    )

    parser.add_argument(
        "--report",
        type=Path,
        help="Optional JSON report path",
    )

    parser.add_argument(
        "--record",
        action="store_true",
        help=(
            "Record a LeRobot v3 "
            "demonstration"
        ),
    )

    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=(
            ROOT
            / "outputs"
            / "lerobot"
        ),
    )

    parser.add_argument(
        "--repo-id",
        type=str,
        default="local/harvest",
    )

    parser.add_argument(
        "--record-fps",
        type=int,
        default=30,
    )

    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(
        run(
            parse_args()
        )
    )
