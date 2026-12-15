"""
Diagnostic evaluation for the trained strawberry SAC policy.

Put this file next to:
    train_sac_strawberry.py

Run headless:
    python eval_sac_strawberry.py --episodes 10

Run with MuJoCo viewer on macOS:
    mjpython eval_sac_strawberry.py --render --episodes 5

For step-by-step diagnostics:
    mjpython eval_sac_strawberry.py --render --episodes 5 --verbose
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

from train_sac_strawberry import (
    StrawberrySACEnv,
    CONTROL_DT,
)


ROOT = Path(__file__).resolve().parent

DEFAULT_MODEL = (
    ROOT
    / "rl_runs"
    / "sac_strawberry_v4"
    / "sac_strawberry_final.zip"
)


def evaluate_episode(
    model,
    env,
    episode_idx,
    deterministic=True,
    viewer=None,
    realtime=False,
    verbose=False,
):
    obs, _ = env.reset()

    initial_height = float(
        env._fruit_position()[2]
    )

    total_reward = 0.0
    steps = 0

    # --------------------------------------------------
    # Track the best state reached during the episode
    # --------------------------------------------------
    min_reach_distance = np.inf
    min_tray_distance = np.inf
    max_fruit_height = initial_height
    max_lift = 0.0
    max_hand_contacts = 0

    ever_contact = False
    ever_lifted = False
    ever_inside_tray = False
    ever_tray_floor_contact = False
    ever_released_in_tray = False
    ever_success = False
    off_table = False

    ik_failures = 0

    first_contact_step = None
    first_lift_step = None
    first_inside_step = None
    first_floor_contact_step = None
    first_release_step = None
    first_success_step = None

    # Useful for seeing whether SAC has collapsed to a
    # nearly constant / saturated action.
    actions = []

    terminated = False
    truncated = False

    final_info = {}

    while not (terminated or truncated):
        action, _ = model.predict(
            obs,
            deterministic=deterministic,
        )

        action = np.asarray(
            action,
            dtype=np.float64,
        )

        actions.append(action.copy())

        (
            obs,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(action)

        final_info = info

        steps += 1
        total_reward += float(reward)

        reach_distance = float(
            info["reach_distance"]
        )

        tray_distance = float(
            info["tray_distance"]
        )

        fruit_height = float(
            info["fruit_height"]
        )

        hand_contacts = int(
            info["hand_contacts"]
        )

        inside_tray = bool(
            info["inside_tray"]
        )

        tray_floor_contact = bool(
            info["tray_floor_contact"]
        )

        is_success = bool(
            info["is_success"]
        )

        if bool(info["ik_failed"]):
            ik_failures += 1

        min_reach_distance = min(
            min_reach_distance,
            reach_distance,
        )

        min_tray_distance = min(
            min_tray_distance,
            tray_distance,
        )

        max_fruit_height = max(
            max_fruit_height,
            fruit_height,
        )

        lift = (
            fruit_height
            - initial_height
        )

        max_lift = max(
            max_lift,
            lift,
        )

        max_hand_contacts = max(
            max_hand_contacts,
            hand_contacts,
        )

        # --------------------------------------------------
        # Stage tracking
        # --------------------------------------------------

        if hand_contacts > 0:
            ever_contact = True

            if first_contact_step is None:
                first_contact_step = steps

        # Environment itself uses +0.04 m as "lifted".
        if lift > 0.04:
            ever_lifted = True

            if first_lift_step is None:
                first_lift_step = steps

        if inside_tray:
            ever_inside_tray = True

            if first_inside_step is None:
                first_inside_step = steps

        if tray_floor_contact:
            ever_tray_floor_contact = True

            if first_floor_contact_step is None:
                first_floor_contact_step = steps

        # This is one step short of the exact success condition:
        # fruit must be inside tray and no longer touching hand.
        if (
            inside_tray
            and hand_contacts == 0
        ):
            ever_released_in_tray = True

            if first_release_step is None:
                first_release_step = steps

        if is_success:
            ever_success = True

            if first_success_step is None:
                first_success_step = steps

        if bool(info["off_table"]):
            off_table = True

        # --------------------------------------------------
        # Optional debugging print
        # --------------------------------------------------

        if verbose and (
            steps == 1
            or steps % 10 == 0
            or hand_contacts > 0
            or inside_tray
            or is_success
            or info["ik_failed"]
        ):
            print(
                f"step={steps:3d} | "
                f"r={float(reward):8.3f} | "
                f"reach={reach_distance:7.4f} | "
                f"tray={tray_distance:7.4f} | "
                f"lift={lift:7.4f} | "
                f"contacts={hand_contacts} | "
                f"inside={inside_tray} | "
                f"floor={tray_floor_contact} | "
                f"grasp={env.grasp_amount:5.2f} | "
                f"ik_fail={bool(info['ik_failed'])} | "
                f"success={is_success}"
            )

        if viewer is not None:
            viewer.sync()

            if realtime:
                time.sleep(CONTROL_DT)

    actions = np.asarray(actions)

    if len(actions) > 0:
        action_mean = actions.mean(axis=0)
        action_std = actions.std(axis=0)
        action_min = actions.min(axis=0)
        action_max = actions.max(axis=0)
    else:
        action_mean = np.zeros(4)
        action_std = np.zeros(4)
        action_min = np.zeros(4)
        action_max = np.zeros(4)

    return {
        "episode": episode_idx,
        "return": total_reward,
        "steps": steps,
        "terminated": bool(terminated),
        "truncated": bool(truncated),

        "min_reach_distance": min_reach_distance,
        "min_tray_distance": min_tray_distance,

        "initial_height": initial_height,
        "max_fruit_height": max_fruit_height,
        "max_lift": max_lift,

        "max_hand_contacts": max_hand_contacts,

        "ever_contact": ever_contact,
        "ever_lifted": ever_lifted,
        "ever_inside_tray": ever_inside_tray,
        "ever_tray_floor_contact": ever_tray_floor_contact,
        "ever_released_in_tray": ever_released_in_tray,
        "ever_success": ever_success,
        "off_table": off_table,

        "ik_failures": ik_failures,

        "first_contact_step": first_contact_step,
        "first_lift_step": first_lift_step,
        "first_inside_step": first_inside_step,
        "first_floor_contact_step": first_floor_contact_step,
        "first_release_step": first_release_step,
        "first_success_step": first_success_step,

        "action_mean": action_mean,
        "action_std": action_std,
        "action_min": action_min,
        "action_max": action_max,

        "final_info": final_info,
    }


def diagnose(result):
    if result["ever_success"]:
        return "SUCCESS"

    if result["off_table"]:
        return (
            "OFF TABLE: the strawberry left the valid workspace "
            "before success."
        )

    if result["ik_failures"] > 0:
        return (
            "IK FAILURES occurred. Check whether the policy is "
            "commanding unreachable wrist targets."
        )

    if not result["ever_contact"]:
        return (
            "REACH/CONTACT FAILURE: the hand never made contact "
            "with the strawberry."
        )

    if not result["ever_lifted"]:
        return (
            "GRASP/LIFT FAILURE: the hand contacted the strawberry "
            "but never lifted it by the environment's 4 cm threshold."
        )

    if not result["ever_inside_tray"]:
        return (
            "TRANSPORT FAILURE: the strawberry was lifted but never "
            "entered the tray bounds."
        )

    if not result["ever_released_in_tray"]:
        return (
            "RELEASE FAILURE: the strawberry entered the tray but "
            "the hand never fully released contact."
        )

    if not result["ever_tray_floor_contact"]:
        return (
            "PLACEMENT FAILURE: the strawberry was released inside "
            "the tray but never registered tray-floor contact."
        )

    return (
        "NEAR SUCCESS: individual conditions occurred, but the exact "
        "success condition was never true simultaneously."
    )


def print_episode(result):
    print("\n" + "=" * 72)

    print(
        f"EPISODE {result['episode']} | "
        f"return={result['return']:.2f} | "
        f"steps={result['steps']} | "
        f"terminated={result['terminated']} | "
        f"truncated={result['truncated']}"
    )

    print("-" * 72)

    print(
        f"min reach distance:   "
        f"{result['min_reach_distance']:.4f} m"
    )

    print(
        f"max hand contacts:    "
        f"{result['max_hand_contacts']}"
    )

    print(
        f"max lift:             "
        f"{result['max_lift']:.4f} m"
    )

    print(
        f"min tray distance:    "
        f"{result['min_tray_distance']:.4f} m"
    )

    print()

    print(
        f"contact:              "
        f"{result['ever_contact']} "
        f"(first step {result['first_contact_step']})"
    )

    print(
        f"lifted > 4 cm:        "
        f"{result['ever_lifted']} "
        f"(first step {result['first_lift_step']})"
    )

    print(
        f"inside tray:          "
        f"{result['ever_inside_tray']} "
        f"(first step {result['first_inside_step']})"
    )

    print(
        f"tray floor contact:   "
        f"{result['ever_tray_floor_contact']} "
        f"(first step {result['first_floor_contact_step']})"
    )

    print(
        f"released in tray:     "
        f"{result['ever_released_in_tray']} "
        f"(first step {result['first_release_step']})"
    )

    print(
        f"SUCCESS:              "
        f"{result['ever_success']} "
        f"(first step {result['first_success_step']})"
    )

    print(
        f"IK failures:          "
        f"{result['ik_failures']}"
    )

    print(
        f"off table:            "
        f"{result['off_table']}"
    )

    print("\nSAC action statistics [dx, dy, dz, grasp]:")

    print(
        "  mean:",
        np.round(
            result["action_mean"],
            3,
        ),
    )

    print(
        "  std: ",
        np.round(
            result["action_std"],
            3,
        ),
    )

    print(
        "  min: ",
        np.round(
            result["action_min"],
            3,
        ),
    )

    print(
        "  max: ",
        np.round(
            result["action_max"],
            3,
        ),
    )

    print("\nLikely failure stage:")
    print(" ", diagnose(result))

    print("\nFinal environment info:")
    for key, value in result["final_info"].items():
        print(f"  {key}: {value}")

    print("=" * 72)



def _json_safe(value):
    """Convert numpy/scalar containers to JSON-safe Python values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {
            str(k): _json_safe(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def save_eval_results(
    results,
    model_path,
    stochastic,
    randomize_x,
    randomize_y,
    max_episode_steps,
    seed,
):
    """
    Save every evaluation run so results can be compared over time.

    Layout:
        <model folder>/eval_results/eval_YYYYMMDD_HHMMSS/
            episodes.csv
            summary.json
    """

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_dir = (
        model_path.parent
        / "eval_results"
        / f"eval_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    # --------------------------------------------------
    # Per-episode CSV
    # --------------------------------------------------

    csv_path = (
        output_dir
        / "episodes.csv"
    )

    fieldnames = [
        "episode",
        "return",
        "steps",
        "terminated",
        "truncated",
        "min_reach_distance",
        "max_hand_contacts",
        "max_lift",
        "min_tray_distance",
        "ever_contact",
        "ever_lifted",
        "ever_inside_tray",
        "ever_released_in_tray",
        "ever_tray_floor_contact",
        "ever_success",
        "ik_failures",
        "off_table",
        "first_contact_step",
        "first_lift_step",
        "first_inside_step",
        "first_release_step",
        "first_floor_contact_step",
        "first_success_step",
        "action_mean_dx",
        "action_mean_dy",
        "action_mean_dz",
        "action_mean_grasp",
        "action_std_dx",
        "action_std_dy",
        "action_std_dz",
        "action_std_grasp",
        "diagnosis",
    ]

    with csv_path.open(
        "w",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for result in results:
            action_mean = result[
                "action_mean"
            ]

            action_std = result[
                "action_std"
            ]

            writer.writerow({
                "episode":
                    result["episode"],

                "return":
                    result["return"],

                "steps":
                    result["steps"],

                "terminated":
                    result["terminated"],

                "truncated":
                    result["truncated"],

                "min_reach_distance":
                    result[
                        "min_reach_distance"
                    ],

                "max_hand_contacts":
                    result[
                        "max_hand_contacts"
                    ],

                "max_lift":
                    result["max_lift"],

                "min_tray_distance":
                    result[
                        "min_tray_distance"
                    ],

                "ever_contact":
                    result[
                        "ever_contact"
                    ],

                "ever_lifted":
                    result[
                        "ever_lifted"
                    ],

                "ever_inside_tray":
                    result[
                        "ever_inside_tray"
                    ],

                "ever_released_in_tray":
                    result[
                        "ever_released_in_tray"
                    ],

                "ever_tray_floor_contact":
                    result[
                        "ever_tray_floor_contact"
                    ],

                "ever_success":
                    result[
                        "ever_success"
                    ],

                "ik_failures":
                    result[
                        "ik_failures"
                    ],

                "off_table":
                    result[
                        "off_table"
                    ],

                "first_contact_step":
                    result[
                        "first_contact_step"
                    ],

                "first_lift_step":
                    result[
                        "first_lift_step"
                    ],

                "first_inside_step":
                    result[
                        "first_inside_step"
                    ],

                "first_release_step":
                    result[
                        "first_release_step"
                    ],

                "first_floor_contact_step":
                    result[
                        "first_floor_contact_step"
                    ],

                "first_success_step":
                    result[
                        "first_success_step"
                    ],

                "action_mean_dx":
                    float(action_mean[0]),

                "action_mean_dy":
                    float(action_mean[1]),

                "action_mean_dz":
                    float(action_mean[2]),

                "action_mean_grasp":
                    float(action_mean[3]),

                "action_std_dx":
                    float(action_std[0]),

                "action_std_dy":
                    float(action_std[1]),

                "action_std_dz":
                    float(action_std[2]),

                "action_std_grasp":
                    float(action_std[3]),

                "diagnosis":
                    diagnose(result),
            })

    # --------------------------------------------------
    # Aggregate summary JSON
    # --------------------------------------------------

    n = len(results)

    successes = sum(
        int(r["ever_success"])
        for r in results
    )

    contacts = sum(
        int(r["ever_contact"])
        for r in results
    )

    lifts = sum(
        int(r["ever_lifted"])
        for r in results
    )

    inside = sum(
        int(r["ever_inside_tray"])
        for r in results
    )

    releases = sum(
        int(r["ever_released_in_tray"])
        for r in results
    )

    floor_contacts = sum(
        int(
            r[
                "ever_tray_floor_contact"
            ]
        )
        for r in results
    )

    failure_counts = {}

    for result in results:
        label = diagnose(result)

        failure_counts[label] = (
            failure_counts.get(
                label,
                0,
            )
            + 1
        )

    summary = {
        "timestamp": timestamp,
        "model": str(model_path),
        "episodes": n,
        "evaluation_mode": (
            "stochastic"
            if stochastic
            else "deterministic"
        ),
        "seed": seed,
        "randomize_x": randomize_x,
        "randomize_y": randomize_y,
        "max_episode_steps":
            max_episode_steps,

        "mean_return": float(
            np.mean(
                [
                    r["return"]
                    for r in results
                ]
            )
        ),

        "std_return": float(
            np.std(
                [
                    r["return"]
                    for r in results
                ]
            )
        ),

        "success_rate":
            successes / n,

        "contact_rate":
            contacts / n,

        "lift_rate":
            lifts / n,

        "inside_tray_rate":
            inside / n,

        "release_in_tray_rate":
            releases / n,

        "tray_floor_contact_rate":
            floor_contacts / n,

        "mean_min_reach_distance_m":
            float(
                np.mean(
                    [
                        r[
                            "min_reach_distance"
                        ]
                        for r in results
                    ]
                )
            ),

        "mean_max_lift_m":
            float(
                np.mean(
                    [
                        r["max_lift"]
                        for r in results
                    ]
                )
            ),

        "mean_min_tray_distance_m":
            float(
                np.mean(
                    [
                        r[
                            "min_tray_distance"
                        ]
                        for r in results
                    ]
                )
            ),

        "total_ik_failures": int(
            sum(
                r["ik_failures"]
                for r in results
            )
        ),

        "failure_diagnoses":
            failure_counts,
    }

    summary_path = (
        output_dir
        / "summary.json"
    )

    with summary_path.open(
        "w"
    ) as f:
        json.dump(
            _json_safe(summary),
            f,
            indent=2,
        )

    return (
        output_dir,
        csv_path,
        summary_path,
    )

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        default=str(DEFAULT_MODEL),
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--render",
        action="store_true",
    )

    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Slow rendered evaluation to roughly real-time.",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print step-level diagnostics.",
    )

    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample SAC policy rather than using deterministic mean action.",
    )

    parser.add_argument(
        "--randomize-x",
        type=float,
        default=0.020,
    )

    parser.add_argument(
        "--randomize-y",
        type=float,
        default=0.025,
    )

    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=300,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    model_path = Path(
        args.model
    ).expanduser().resolve()

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found:\n{model_path}"
        )

    print("Loading SAC model:")
    print(model_path)

    # Exactly the same environment class used for training.
    env = StrawberrySACEnv(
        randomize_x=args.randomize_x,
        randomize_y=args.randomize_y,
        max_episode_steps=args.max_episode_steps,
        seed=args.seed,
    )

    model = SAC.load(
        str(model_path),
        env=env,
    )

    print("\nObservation space:", env.observation_space)
    print("Action space:", env.action_space)
    print(
        "Evaluation mode:",
        (
            "stochastic"
            if args.stochastic
            else "deterministic"
        ),
    )

    viewer = None

    if args.render:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(
            env.model,
            env.data,
        )

        # Similar useful third-person view.
        viewer.cam.lookat[:] = [
            0.43,
            -0.10,
            1.02,
        ]

        viewer.cam.distance = 1.8
        viewer.cam.azimuth = 140
        viewer.cam.elevation = -22

    results = []

    try:
        for ep in range(
            1,
            args.episodes + 1,
        ):
            result = evaluate_episode(
                model=model,
                env=env,
                episode_idx=ep,
                deterministic=not args.stochastic,
                viewer=viewer,
                realtime=args.realtime,
                verbose=args.verbose,
            )

            results.append(result)
            print_episode(result)

    finally:
        if viewer is not None:
            viewer.close()

        env.close()

    # --------------------------------------------------
    # Aggregate result
    # --------------------------------------------------

    successes = sum(
        int(r["ever_success"])
        for r in results
    )

    contacts = sum(
        int(r["ever_contact"])
        for r in results
    )

    lifts = sum(
        int(r["ever_lifted"])
        for r in results
    )

    inside = sum(
        int(r["ever_inside_tray"])
        for r in results
    )

    releases = sum(
        int(r["ever_released_in_tray"])
        for r in results
    )

    floor_contacts = sum(
        int(r["ever_tray_floor_contact"])
        for r in results
    )

    print("\n\n" + "#" * 72)
    print("EVALUATION SUMMARY")
    print("#" * 72)

    n = len(results)

    print(
        f"episodes:              {n}"
    )

    print(
        f"mean return:           "
        f"{np.mean([r['return'] for r in results]):.2f}"
    )

    print(
        f"success rate:          "
        f"{successes / n:.1%}"
    )

    print()

    print(
        f"made contact:          "
        f"{contacts}/{n} ({contacts/n:.1%})"
    )

    print(
        f"lifted > 4 cm:         "
        f"{lifts}/{n} ({lifts/n:.1%})"
    )

    print(
        f"entered tray:          "
        f"{inside}/{n} ({inside/n:.1%})"
    )

    print(
        f"released in tray:      "
        f"{releases}/{n} ({releases/n:.1%})"
    )

    print(
        f"tray floor contact:    "
        f"{floor_contacts}/{n} ({floor_contacts/n:.1%})"
    )

    print("\nFailure diagnoses:")

    counts = {}

    for result in results:
        label = diagnose(result)

        counts[label] = (
            counts.get(label, 0)
            + 1
        )

    for label, count in counts.items():
        print(
            f"  {count}/{n}: {label}"
        )

    (
        eval_output_dir,
        episodes_csv,
        summary_json,
    ) = save_eval_results(
        results=results,
        model_path=model_path,
        stochastic=args.stochastic,
        randomize_x=args.randomize_x,
        randomize_y=args.randomize_y,
        max_episode_steps=args.max_episode_steps,
        seed=args.seed,
    )

    print("\nSaved evaluation results:")
    print(
        "  folder:",
        eval_output_dir,
    )
    print(
        "  episodes:",
        episodes_csv,
    )
    print(
        "  summary:",
        summary_json,
    )


if __name__ == "__main__":
    main()
