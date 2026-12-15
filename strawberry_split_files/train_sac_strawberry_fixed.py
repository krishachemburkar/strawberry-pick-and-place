"""
Train SAC on the existing Unitree G1 strawberry pick-and-place scene.

IMPORTANT:
- This file does NOT modify strawberry_main.py, strawberry_policy.py,
  strawberry_scene.py, or strawberry_control.py.
- It reuses strawberry_scene.build_model() and strawberry_control.ik().
- SAC controls only:
      [dx, dy, dz, grasp]
  and the existing IK converts wrist targets into G1 joint targets.
- Training is headless for speed.

Put this file directly inside your existing `strawberry/` folder, next to:
    strawberry_config.py
    strawberry_scene.py
    strawberry_control.py
    strawberry_policy.py
    strawberry_main.py

Install once:
    pip install stable-baselines3 gymnasium

Run:
    python train_sac_strawberry.py --timesteps 300000

A checkpoint is written periodically, so Ctrl+C will not lose everything.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from strawberry_config import (
    ROOT,
    TABLE_POS,
    TABLE_SIZE,
    STRAWBERRY_HALF_HEIGHT,
    STRAWBERRY_XY,
    TRAY_CENTER,
)
from strawberry_scene import build_model
from strawberry_control import home_pose, ik
from strawberry_policy import contacts, placement_state


# ---------------------------------------------------------------------
# RL design
# ---------------------------------------------------------------------

# Same strawberry-specific wrist/grasp geometry used by the working
# scripted pick-and-place policy.
GRASP_OFFSET = np.array([0.120, 0.030, 0.000], dtype=np.float64)

# SAC outputs [-1, 1]. The first 3 dimensions become a small Cartesian
# wrist delta at each control step.
MAX_WRIST_DELTA = 0.0075  # metres / RL step; smaller for robust local IK

# 50 ms control period. MuJoCo itself still runs at 1 kHz.
CONTROL_DT = 0.05

# Keep the IK target in a reachable manipulation workspace.
WORKSPACE_LOW = np.array([0.25, -0.42, 0.93], dtype=np.float64)
WORKSPACE_HIGH = np.array([0.62, 0.20, 1.35], dtype=np.float64)

# Initial strawberry randomization. Keep it small for the first SAC run.
DEFAULT_RANDOMIZE_X = 0.020
DEFAULT_RANDOMIZE_Y = 0.025

# Known successful right-hand closure from the working scripted policy.
CLOSED_HAND = {
    "right_hand_thumb_0_joint": 0.55,
    "right_hand_thumb_1_joint": -0.75,
    "right_hand_thumb_2_joint": -1.25,
    "right_hand_index_0_joint": 1.25,
    "right_hand_index_1_joint": 1.40,
    "right_hand_middle_0_joint": 1.25,
    "right_hand_middle_1_joint": 1.40,
}


class StrawberrySACEnv(gym.Env):
    """
    Gymnasium wrapper around the existing G1 strawberry MuJoCo scene.

    Observation (20 floats):
        wrist xyz                         3
        fruit xyz                         3
        fruit linear/angular velocity     6
        wrist -> grasp target vector      3
        fruit xy -> tray vector           2
        number of right-hand contacts     1
        support contact                   1
        current grasp amount              1

    Action (4 floats):
        dx, dy, dz, grasp
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        randomize_x=DEFAULT_RANDOMIZE_X,
        randomize_y=DEFAULT_RANDOMIZE_Y,
        max_episode_steps=300,
        seed=None,
    ):
        super().__init__()

        self.model = build_model()
        self.data = mujoco.MjData(self.model)

        self.randomize_x = float(randomize_x)
        self.randomize_y = float(randomize_y)
        self.max_episode_steps = int(max_episode_steps)

        self.np_random = np.random.default_rng(seed)

        # Existing Unitree position actuators.
        self.actuator_joint_ids = self.model.actuator_trnid[:, 0]
        self.qpos_addresses = self.model.jnt_qposadr[self.actuator_joint_ids]
        self.dof_addresses = self.model.jnt_dofadr[self.actuator_joint_ids]

        self.actuator_ids = {
            self.model.actuator(i).name: i
            for i in range(self.model.nu)
        }

        self.hand_ids = np.array(
            [
                i
                for i in range(self.model.nu)
                if "right_hand" in self.model.actuator(i).name
            ],
            dtype=np.int32,
        )

        self.closed_hand_target = np.zeros(self.model.nu, dtype=np.float64)
        for name, value in CLOSED_HAND.items():
            if name in self.actuator_ids:
                self.closed_hand_target[self.actuator_ids[name]] = value

        self.fruit_joint = self.model.joint("fruit_free")
        self.fruit_qpos_adr = int(self.fruit_joint.qposadr[0])
        self.fruit_dof_adr = int(self.fruit_joint.dofadr[0])

        self.wrist_body_id = self.model.body("right_wrist_yaw_link").id

        self.table_top_z = float(TABLE_POS[2] + TABLE_SIZE[2])
        self.nominal_fruit_z = (
            self.table_top_z
            + float(STRAWBERRY_HALF_HEIGHT)
            + 0.001
        )

        self.physics_steps_per_action = max(
            1,
            int(round(CONTROL_DT / self.model.opt.timestep)),
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(4,),
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(20,),
            dtype=np.float32,
        )

        self.target_ctrl = np.zeros(self.model.nu, dtype=np.float64)
        self.desired_wrist = np.zeros(3, dtype=np.float64)
        self.grasp_amount = 0.0
        self.initial_fruit_z = self.nominal_fruit_z
        self.step_count = 0
        self.consecutive_ik_failures = 0

        self.prev_reach_dist = 0.0
        self.prev_tray_dist = 0.0
        self.prev_fruit_z = self.nominal_fruit_z

        # One-time reward milestones. These prevent the policy from
        # farming contact/grasp reward for hundreds of timesteps.
        self.contact_bonus_given = False
        self.secure_grasp_bonus_given = False
        self.lift_1cm_bonus_given = False
        self.lift_2cm_bonus_given = False
        self.lift_4cm_bonus_given = False
        self.inside_tray_bonus_given = False

    # -----------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------

    def _fruit_position(self):
        return self.data.body("fruit").xpos.copy()

    def _wrist_position(self):
        return self.data.body("right_wrist_yaw_link").xpos.copy()

    def _fruit_velocity(self):
        return self.data.qvel[
            self.fruit_dof_adr : self.fruit_dof_adr + 6
        ].copy()

    def _grasp_target_position(self):
        return self._fruit_position() - GRASP_OFFSET

    def _set_hand_from_scalar(self, ctrl, amount):
        """
        amount = 0 -> fully open
        amount = 1 -> known successful closed-hand pose
        """
        ctrl[self.hand_ids] = (
            amount * self.closed_hand_target[self.hand_ids]
        )

    def _apply_bias_compensation(self):
        self.data.qfrc_applied[:] = 0.0
        self.data.qfrc_applied[self.dof_addresses] = (
            self.data.qfrc_bias[self.dof_addresses]
        )

    def _physics_rollout(self):
        for _ in range(self.physics_steps_per_action):
            self.data.ctrl[:] = self.target_ctrl
            self._apply_bias_compensation()
            mujoco.mj_step(self.model, self.data)

    def _get_obs(self):
        wrist = self._wrist_position()
        fruit = self._fruit_position()
        fruit_vel = self._fruit_velocity()

        hand_contacts, support = contacts(self.model, self.data)

        wrist_to_grasp = self._grasp_target_position() - wrist
        fruit_to_tray_xy = TRAY_CENTER - fruit[:2]

        obs = np.concatenate(
            [
                wrist,                              # 3
                fruit,                              # 3
                fruit_vel,                          # 6
                wrist_to_grasp,                     # 3
                fruit_to_tray_xy,                   # 2
                [float(len(hand_contacts))],        # 1
                [float(support)],                   # 1
                [float(self.grasp_amount)],         # 1
            ]
        ).astype(np.float32)

        return obs

    def _distances(self):
        wrist = self._wrist_position()
        fruit = self._fruit_position()

        reach_dist = float(
            np.linalg.norm(
                wrist - self._grasp_target_position()
            )
        )

        tray_dist = float(
            np.linalg.norm(
                fruit[:2] - TRAY_CENTER
            )
        )

        return reach_dist, tray_dist

    def _is_off_table(self):
        fruit = self._fruit_position()

        x_min = TABLE_POS[0] - TABLE_SIZE[0] - 0.05
        x_max = TABLE_POS[0] + TABLE_SIZE[0] + 0.05
        y_min = TABLE_POS[1] - TABLE_SIZE[1] - 0.05
        y_max = TABLE_POS[1] + TABLE_SIZE[1] + 0.05

        return bool(
            fruit[2] < self.table_top_z - 0.08
            or fruit[0] < x_min
            or fruit[0] > x_max
            or fruit[1] < y_min
            or fruit[1] > y_max
        )

    # -----------------------------------------------------------------
    # Gymnasium API
    # -----------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        if seed is not None:
            self.np_random = np.random.default_rng(seed)

        mujoco.mj_resetData(self.model, self.data)

        # -------------------------------------------------------------
        # Randomize the strawberry on the table.
        # -------------------------------------------------------------
        fruit_x = float(
            STRAWBERRY_XY[0]
            + self.np_random.uniform(
                -self.randomize_x,
                self.randomize_x,
            )
        )

        fruit_y = float(
            STRAWBERRY_XY[1]
            + self.np_random.uniform(
                -self.randomize_y,
                self.randomize_y,
            )
        )

        self.data.qpos[
            self.fruit_qpos_adr : self.fruit_qpos_adr + 3
        ] = [fruit_x, fruit_y, self.nominal_fruit_z]

        self.data.qpos[
            self.fruit_qpos_adr + 3 : self.fruit_qpos_adr + 7
        ] = [1.0, 0.0, 0.0, 0.0]

        self.data.qvel[
            self.fruit_dof_adr : self.fruit_dof_adr + 6
        ] = 0.0

        # -------------------------------------------------------------
        # Start the G1 directly in a READY pose, just like the working
        # scripted controller. SAC learns everything after READY.
        # -------------------------------------------------------------
        seed_pose = home_pose(self.model)

        self.data.qpos[self.qpos_addresses] = seed_pose
        self.data.ctrl[:] = seed_pose
        mujoco.mj_forward(self.model, self.data)

        fruit_pos = self._fruit_position()

        ready_position = (
            fruit_pos
            - GRASP_OFFSET
            + np.array([-0.05, 0.0, 0.14])
        )

        try:
            ready = ik(
                self.model,
                seed_pose,
                ready_position,
            )
        except RuntimeError:
            # Extremely unlikely with the small randomization above.
            ready = seed_pose.copy()

        # Hand starts open.
        self._set_hand_from_scalar(ready, 0.0)

        self.target_ctrl = ready.copy()

        self.data.qpos[self.qpos_addresses] = ready
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = ready

        mujoco.mj_forward(self.model, self.data)

        # Short settle without changing the task.
        for _ in range(50):
            self._apply_bias_compensation()
            self.data.ctrl[:] = self.target_ctrl
            mujoco.mj_step(self.model, self.data)

        self.data.time = 0.0

        self.desired_wrist = self._wrist_position()
        self.grasp_amount = 0.0
        self.initial_fruit_z = float(self._fruit_position()[2])
        self.step_count = 0
        self.consecutive_ik_failures = 0

        self.prev_reach_dist, self.prev_tray_dist = self._distances()
        self.prev_fruit_z = float(self._fruit_position()[2])

        self.contact_bonus_given = False
        self.secure_grasp_bonus_given = False
        self.lift_1cm_bonus_given = False
        self.lift_2cm_bonus_given = False
        self.lift_4cm_bonus_given = False
        self.inside_tray_bonus_given = False

        return self._get_obs(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        action = np.clip(action, -1.0, 1.0)

        self.step_count += 1

        # -------------------------------------------------------------
        # 1) SAC chooses a Cartesian wrist delta.
        # -------------------------------------------------------------
        # Keep the last reachable Cartesian wrist target.
        previous_desired_wrist = self.desired_wrist.copy()

        requested_delta = (
            action[:3]
            * MAX_WRIST_DELTA
        )

        ik_failed = True
        next_ctrl = self.target_ctrl.copy()
        accepted_target = previous_desired_wrist.copy()

        # Try the SAC-requested Cartesian move first. If it is too large
        # for the local IK solver, progressively shrink it instead of
        # repeatedly asking for the same unreachable point.
        for scale in (
            1.0,
            0.5,
            0.25,
            0.125,
        ):
            candidate_target = np.clip(
                previous_desired_wrist
                + scale * requested_delta,
                WORKSPACE_LOW,
                WORKSPACE_HIGH,
            )

            try:
                candidate_ctrl = ik(
                    self.model,
                    self.target_ctrl,
                    candidate_target,
                )

                next_ctrl = candidate_ctrl
                accepted_target = candidate_target
                ik_failed = False
                break

            except RuntimeError:
                continue

        # Only commit a Cartesian target if IK found a valid solution.
        self.desired_wrist = accepted_target

        if ik_failed:
            self.consecutive_ik_failures += 1
        else:
            self.consecutive_ik_failures = 0

        # -------------------------------------------------------------
        # 2) SAC chooses continuous hand closure.
        #    -1 -> open, +1 -> closed.
        # -------------------------------------------------------------
        self.grasp_amount = float((action[3] + 1.0) * 0.5)
        self._set_hand_from_scalar(next_ctrl, self.grasp_amount)

        self.target_ctrl = next_ctrl

        # -------------------------------------------------------------
        # 3) Advance MuJoCo for one RL control period.
        # -------------------------------------------------------------
        self._physics_rollout()

        # -------------------------------------------------------------
        # Reward
        # -------------------------------------------------------------
        reward = 0.0

        fruit = self._fruit_position()
        reach_dist, tray_dist = self._distances()

        hand_contacts, support_contact = contacts(
            self.model,
            self.data,
        )

        placement = placement_state(
            self.model,
            self.data,
        )

        # -------------------------------------------------------------
        # Stage-aware reward
        #
        # IMPORTANT:
        # Do NOT give a large contact/grasp bonus every timestep.
        # The previous reward let SAC earn ~0.68 reward/step simply by
        # pressing the strawberry into the table with a closed hand.
        # -------------------------------------------------------------

        # 1) Reach: signed progress, so moving away loses the reward.
        reach_progress = self.prev_reach_dist - reach_dist
        reward += 25.0 * reach_progress

        n_contacts = len(hand_contacts)

        # 2) Contact: one-time discovery bonus only.
        if (
            n_contacts >= 1
            and not self.contact_bonus_given
        ):
            reward += 1.0
            self.contact_bonus_given = True

        # 3) Secure grasp: also a one-time milestone.
        secure_grasp = bool(
            n_contacts >= 2
            and self.grasp_amount >= 0.60
        )

        if (
            secure_grasp
            and not self.secure_grasp_bonus_given
        ):
            reward += 2.0
            self.secure_grasp_bonus_given = True

        # 4) Lift.
        lift_height = float(
            fruit[2]
            - self.initial_fruit_z
        )

        dz = float(
            fruit[2]
            - self.prev_fruit_z
        )

        # Once the hand has contacted the fruit, actual vertical fruit
        # movement matters much more. Positive dz is rewarded and
        # negative dz is penalized.
        if (
            n_contacts >= 1
            or lift_height > 0.005
        ):
            reward += 150.0 * dz
        else:
            reward += 30.0 * dz

        # Discourage the learned "push down + squeeze" behaviour.
        if (
            n_contacts >= 1
            and action[2] < 0.0
        ):
            reward -= (
                0.05
                * float(-action[2])
            )

        # One-time lift milestones give SAC a gradient before the full
        # 4 cm lifted criterion is reached.
        if (
            lift_height > 0.01
            and not self.lift_1cm_bonus_given
        ):
            reward += 1.0
            self.lift_1cm_bonus_given = True

        if (
            lift_height > 0.02
            and not self.lift_2cm_bonus_given
        ):
            reward += 2.0
            self.lift_2cm_bonus_given = True

        if (
            lift_height > 0.04
            and not self.lift_4cm_bonus_given
        ):
            reward += 5.0
            self.lift_4cm_bonus_given = True

        lifted = bool(
            lift_height > 0.04
        )

        # 5) Transport toward tray only after the fruit is truly lifted.
        if lifted:
            tray_progress = (
                self.prev_tray_dist
                - tray_dist
            )
            reward += 30.0 * tray_progress

        # 6) Entering the tray is a one-time milestone, not a reward
        # that can be farmed by sitting there.
        if (
            placement["inside_tray"]
            and not self.inside_tray_bonus_given
        ):
            reward += 10.0
            self.inside_tray_bonus_given = True

        # Small time/action costs discourage camping and oscillation.
        reward -= 0.005
        reward -= (
            0.002
            * float(
                np.square(
                    action[:3]
                ).sum()
            )
        )

        if ik_failed:
            reward -= 0.5

        # -------------------------------------------------------------
        # Termination
        # -------------------------------------------------------------
        success = bool(
            placement["inside_tray"]
            and placement["tray_floor_contact"]
            and not placement["hand_contact"]
        )

        terminated = False

        # If even the progressively reduced Cartesian moves fail for
        # several consecutive steps, end the episode rather than wasting
        # the remaining horizon in a frozen state.
        if self.consecutive_ik_failures >= 8:
            reward -= 5.0
            terminated = True

        if success:
            reward += 100.0
            terminated = True

        off_table = self._is_off_table()

        if off_table:
            reward -= 25.0
            terminated = True

        truncated = bool(
            self.step_count >= self.max_episode_steps
        )

        self.prev_reach_dist = reach_dist
        self.prev_tray_dist = tray_dist
        self.prev_fruit_z = float(fruit[2])

        info = {
            "is_success": success,
            "off_table": off_table,
            "ik_failed": ik_failed,
            "consecutive_ik_failures": self.consecutive_ik_failures,
            "reach_distance": reach_dist,
            "tray_distance": tray_dist,
            "fruit_height": float(fruit[2]),
            "lift_height": float(
                fruit[2]
                - self.initial_fruit_z
            ),
            "grasp_amount": float(self.grasp_amount),
            "hand_contacts": n_contacts,
            "inside_tray": placement["inside_tray"],
            "tray_floor_contact": placement["tray_floor_contact"],
        }

        return (
            self._get_obs(),
            float(reward),
            terminated,
            truncated,
            info,
        )

    def close(self):
        pass


def train(args):
    try:
        from stable_baselines3 import SAC
        from stable_baselines3.common.callbacks import CheckpointCallback
        from stable_baselines3.common.monitor import Monitor
    except ImportError as exc:
        raise SystemExit(
            "\nStable-Baselines3 is not installed in this environment.\n"
            "Run:\n"
            "    pip install stable-baselines3 gymnasium\n"
        ) from exc

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    env = StrawberrySACEnv(
        randomize_x=args.randomize_x,
        randomize_y=args.randomize_y,
        max_episode_steps=args.max_episode_steps,
        seed=args.seed,
    )

    env = Monitor(
        env,
        filename=str(output_dir / "monitor.csv"),
        info_keywords=("is_success",),
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=args.checkpoint_every,
        save_path=str(checkpoint_dir),
        name_prefix="sac_strawberry",
        save_replay_buffer=True,
    )

    model = SAC(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        buffer_size=args.buffer_size,
        learning_starts=args.learning_starts,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        policy_kwargs={
            "net_arch": [256, 256],
        },
        tensorboard_log=str(output_dir / "tensorboard"),
        verbose=1,
        seed=args.seed,
        device="auto",
    )

    print("\n============================================================")
    print("Starting SAC training")
    print("Action: [dx, dy, dz, grasp]")
    print("Low-level control: existing G1 IK")
    print(f"Timesteps: {args.timesteps:,}")
    print(f"Output: {output_dir.resolve()}")
    print("Your existing scripted pick-and-place files are NOT modified.")
    print("============================================================\n")

    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=checkpoint_callback,
            progress_bar=True,
        )

    except KeyboardInterrupt:
        print("\nTraining interrupted. Saving current model...")

    finally:
        final_path = output_dir / "sac_strawberry_final"
        model.save(str(final_path))

        try:
            model.save_replay_buffer(
                str(output_dir / "sac_strawberry_replay_buffer")
            )
        except Exception as exc:
            print(f"Replay-buffer save warning: {exc}")

        env.close()

        print("\nSaved:")
        print(f"  model: {final_path}.zip")
        print(f"  checkpoints: {checkpoint_dir}")
        print(f"  monitor log: {output_dir / 'monitor.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Train SAC on the existing Unitree G1 strawberry "
            "pick-and-place scene without modifying the scripted policy."
        )
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=300_000,
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "rl_runs" / "sac_strawberry_v2"),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--randomize-x",
        type=float,
        default=DEFAULT_RANDOMIZE_X,
        help="Half-width of strawberry x randomization in metres.",
    )

    parser.add_argument(
        "--randomize-y",
        type=float,
        default=DEFAULT_RANDOMIZE_Y,
        help="Half-width of strawberry y randomization in metres.",
    )

    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=300,
    )

    parser.add_argument(
        "--learning-starts",
        type=int,
        default=5_000,
    )

    parser.add_argument(
        "--buffer-size",
        type=int,
        default=250_000,
    )

    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=25_000,
    )

    train(parser.parse_args())
