from dataclasses import dataclass

import numpy as np

from strawberry_config import (
    TRAY_CENTER,
    TRAY_HALF,
    STRAWBERRY_HALF_HEIGHT,
)
from strawberry_control import ik


def contacts(model, data):
    fruit_geom = model.geom(
        "fruit_geom"
    ).id

    hand = set()
    support = False

    for contact in data.contact:
        if (
            fruit_geom
            not in (
                contact.geom1,
                contact.geom2,
            )
            or contact.dist > 0.001
        ):
            continue

        other = (
            contact.geom2
            if contact.geom1 == fruit_geom
            else contact.geom1
        )

        body = model.body(
            model.geom_bodyid[other]
        ).name

        if (
            body.startswith("right_hand")
            or body
            == "right_wrist_yaw_link"
        ):
            hand.add(body)
        else:
            support = True

    return sorted(hand), support


def placement_state(model, data):
    """
    Return strawberry placement diagnostics.

    The old implementation transformed every mesh vertex into world
    coordinates. In long RL rollouts that path produced occasional
    non-finite values and:
        RuntimeWarning: invalid value encountered in matmul

    For task success we only need a reliable conservative test that the
    strawberry is fully inside the tray. The YCB strawberry bounds are
    approximately 4.5 cm wide/deep, so use a 2.3 cm XY half-extent and
    the measured STRAWBERRY_HALF_HEIGHT from strawberry_config.py.
    """

    fruit_geom = model.geom(
        "fruit_geom"
    ).id

    tray_floor = model.geom(
        "tray_floor"
    ).id

    # The free-joint body position is the strawberry centre used by the
    # RL environment. Avoid mesh-vertex transforms entirely.
    fruit_center = np.asarray(
        data.body("fruit").xpos,
        dtype=np.float64,
    )

    # From the measured YCB bounds:
    # x span ~= 4.52 cm, y span ~= 4.53 cm.
    strawberry_half_xy = np.array(
        [0.023, 0.023],
        dtype=np.float64,
    )

    floor_height = float(
        data.geom_xpos[
            tray_floor, 2
        ]
        + model.geom(
            "tray_floor"
        ).size[2]
    )

    low_xy = (
        fruit_center[:2]
        - strawberry_half_xy
    )

    high_xy = (
        fruit_center[:2]
        + strawberry_half_xy
    )

    fruit_low_z = float(
        fruit_center[2]
        - STRAWBERRY_HALF_HEIGHT
    )

    fruit_high_z = float(
        fruit_center[2]
        + STRAWBERRY_HALF_HEIGHT
    )

    finite_pose = bool(
        np.all(
            np.isfinite(
                fruit_center
            )
        )
    )

    inside = bool(
        finite_pose
        and np.all(
            low_xy
            > TRAY_CENTER
            - TRAY_HALF
        )
        and np.all(
            high_xy
            < TRAY_CENTER
            + TRAY_HALF
        )
        and fruit_low_z
        > floor_height - 0.002
        and fruit_high_z
        < floor_height + 0.12
    )

    floor_contact = any(
        fruit_geom
        in (
            c.geom1,
            c.geom2,
        )
        and tray_floor
        in (
            c.geom1,
            c.geom2,
        )
        and c.dist <= 0.001
        for c in data.contact
    )

    hand, _ = contacts(
        model,
        data,
    )

    dof = model.joint(
        "fruit_free"
    ).dofadr[0]

    speed = float(
        np.linalg.norm(
            data.qvel[
                dof:dof + 3
            ]
        )
    )

    angular_speed = float(
        np.linalg.norm(
            data.qvel[
                dof + 3:dof + 6
            ]
        )
    )

    diagnostic_passed = (
        inside
        and floor_contact
        and not hand
        and speed < 0.01
        and angular_speed < 0.1
    )

    return {
        "inside_tray": inside,
        "tray_floor_contact": floor_contact,
        "hand_contact": bool(hand),
        "speed_m_s": speed,
        "angular_speed_rad_s": angular_speed,
        "passed": diagnostic_passed,
    }


@dataclass
class Observation:
    joint_position: np.ndarray
    wrist_position: np.ndarray
    fruit_position: np.ndarray
    hand_contacts: tuple[str, ...]
    support_contact: bool
    placement: dict


def observe(
    model,
    data,
    joint_qpos_addresses,
):
    hand, support = contacts(
        model,
        data,
    )

    return Observation(
        joint_position=data.qpos[
            joint_qpos_addresses
        ].copy(),
        wrist_position=data.body(
            "right_wrist_yaw_link"
        ).xpos.copy(),
        fruit_position=data.body(
            "fruit"
        ).xpos.copy(),
        hand_contacts=tuple(hand),
        support_contact=support,
        placement=placement_state(
            model,
            data,
        ),
    )


class PickPlacePolicy:
    """Closed-loop strawberry pick/place state machine."""

    ORDER = (
        "READY",
        "APPROACH",
        "ALIGN",
        "GRASP",
        "LIFT",
        "HOLD",
        "TRANSFER",
        "LOWER",
        "RELEASE",
        "RETREAT",
        "SETTLE",
        "SUCCESS",
    )

    # (nominal movement time, timeout)
    TIMING = {
        "READY": (0.40, 2.0),
        "APPROACH": (2.35, 5.0),
        "ALIGN": (1.55, 4.0),
        "GRASP": (1.8, 4.0),
        "LIFT": (2.6, 5.0),
        "HOLD": (0.45, 3.0),
        "TRANSFER": (2.7, 5.0),
        "LOWER": (1.8, 4.0),
        "RELEASE": (1.8, 4.0),
        "RETREAT": (1.8, 4.0),
        "SETTLE": (0.5, 6.0),
    }

    def __init__(
        self,
        model,
        initial_joint_position,
        initial_fruit_position,
    ):
        self.model = model

        self.state = "READY"
        self.state_time = 0.0
        self.total_time = 0.0

        self.failed_reason = None

        self.initial_fruit_height = float(
            initial_fruit_position[2]
        )

        self.hand_ids = np.array([
            i
            for i in range(model.nu)
            if "right_hand"
            in model.actuator(i).name
        ])

        self.motion_ids = np.array([
            i
            for i in range(model.nu)
            if "right_hand"
            not in model.actuator(i).name
        ])

        self.targets = (
            self._initial_targets(
                initial_joint_position,
                initial_fruit_position,
            )
        )

        self.start_action = (
            initial_joint_position.copy()
        )

        self.hold_time = 0.0
        self.grasp_contact_time = 0.0
        self.placement_time = 0.0

        self.transitions = []

    def _initial_targets(
        self,
        seed,
        initial_fruit_position,
    ):
        fruit = np.asarray(
            initial_fruit_position
        )

        # Strawberry-specific offset:
        # deeper and more centered in hand.
        grasp_offset = np.array([
            0.120,
            0.030,
            0.000,
        ])

        grasp = ik(
            self.model,
            seed,
            fruit - grasp_offset,
        )

        # Approach from above.
        approach = ik(
            self.model,
            grasp,
            fruit
            - grasp_offset
            + np.array([
                0.0,
                0.0,
                0.14,
            ]),
        )

        # Start above table.
        ready = ik(
            self.model,
            approach,
            fruit
            - grasp_offset
            + np.array([
                -0.05,
                0.0,
                0.14,
            ]),
        )

        # Strawberry-specific finger closure.
        closed = grasp.copy()

        for name, value in {
            "thumb_0": 0.55,
            "thumb_1": -0.75,
            "thumb_2": -1.25,
            "index_0": 1.25,
            "index_1": 1.40,
            "middle_0": 1.25,
            "middle_1": 1.40,
        }.items():
            closed[
                self.model.actuator(
                    f"right_hand_{name}_joint"
                ).id
            ] = value

        # Lift while preserving the same grip.
        lifted = ik(
            self.model,
            grasp,
            fruit
            - grasp_offset
            + np.array([
                0.0,
                0.0,
                0.14,
            ]),
        )

        lifted[
            self.hand_ids
        ] = closed[
            self.hand_ids
        ]

        return {
            "READY": ready,
            "APPROACH": approach,
            "ALIGN": grasp,
            "GRASP": closed,
            "LIFT": lifted,
            "HOLD": lifted,
        }

    @staticmethod
    def _smoothstep(value):
        value = np.clip(
            value,
            0.0,
            1.0,
        )

        return (
            value**3
            * (
                10
                - 15 * value
                + 6 * value**2
            )
        )

    def _joint_close(
        self,
        observation,
        tolerance=0.035,
    ):
        error = (
            observation.joint_position
            - self.targets[self.state]
        )

        return (
            float(
                np.max(
                    np.abs(
                        error[
                            self.motion_ids
                        ]
                    )
                )
            )
            < tolerance
        )

    def _transition(
        self,
        next_state,
        observation,
    ):
        self.transitions.append({
            "from": self.state,
            "to": next_state,
            "time_s": self.total_time,
            "fruit_xyz": (
                observation
                .fruit_position
                .tolist()
            ),
            "hand_contacts": list(
                observation.hand_contacts
            ),
        })

        self.start_action = (
            self.targets[
                self.state
            ].copy()
        )

        self.state = next_state
        self.state_time = 0.0

    def _plan_placement(
        self,
        observation,
    ):
        # Preserve observed fruit-to-wrist
        # offset after grasp.
        offset = (
            observation.fruit_position
            - observation.wrist_position
        )

        transfer = ik(
            self.model,
            self.targets["HOLD"],
            np.r_[
                TRAY_CENTER,
                observation
                .fruit_position[2],
            ]
            - offset,
        )

        transfer[
            self.hand_ids
        ] = self.targets[
            "GRASP"
        ][
            self.hand_ids
        ]

        lower = ik(
            self.model,
            transfer,
            np.r_[
                TRAY_CENTER,
                1.0,
            ]
            - offset,
        )

        lower[
            self.hand_ids
        ] = self.targets[
            "GRASP"
        ][
            self.hand_ids
        ]

        released = lower.copy()

        released[
            self.hand_ids
        ] = 0.0

        retreat = ik(
            self.model,
            released,
            np.r_[
                TRAY_CENTER,
                1.20,
            ]
            - offset,
        )

        self.targets.update({
            "TRANSFER": transfer,
            "LOWER": lower,
            "RELEASE": released,
            "RETREAT": retreat,
            "SETTLE": retreat,
        })

    def act(
        self,
        observation,
        dt,
    ):
        if self.state in (
            "SUCCESS",
            "FAILED",
        ):
            return (
                observation
                .joint_position
                .copy()
            )

        self.state_time += dt
        self.total_time += dt

        move_time, timeout = (
            self.TIMING[
                self.state
            ]
        )

        if (
            self.state == "READY"
            and self._joint_close(
                observation
            )
        ):
            self._transition(
                "APPROACH",
                observation,
            )

        elif (
            self.state == "APPROACH"
            and self.state_time
            >= move_time
            and self._joint_close(
                observation
            )
        ):
            self._transition(
                "ALIGN",
                observation,
            )

        elif (
            self.state == "ALIGN"
            and self.state_time
            >= move_time
            and self._joint_close(
                observation,
                0.05,
            )
        ):
            self._transition(
                "GRASP",
                observation,
            )

        elif self.state == "GRASP":
            grasped = (
                len(
                    observation.hand_contacts
                )
                >= 2
            )

            self.grasp_contact_time = (
                self.grasp_contact_time + dt
                if grasped
                else 0.0
            )

            if (
                self.grasp_contact_time
                >= 0.40
                and self.state_time
                >= move_time
            ):
                self._transition(
                    "LIFT",
                    observation,
                )

        elif (
            self.state == "LIFT"
            and self.state_time
            >= move_time
            and observation
            .fruit_position[2]
            > self.initial_fruit_height
            + 0.10
            and not observation
            .support_contact
        ):
            self._transition(
                "HOLD",
                observation,
            )

        elif self.state == "HOLD":
            stable = (
                len(
                    observation.hand_contacts
                )
                >= 2
                and not observation
                .support_contact
            )

            self.hold_time = (
                self.hold_time + dt
                if stable
                else 0.0
            )

            if self.hold_time >= 0.75:
                self._plan_placement(
                    observation
                )

                self._transition(
                    "TRANSFER",
                    observation,
                )

        elif (
            self.state == "TRANSFER"
            and self.state_time
            >= move_time
            and self._joint_close(
                observation,
                0.05,
            )
        ):
            self._transition(
                "LOWER",
                observation,
            )

        elif (
            self.state == "LOWER"
            and self.state_time
            >= move_time
            and self._joint_close(
                observation,
                0.05,
            )
        ):
            self._transition(
                "RELEASE",
                observation,
            )

        elif (
            self.state == "RELEASE"
            and self.state_time
            >= move_time
        ):
            supported_in_tray = (
                observation
                .placement[
                    "inside_tray"
                ]
                and observation
                .placement[
                    "tray_floor_contact"
                ]
            )

            if supported_in_tray:
                self._transition(
                    "RETREAT",
                    observation,
                )

        elif (
            self.state == "RETREAT"
            and self.state_time
            >= move_time
            and self._joint_close(
                observation,
                0.05,
            )
        ):
            self._transition(
                "SETTLE",
                observation,
            )

        elif self.state == "SETTLE":
            placed = (
                observation
                .placement[
                    "inside_tray"
                ]
                and observation
                .placement[
                    "tray_floor_contact"
                ]
                and not observation
                .placement[
                    "hand_contact"
                ]
            )

            self.placement_time = (
                self.placement_time + dt
                if placed
                else 0.0
            )

            if (
                self.placement_time
                >= 0.20
            ):
                print(
                    "Placement stable -> SUCCESS",
                    flush=True,
                )

                self._transition(
                    "SUCCESS",
                    observation,
                )

        if (
            self.state
            not in (
                "SUCCESS",
                "FAILED",
            )
            and self.state_time
            > timeout
        ):
            self.failed_reason = (
                "timeout waiting for "
                "feedback condition in "
                f"{self.state}"
            )

            self._transition(
                "FAILED",
                observation,
            )

            return (
                observation
                .joint_position
                .copy()
            )

        if self.state in (
            "SUCCESS",
            "FAILED",
        ):
            return (
                observation
                .joint_position
                .copy()
            )

        move_time = self.TIMING[
            self.state
        ][0]

        blend = self._smoothstep(
            self.state_time
            / move_time
        )

        return (
            self.start_action
            + blend
            * (
                self.targets[
                    self.state
                ]
                - self.start_action
            )
        )
