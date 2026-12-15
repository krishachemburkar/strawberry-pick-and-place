import sys
import time

from strawberry_config import (
    HARVEST_ROOT,
)


# recording/ lives in harvest_scene.
if str(HARVEST_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(HARVEST_ROOT),
    )

from recording.recorder import (
    HarvestRecorder,
    CameraConfig,
)


def create_recorder(
    args,
    model,
):
    cameras = {
        "front": CameraConfig(
            name="front",
            width=640,
            height=480,
        ),
        "left_wrist": CameraConfig(
            name="left_wrist",
            width=640,
            height=480,
        ),
        "right_wrist": CameraConfig(
            name="right_wrist",
            width=640,
            height=480,
        ),
    }

    session_root = (
        args.dataset_root
        / time.strftime(
            "session_%Y%m%d_%H%M%S"
        )
    )

    recorder = HarvestRecorder(
        model=model,
        root=session_root,
        repo_id=args.repo_id,
        fps=args.record_fps,
        cameras=cameras,
        task=(
            "Pick up the strawberry "
            "and place it in the tray."
        ),
    )

    print(
        "Recording to:",
        session_root,
    )

    return recorder


def safe_discard_episode(
    recorder,
):
    """Discard a failed episode across LeRobot versions."""

    dataset = getattr(
        recorder,
        "dataset",
        None,
    )

    if (
        dataset is not None
        and hasattr(
            dataset,
            "clear_episode_buffer",
        )
    ):
        dataset.clear_episode_buffer()
        return

    try:
        recorder.discard_episode()

    except AttributeError as exc:
        print(
            "Warning: could not "
            "discard episode cleanly:",
            exc,
        )
