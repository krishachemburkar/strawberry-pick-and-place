# data_collection.py

import sys
import time
from pathlib import Path

from config import HARVEST_ROOT

sys.path.insert(0, str(HARVEST_ROOT))

from recording.recorder import HarvestRecorder, CameraConfig


def create_recorder(args, model):
    cameras = {}

    for camera in args.cameras:
        cameras[camera] = CameraConfig(camera)

    dataset_base = Path(args.dataset_root)

    session_name = time.strftime(
        "session_%Y%m%d_%H%M%S"
    )

    session_root = (
        dataset_base
        / session_name
    )

    recorder = HarvestRecorder(
        model=model,
        root=str(session_root),
        repo_id=args.repo_id,
        fps=args.record_fps,
        cameras=cameras,
        task="Pick up the strawberry and place it in the basket.",
    )

    print("Recording to:", session_root)

    return recorder