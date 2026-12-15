# Strawberry pick-and-place split version

Put all six `.py` files directly inside your existing `strawberry/` folder.

Your folder should look roughly like:

strawberry/
├── assets/
│   └── ycb/
│       └── 012_strawberry/
├── strawberry_config.py
├── strawberry_scene.py
├── strawberry_control.py
├── strawberry_policy.py
├── strawberry_recording.py
└── strawberry_main.py

The sibling folder should remain:

VLA_Research/
├── harvest_scene/
└── strawberry/

Run without recording:

    mjpython strawberry_main.py

Run with LeRobot recording:

    mjpython strawberry_main.py --record

The code is only reorganized from the working v5 version:
- grasp parameters unchanged
- timings unchanged
- success criterion unchanged
- 30 FPS recording behavior unchanged
- timestamped recording folders unchanged
