from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parent
HARVEST_ROOT = ROOT.parent / "harvest_scene"

ROBOT_MODEL = HARVEST_ROOT / "assets/unitree_g1/model.xml"
STRAWBERRY_DIR = ROOT / "assets/ycb/012_strawberry/google_16k"

# Bounds measured from the YCB strawberry mesh:
# min = [-0.023475, -0.006866, -0.000217]
# max = [ 0.021749,  0.038420,  0.045458]
STRAWBERRY_CENTER = np.array([
    -0.000863,
    0.015777,
    0.0226205,
])

STRAWBERRY_HALF_HEIGHT = (
    0.045458 - (-0.000217)
) / 2.0

TRAY_CENTER = np.array([0.43, 0.0])
TRAY_HALF = np.array([0.12, 0.09])

TABLE_POS = np.array([0.48, -0.12, 0.89])
TABLE_SIZE = np.array([0.21, 0.40, 0.025])

STRAWBERRY_XY = np.array([0.43, -0.25])

FRONT_CAMERA_POS = "1.45 -1.45 1.45"
FRONT_CAMERA_XYAXES = "0.707 0.707 0 -0.25 0.25 0.935"

LEFT_WRIST_CAMERA_POS = "0.04 0 0.03"
RIGHT_WRIST_CAMERA_POS = "0.08 -0.05 0.06"

VIEWER_LOOKAT = np.array([0.22, -0.12, 0.85])
VIEWER_DISTANCE = 2.4
VIEWER_AZIMUTH = 135
VIEWER_ELEVATION = -18
