from pathlib import Path
import numpy as np
import sys

##### PATHS
STRAWBERRY_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = STRAWBERRY_ROOT.parent
HARVEST_ROOT = PROJECT_ROOT / "harvest_scene"

ROBOT_MODEL = HARVEST_ROOT / "assets/unitree_g1/model.xml"

STRAWBERRY_DIR = (
    STRAWBERRY_ROOT
    / "assets"
    / "ycb"
    / "012_strawberry"
    / "google_16k"
)

STRAWBERRY_OBJ = STRAWBERRY_DIR / "textured.obj"
STRAWBERRY_TEXTURE = STRAWBERRY_DIR / "texture_map.png"


#### TABLE POSITIONS

TABLE_POS = np.array([0.48, -0.12, 0.89])
TABLE_SIZE = np.array([0.21, 0.40, 0.025])
STRAWBERRY_XY = np.array([0.43, -0.25])

WRIST_CAM_POS = np.array([0.045, 0.0, 0.055])
WRIST_CAM_QUAT = np.array([0.7071068, 0.0, -0.7071068, 0.0])

BASKET_CENTER = np.array([0.48, 0.08])
BASKET_HALF_X = 0.11
BASKET_HALF_Y = 0.08
BASKET_WALL_THICKNESS = 0.01
BASKET_WALL_HEIGHT = 0.06
