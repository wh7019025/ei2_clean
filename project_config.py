"""Machine-local data locations for the portable training project."""

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
COCO_ROOT = Path(
    os.environ.get("E2I_COCO_ROOT", PROJECT_ROOT / "data/coco")
).expanduser()
E_STATIC_CACHE_ROOT = Path(
    os.environ.get(
        "E2I_ESTATIC_CACHE_ROOT",
        PROJECT_ROOT / "data/e_static_first3m_ursee_split",
    )
).expanduser()
COCO_INITIAL_CHECKPOINT = Path(
    os.environ.get(
        "E2I_COCO_CHECKPOINT",
        PROJECT_ROOT / "checkpoints/e101_best.pth",
    )
).expanduser()
