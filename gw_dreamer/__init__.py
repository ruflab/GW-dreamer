import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_DIR.parent
DEBUG_MODE = bool(int(os.getenv("DEBUG", "0")))
