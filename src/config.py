"""Central settings. Scope: 24 static ASL letters (A-Y, no J/Z). NOT a translator."""
import string
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"
FINAL_CONFIG = ROOT / "reports" / "final_config.json"
DEPLOYMENT_CONFIG = ROOT / "reports" / "deployment_config.json"


def deployed_landmark_config():
    path = DEPLOYMENT_CONFIG if DEPLOYMENT_CONFIG.is_file() else FINAL_CONFIG
    return json.loads(path.read_text(encoding="utf-8"))["landmark_mlp"]

SEED = 42
IMG_SIZE = 28
VAL_FRACTION = 0.15

SCOPE_STATEMENT = (
    "This system recognizes ONLY 24 static ASL fingerspelling letters "
    "(A-Y, without J and Z). It is NOT a sign-language translator."
)

# J and Z need motion, so they are excluded.
LETTERS = [c for c in string.ascii_uppercase if c not in ("J", "Z")]   # 24 letters
LETTER_TO_INDEX = {c: i for i, c in enumerate(LETTERS)}               # A->0 ... Y->23
INDEX_TO_LETTER = {i: c for c, i in LETTER_TO_INDEX.items()}
# In the CSV, the raw label = position in the alphabet (A=0, B=1, ... Y=24)
RAW_LABEL_TO_LETTER = {string.ascii_uppercase.index(c): c for c in LETTERS}
