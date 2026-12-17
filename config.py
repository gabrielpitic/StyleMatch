from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
IMG_DIR = DATA_DIR / "images"
RAW_DIR = ROOT / "raw_data"
REPORTS_DIR = ROOT / "reports"

K = 12

INTERACTION_WEIGHTS = {"purchase": 1.0, "cart": 0.6, "view": 0.3}

WEIGHT_REGIMES = [
    (0,  {"pop": 0.30, "cb": 0.35, "ont": 0.35, "cf": 0.00}),
    (1,  {"pop": 0.40, "cb": 0.25, "ont": 0.25, "cf": 0.10}),
    (5,  {"pop": 0.30, "cb": 0.25, "ont": 0.10, "cf": 0.35}),
    (20, {"pop": 0.20, "cb": 0.20, "ont": 0.05, "cf": 0.55}),
]

POP_WEEKLY_DECAY = 0.5
CF_NEIGHBOURS = 50

CITIES = {
    "Cluj-Napoca": (46.77, 23.59),
    "Bucuresti": (44.43, 26.10),
    "Iasi": (47.16, 27.59),
    "Timisoara": (45.75, 21.23),
    "Constanta": (44.18, 28.63),
    "Brasov": (45.65, 25.61),
}
