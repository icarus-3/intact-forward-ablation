"""Fixed PushT experiment. Order within each row is Forward, Local, SADL."""

from pathlib import Path
from hashlib import sha256
import json

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "A": (0, 0, 0),
    "B": (0, 1, 0),
    "C": (1, 0, 0),
    "D": (1, 1, 0),
    "E": (1, 1, 1),
    "F": (0, 0, 1),
    "G": (0, 1, 1),
    "H": (1, 0, 1),
}
ORDER = "EAHBDFCG"
SEED = 3072
N = 1439351
STEPS = 5623
TRAIN = ROOT / "runs/a8"
RESULTS = ROOT / "results/a8"
HELD = ROOT / "evidence/INTACT_PUSHT_S3072-grouped"
DATA = ROOT / "hf/datasets/pusht_expert_train.h5"
BASE = "INTACT_PUSHT_S3072"
ENGINE = "77c9271616f97084197d795ad1f9c3045b84fb4265c6e8fba49b091a0c696ebc"


def read(file):
    return json.loads(file.read_text())


def write(file, data):
    file.parent.mkdir(exist_ok=True, parents=True)
    temp = file.with_suffix(file.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(file)


def digest(file):
    h = sha256()
    with file.open("rb") as stream:
        for buf in iter(lambda: stream.read(4 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def conf(label, workers=9):
    f, l, s = GROUPS[label]
    base = read(ROOT / "SADL/src/matrix.json")[BASE]
    assert base["sigreg_weight"] == 0.015 and base["sadl_weight"] == 0.01
    base.update(
        world_size=1,
        micro_batch=256,
        workers=workers,
        prefetch_factor=2,
        train_fraction=1.0,
        a8_forward=f,
        a8_local=l,
        sadl_weight=0.01 * s,
    )
    return base
