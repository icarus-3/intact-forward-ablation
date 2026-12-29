"""One data contract for local tests and the optional multi-device run."""

from pathlib import Path
import os, sys, hashlib, json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "p1"))
P1 = ROOT / "results/p1/robotwin"
TASK = "grab_roller"
S1 = P1 / TASK / "data"
OUT = ROOT / "results/p2"
VENDOR = ROOT / "p2vendor"
CACHE = ROOT / ".cache/p2"
SEEDS = [3072, 3073, 3074]


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(2 << 20), b""):
            h.update(b)
    return h.hexdigest()


def harray(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def read(p):
    return Path(p).read_text() and json.loads(Path(p).read_text())


def write(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_suffix(p.suffix + "." + str(os.getpid()) + ".part")
    q.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    q.replace(p)


def data_path(name):
    if name == "s1":
        return S1
    if not name.replace("_", "").isalnum():
        raise ValueError(name)
    return ROOT / "data/p2" / name


def aliases(name):
    assert name.replace("_", "").isalnum()
    return OUT / "fit" / name


def order(n, seed, steps, batch):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(n) for _ in range((batch * steps + n - 1) // n)])[
        : batch * steps
    ].reshape(steps, batch)


def data(name):
    src = data_path(name)
    s = read(src / "data.json")
    for k, f in [("goal_sha256", "goals.npz"), ("data_sha256", "train.npz")]:
        assert s[k] == sha(src / f)
    assert s["task"] == TASK
    with np.load(src / "train.npz") as d:
        z = dict(d)
    if name == "s1":
        assert s["train_ids"] == list(range(40)) and len(z["index"]) == 2116 and len(z["rgb"]) == 3516
        assert s["data_sha256"] == read(P1 / TASK / "clean/3072/B/settings.json")["data_sha256"]
    return s, z


def torch_hash(m):
    h = hashlib.sha256()
    for k, p in sorted(m.state_dict().items()):
        h.update(k.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def metadata():
    import torch, platform

    return dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    )
