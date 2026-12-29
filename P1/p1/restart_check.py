"""Record a discarded partial run separately and verify the completed replacement."""

from pathlib import Path
import hashlib
import json
import sys


EXPORTED = ("audit_1.json", "contract.json", "budget.json", "effective_model.json", "first_batch_rank0.json")
ORDER = {"order_sha256": "global_order.npy", "train_sha256": "splits/pusht_train.npy"}
ROOT = Path.cwd() if sys.argv[0] == "-" else Path(__file__).resolve().parents[1]
P1 = ROOT / "results/p1"
DEST = P1 / "runtime/restart-3073A.json"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def points(root):
    result = []
    with (root / "metrics.jsonl").open() as source:
        for line in source:
            r = json.loads(line)
            if r["step"] > 1100:
                break
            result.append({k: r[k] for k in ("step", "steps", "lr", "task_windows", "loss")})
    assert [r["step"] for r in result] == [1, *range(50, 1101, 50)]
    return result


def compare(e):
    a, b = e["discarded"], e["replacement"]
    assert e["seed"] == 3073 and e["group"] == "A" and not e["resumed"]
    assert a["hashes"] == b["hashes"] and a["points"][0] == b["points"][0]
    for left, right in zip(a["points"], b["points"], strict=True):
        assert all(left[k] == right[k] for k in ("step", "steps", "lr", "task_windows"))
    print("Matched schedule, initialization, first batch, data order and first loss.")
    print(
        "Recorded steps with different losses:",
        [x["step"] for x, y in zip(a["points"], b["points"]) if x["loss"] != y["loss"]],
    )


def capture():
    first = Path("logs/p1/interrupted-3073A-1227/run")
    rerun = Path("runs/p1/3073/A")
    assert not (first / "COMPLETE.json").exists()
    assert "Segmentation fault" in Path("logs/p1/priority2.out").read_text(errors="replace")
    assert read(first / "progress.json")["step"] == 1100
    assert read(rerun / "progress.json")["step"] > 1100
    assert read(rerun / "contract.json")["deterministic"] is False

    def record(root):
        keys = [
            *EXPORTED,
            *ORDER.values(),
            "datasets.json",
            "matrix.json",
            "manifest.json",
            "pusht_resolved.yaml",
        ]
        return dict(hashes={k: sha(root / k) for k in keys}, points=points(root))

    e = dict(
        seed=3073,
        group="A",
        resumed=False,
        failure="SIGSEGV",
        cause="unknown",
        discarded=record(first),
        replacement=record(rerun),
        discarded_checkpoint_sha256=sha(first / "last.ckpt"),
    )
    compare(e)
    if DEST.exists():
        assert read(DEST) == e
        return
    tmp = DEST.with_suffix(".part")
    tmp.write_text(json.dumps(e, indent=2, allow_nan=False) + "\n")
    tmp.replace(DEST)


def verify():
    e = read(DEST)
    compare(e)
    tr = P1 / "3073/A/train"
    hashes = e["replacement"]["hashes"]
    assert all(sha(tr / n) == hashes[n] for n in EXPORTED)
    assert all(read(tr / "expected.json")[k] == hashes[n] for k, n in ORDER.items())
    assert read(tr / "contract.json")["deterministic"] is False
    assert read(tr / "COMPLETE.json")["optimizer_steps"] == 5623
    assert points(tr) == e["replacement"]["points"]
    print("3073 A was trained afresh. Only the completed replacement was used.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    if sys.argv[1:] == ["--capture"]:
        capture()
    else:
        assert not sys.argv[1:]
        verify()
