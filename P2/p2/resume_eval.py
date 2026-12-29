"""Return only if a finished 50-scene run can be reused without changing its audit."""

import sys
from common import aliases, read, sha, ROOT, P1, TASK
from gate import records


def complete(tag, seed):
    d = aliases(tag) / str(seed)
    a = read(d / "audit_test.json")
    c = read(d.parent / "protocol.json")
    s = read(d / "fit.json")
    assert c["tag"] == s["group"] == a["tag"] == tag and a["seed"] == s["seed"] == seed and seed in c["seeds"]
    assert c["data_sha256"] == s["data_sha256"] and c["goal_sha256"] == s["goal_sha256"]
    assert c["scenes"] == sha(P1 / TASK / "scenes/test.json") and s["steps"] == c["steps"]
    assert s["weights"] == sha(d / "weights.pt")
    if s["family"] == "bd":
        assert a["actor"] == sha(d / "actor.pt") == s["export"]["actor_sha256"]
    else:
        assert a["actor"] == s["weights"]
    assert a["code"] == sha(ROOT / "p2/evaluate.py") and a["evaluator"] == sha(ROOT / "p1/rt_roll.py")
    assert len(records(d)) == 50
    print("ALREADY VERIFIED", tag, seed, a["success"])


if __name__ == "__main__":
    complete(sys.argv[1], int(sys.argv[2]))
