"""Check complete episode files, physical audit and the working criterion, before scaling."""

import argparse, math
from common import aliases, read, P1, SEEDS, OUT, sha, TASK, S1, write


def original(g, seed=3072):
    if g == "P":
        return P1 / "guided" / TASK / "reference/0000/P"
    return P1 / TASK / "clean" / str(seed) / g


def records(folder):
    info = read(folder / "audit_test.json")
    assert (
        info["episodes"] == 50
        and len(info["physics"]) >= 1
        and all(x["max_error"] == 0 for x in info["physics"])
    )
    if "exact" in info:
        assert info["exact"]
    else:
        assert info["actor_max_error"] == 0
    rows = []
    for reset in read(P1 / TASK / "scenes/test.json")["accepted"]:
        i = reset["index"]
        f = folder / "runs/test" / f"{i:03d}.json"
        q = read(f)
        assert q["trace"] == sha(f.with_suffix(".npz"))
        assert q["split"] == "test" and all(
            q[k] == reset[k] for k in ["seed", "index", "initial_state_sha256", "initial_view_sha256"]
        )
        assert q["predictor_calls"] == q["supplied_prefix"] == q["start"] == 0 and q["feedback_interval"] == 5
        assert q["limit"] == 400 and (q["commands"] == 400 or q["success"])
        assert q["decisions"] == (q["commands"] + 4) // 5
        assert q["actor_sha256"] == info.get("actor_sha256", info.get("actor"))
        rows.append(q)
    assert len(rows) == 50
    if "success" in info:
        assert sum(q["success"] for q in rows) == info["success"]
    return rows


def paired(x, y, goals=True):
    assert len(x) == len(y) > 0
    for a, b in zip(x, y, strict=True):
        assert all(
            a[k] == b[k]
            for k in ["seed", "initial_state_sha256", "initial_view_sha256", "limit", "feedback_interval"]
        )
        if goals:
            assert a["goal_sha256"] == b["goal_sha256"]
    win = sum(a["success"] and not b["success"] for a, b in zip(x, y))
    lose = sum(not a["success"] and b["success"] for a, b in zip(x, y))
    n = win + lose
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(1 + min(win, lose))) / 2**n)
    return dict(wins=win, losses=lose, draws=len(x) - n, diff_pp=100 * (win - lose) / len(x), mcnemar_exact=p)


def normal(tag, seed=3072):
    folder = aliases(tag) / str(seed)
    cfg = read(folder.parent / "protocol.json")
    a = read(folder / "fit.json")
    recipe = dict(cfg["recipe"], seed=seed)
    assert cfg["tag"] == tag and seed in SEEDS and a["args"] == recipe
    assert cfg["rules"] == sha(OUT / "design.json") and a["family"] in ("act", "diffusion")
    assert cfg["data_sha256"] == a["data_sha256"] == sha(S1 / "train.npz")
    assert cfg["goal_sha256"] == a["goal_sha256"] == sha(S1 / "goals.npz")
    assert cfg["scenes"] == sha(P1 / TASK / "scenes/test.json")
    assert sha(folder / "weights.pt") == a["weights"] == read(folder / "audit_test.json")["actor"]
    q = records(folder)
    ref = records(original("P"))
    hits = sum(r["success"] for r in q)
    avg = sum(r["success"] for r in ref)
    assert avg == 18
    diff = paired(q, ref)
    report = dict(
        tag=tag,
        seed=seed,
        label=cfg["label"],
        steps=cfg["steps"],
        hits=hits,
        n=len(q),
        mean=avg,
        paired=diff,
        passed=hits >= 25 and hits > avg,
        protocol=sha(folder.parent / "protocol.json"),
        audit=sha(folder / "audit_test.json"),
    )
    return report


def validate():
    p = read(OUT / "normal.json")
    assert p["passed"] and p == normal(p["tag"], p["seed"])
    return p


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--seed", type=int, default=3072)
    p.add_argument("--admit", action="store_true")
    a = p.parse_args()
    r = normal(a.tag, a.seed)
    print(r)
    write(aliases(a.tag) / str(a.seed) / "check.json", r)
    if a.admit and r["passed"]:
        f = OUT / "normal.json"
        if f.is_file():
            validate()
        else:
            write(f, r)
