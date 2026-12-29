"""Compare recovery of the net success rate with restoration of the same lost cases."""

from itertools import product
import numpy as np
from metrics import OUT, BOOT, RNG, SEEDS, SIX, SOURCES, load_cases, table, read, write
from contrasts import aggregate, draws
from quick_tables import TESTS


def summarize(matrix):
    # The three bits are success of the actor at home, after swap and after alignment.
    rows = matrix.reshape(-1, 3)
    counts = {
        k: int(np.all(rows == [int(v) for v in k], axis=1).sum())
        for k in map("".join, product("01", repeat=3))
    }
    assert sum(counts.values()) == len(rows)
    ref, raw, aligned = rows.T
    loss = ref & ~raw
    n = int(loss.sum())
    restored = int((loss & aligned).sum())
    new = int((~ref & aligned).sum())
    gap = int(ref.sum()) - int(raw.sum())
    assert n > 0 and n == counts["100"] + counts["101"]
    assert restored == counts["101"] and new == counts["001"] + counts["011"]
    assert restored + new + counts["111"] == int(aligned.sum())
    assert gap == n - counts["011"] - counts["010"]
    return dict(
        cases=len(rows),
        patterns=counts,
        native=int(ref.sum()),
        swapped=int(raw.sum()),
        aligned=int(aligned.sum()),
        lost=n,
        regained=restored,
        other=new,
        same_pct=100 * restored / n,
        net_pct=100 * (int(aligned.sum()) - int(raw.sum())) / gap if gap > 0 else None,
    )


def paired_band(m, clusters):
    lost = m[:, :, 0] & ~m[:, :, 1]
    hits = lost & m[:, :, 2]
    sums, counts = aggregate(clusters, np.stack([hits.sum(0), lost.sum(0)], axis=1))
    ab = np.vstack([w @ sums for w in draws(len(counts), BOOT, RNG)])
    assert np.all(ab[:, 1] > 0)
    low, high = np.percentile(100 * ab[:, 0] / ab[:, 1], [2.5, 97.5])
    return dict(lo=float(low), hi=float(high))


def run():
    records = []
    db = read(OUT / "statistics.json")
    assert db["seeds"] == SEEDS
    cases = load_cases()
    summary = {}
    with np.load(OUT / "first.npz") as data:
        for condition in SIX:
            saved = db["conditions"][condition]
            clusters = cases[SOURCES[condition][0]]["cluster"]
            assert len(clusters) == saved["n"]
            summary[condition] = {}
            for pair in ("BD", "DB"):
                keys = (pair[1], pair, pair + "_lin")
                m = np.array([[data[f"{s}/{g}/{condition}"] > 0 for g in keys] for s in SEEDS]).transpose(
                    0, 2, 1
                )
                assert m.shape == (len(SEEDS), len(clusters), 3)
                for j, g in enumerate(keys):
                    assert m[:, :, j].sum(1).tolist() == saved["rates"][g]["hits"]
                totals = summarize(m)
                assert np.isclose(totals["net_pct"], 100 * saved["recovery"][pair])
                totals.update(paired_band(m, clusters))
                each = [summarize(a) for a in m]
                for k in totals["patterns"]:
                    assert sum(x["patterns"][k] for x in each) == totals["patterns"][k]
                summary[condition][pair] = dict(total=totals, by_seed=each)
                for s, r in zip([*SEEDS, "合并计数"], [*each, totals], strict=True):
                    records.append(
                        {
                            "评测": TESTS[condition],
                            "组合": "/".join(pair),
                            "种子": s,
                            "配对回合": r["cases"],
                            "原配成功": r["native"],
                            "直换成功": r["swapped"],
                            "对齐成功": r["aligned"],
                            "原配成功但直换失败": r["lost"],
                            "其中对齐恢复": r["regained"],
                            "对齐成功但原配失败": r["other"],
                            "同回合恢复率（%）": round(r["same_pct"], 5),
                            "同回合下限": round(r["lo"], 5) if "lo" in r else "",
                            "同回合上限": round(r["hi"], 5) if "hi" in r else "",
                            "成功率缺口恢复（%）": round(r["net_pct"], 5) if r["net_pct"] is not None else "",
                            **{"成败_" + k: v for k, v in r["patterns"].items()},
                        }
                    )
    assert len(records) == 48
    table("速查/08_同回合恢复.csv", records)
    write(OUT / "recovery.json", dict(seeds=SEEDS, conditions=summary, draws=BOOT, seed=RNG))
    for pair, item in summary["novel"].items():
        z = item["total"]
        print(
            pair,
            z["regained"],
            "/",
            z["lost"],
            "same-case vs aggregate",
            round(z["same_pct"], 2),
            round(z["net_pct"], 2),
        )


if __name__ == "__main__":
    run()
