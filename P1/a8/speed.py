"""Summarize steady full-batch segments only. Exclude setup and the differently sized tail."""

import json
from design import ROOT, read, digest, write
from locations import PROTOCOL


def actual_speed(rows):
    assert len(rows) == 12 and [v["step"] for v in rows] == list(range(1, 13))
    assert rows[-1]["task_windows"] == [3024] and rows[-2]["task_windows"] == [11 * 256]
    return (11 - 3) * 256 / (rows[10]["elapsed_seconds"] - rows[2]["elapsed_seconds"])


def benchmark():
    data = {}
    for case in ("w5", "w9", "retain"):
        directory = ROOT / "smoke" / ("INTACT_PUSHT_S3074-" + case)
        c = read(directory / "contract.json")
        records = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
        times = [
            {
                k: v[k]
                for k in [
                    "step",
                    "elapsed_seconds",
                    "loss",
                    "grad_norm",
                    "peak_allocated_gib",
                    "task_windows",
                ]
            }
            for v in records
        ]
        assert c["global_batch"] == 256 and c["seed"] == 3074
        assert c["workers"] == (5 if case == "w5" else 9)
        data[case] = dict(
            workers=c["workers"],
            seconds=times[-1]["elapsed_seconds"],
            measurements=times,
            config=c,
            execution=read(directory / "effective_model.json")["execution"],
            order=digest(directory / "global_order.npy"),
            train=digest(directory / "splits/pusht_train.npy"),
            windows_per_second=actual_speed(times),
        )
    assert len({v["order"] for v in data.values()}) == len({v["train"] for v in data.values()}) == 1
    assert data["w9"]["config"] == data["retain"]["config"] == dict(data["w5"]["config"], workers=9)
    assert data["w9"]["execution"]["encoder"]["replay"] == "attention"
    assert data["retain"]["execution"]["encoder"]["replay"] == "none"
    write(PROTOCOL / "speed.json", data)
    print(
        "Full batch training rates in windows/s",
        [(k, v["windows_per_second"]) for k, v in data.items()],
    )


if __name__ == "__main__":
    benchmark()
