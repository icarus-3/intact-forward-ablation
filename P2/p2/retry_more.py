"""Keep the first activated but unsuccessful pair and a held case with no active retry, when present."""

from types import SimpleNamespace
from pathlib import Path
import gc, sys
from common import OUT, read, sha
from lock import immutable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from witness import film


def main():
    src = OUT / "tables/retry/retry.json"
    data = read(src)
    items = []
    missed = False
    incidental = False
    for m in data["matched"]:
        i = m["index"]

        def get(arm):
            return read(OUT / "retry/test" / arm / "slip" / f"{i:03}.json")

        v = get("visual")
        basic = get("unchanged")
        if not missed and v["retry"] is not None and v["opening"] and v["closing"] and not m["visual"]:
            items.extend([[a, i, "first unsuccessful activated retry"] for a in ("unchanged", "visual")])
            missed = True
        if not incidental and not m["unchanged"] and basic["held"] and basic["opening"] is None:
            items.append(["unchanged", i, "first incidental held after drop"])
            incidental = True
    immutable(OUT / "witness/selection/other_retry.json", dict(source=sha(src), rows=items))
    for actor, i, desc in items:
        film(SimpleNamespace(tag=actor, kind="slip", index=i, split="retry"))
        gc.collect()


if __name__ == "__main__":
    main()
