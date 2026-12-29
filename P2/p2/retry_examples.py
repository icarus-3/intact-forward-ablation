"""Use the first common effective drop for a matched baseline/visual/timer comparison."""

from common import OUT, read, sha

# The local P1 tree also has a different witness module.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from witness import film
from types import SimpleNamespace
from lock import immutable


def main():
    src = OUT / "tables/retry/retry.json"
    res = read(src)
    pairs = res["matched"]
    name = OUT / "witness/selection/retry.json"
    choices = []
    if pairs:
        i = pairs[0]["index"]
        for arm in ("unchanged", "visual", "timer"):
            choices.append([arm, i, "first shared effective drop"])
        for arm in ("visual", "timer"):
            if not pairs[0][arm]:
                success = next((s for s in pairs if s[arm]), None)
                if success:
                    choices.append([arm, success["index"], "first strictly successful paired retry"])
    immutable(name, dict(source=sha(src), rows=choices))
    for arm, i, label in choices:
        film(SimpleNamespace(tag=arm, kind="slip", index=i, split="retry"))


if __name__ == "__main__":
    main()
