"""Local workstation only. Bound the number of new simulation processes and stagger allocations."""

import os, sys, fcntl, time, random
from pathlib import Path


def main():
    path = Path(__file__).resolve().parents[1] / ".cache/p2/desktop"
    slots = path / "slots"
    if not slots.is_file():
        os.execvp(sys.argv[1], sys.argv[1:])
    n = int(slots.read_text())
    assert 1 <= n <= 16

    def available():
        return int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) // 1024

    start = time.monotonic()
    # Queue new arrivals behind the oldest waiter so short shards cannot monopolize the slots.
    # A normal Python file is non-inheritable. exec or a failed process releases this lock.
    gate = (path / "queue").open("a")
    fcntl.flock(gate, fcntl.LOCK_EX)
    delay = random.random() * 1.5
    while time.monotonic() - start < 18 * 3600:
        time.sleep(delay)
        n = int(slots.read_text())
        assert 1 <= n <= 16
        delay = 2 + 2 * random.random()
        with (path / "last").open("a+") as g:
            fcntl.flock(g, fcntl.LOCK_EX)
            g.seek(0)
            last = float(g.read().strip() or "0")
            if 0 <= time.monotonic() - last < 4.6 or available() < int(
                os.environ.get("P2_RAM_GUARD", "5850")
            ):
                continue
            for i in range(n):
                slot = (path / f"slot{i}").open("w")
                try:
                    fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    slot.close()
                    continue
                os.set_inheritable(slot.fileno(), True)
                g.truncate(0)
                g.write(str(time.monotonic()))
                g.flush()
                fcntl.flock(g, fcntl.LOCK_UN)
                os.execvp(sys.argv[1], sys.argv[1:])
    raise TimeoutError("not enough available RAM for another simulator")


if __name__ == "__main__":
    main()

