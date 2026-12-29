import hashlib
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

rev = "d44b6a05eeebe8e6c3440f038cb549b058c8c156"
folder = "checkpoints/intact/single_task/seed3072/pusht"
endpoint = os.environ.get("P0_HF_ENDPOINT", "https://huggingface.co").rstrip("/")
files = {
    "action_stats.json": "18a2d2a512f883ef29a8a0669371c98f3f24445b0ba30b0a85bf18fda2499b16",
    "config.yaml": "fd75f4d025f1ef6c863d406331bbbda3b7b30a298133c616ec06313e2bf7a527",
    "training_config.json": "6ec0ad340675add4011a39e9990af38cd46fb03671db1093397c398ea7bea143",
    "weights_epoch_1.pt": "c6e833a6744c8457dcdff79cde16e199e5f629d1c07c393e0b031e1c5fd8625b",
}


def fetch(u, p):
    b = subprocess.check_output(
        [
            shutil.which("curl.exe") or "curl",
            "--max-time",
            "300",
            "--connect-timeout",
            "6",
            "--retry",
            "8",
            "--retry-delay",
            "2",
            "--retry-all-errors",
            "-fsSL",
            u,
            "-o",
            "-",
        ],
        stdin=subprocess.DEVNULL,
    )
    p.write_bytes(b)


def file(name):
    path = Path("hf") / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    if not path.exists():
        fetch(f"{endpoint}/DavidSunok/SADL/resolve/{rev}/{folder}/{name}", part)
        use = part
    else:
        use = path
    b = use.read_bytes()
    if hashlib.sha256(b).hexdigest() != files[name]:
        raise ValueError(f"Unexpected contents in {use}. Move it aside and retry.")
    if use == part:
        part.replace(path)
    print("verified", path, len(b))


with ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(file, files))
