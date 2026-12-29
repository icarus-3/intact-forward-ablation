"""Build private, offline Linux dependencies from the two validated project-only environments.
The payload never replaces a system library. Do not copy credentials, Python caches or home directories.
"""

import re, shutil, subprocess, sys
from pathlib import Path
from common import ROOT, write, sha

out = ROOT / "runtime"


def ignore(folder, names):
    return {
        f
        for f in names
        if f in ("__pycache__", ".git", ".DS_Store", ".uv-cache", ".cache") or f.endswith((".pyc", ".pyo"))
    }


def copy(source, target):
    if source.is_dir():
        shutil.copytree(source, target, ignore=ignore, dirs_exist_ok=True, symlinks=True)
    else:
        shutil.copy2(source, target)


def base():
    root = ROOT / ".p2-training/lib/python3.12/site-packages"
    train = out / "train"
    train.mkdir(parents=True, exist_ok=True)
    for f in sorted(root.iterdir()):
        if f.name.startswith(("torch-", "nvidia", "triton", "~", "_virtualenv")) or f.name in (
            "torch",
            "torchgen",
            "functorch",
            "__pycache__",
        ):
            continue
        copy(f, train / f.name)
    if not (train / "torchvision").is_dir():
        raise ValueError("pinned torchvision missing")
    sim = out / "sim"
    home = ROOT / ".cache/p2/py/cpython-3.10.19-linux-x86_64-gnu"
    copy(home, sim)
    for f in (ROOT / ".p2-sim/lib/python3.10/site-packages").iterdir():
        if f.name not in ("__pycache__", "_virtualenv.pth", "_virtualenv.py"):
            copy(f, sim / "lib/python3.10/site-packages" / f.name)
    copy(ROOT / "p2/sim-python.sh", out / "bin/python")
    (out / "bin/python").chmod(0o755)


def libraries():
    syslib = Path("/usr/lib/x86_64-linux-gnu")
    libs = out / "syslib"
    libs.mkdir(exist_ok=True)
    seen = {}
    todo = [
        syslib / x
        for x in [
            "ld-linux-x86-64.so.2",
            "libGL.so.1",
            "libEGL.so.1",
            "libEGL_mesa.so.0",
            "libvulkan.so.1",
            "libvulkan_lvp.so",
            "libGLX_mesa.so.0",
            "libGLdispatch.so.0",
            "libgcc_s.so.1",
            "libstdc++.so.6",
            "libz.so.1",
            "libgomp.so.1",
            "libgthread-2.0.so.0",
            "libglib-2.0.so.0",
            "libnss_dns.so.2",
            "libnss_files.so.2",
            "libresolv.so.2",
            "libXcursor.so.1",
            "libXfixes.so.3",
            "libXi.so.6",
            "libXinerama.so.1",
            "libXrandr.so.2",
            "libXrender.so.1",
            "libfribidi.so.0",
        ]
    ]
    for f in todo:
        assert f.exists(), f
    exes = [out / "sim/bin/python3.10"] + [
        p for p in (out / "sim/lib").rglob("*.so*") if p.is_file() and ".so" in p.name
    ]

    def dependencies(f):
        proc = subprocess.run(["ldd", str(f)], capture_output=True, text=True)
        for line in proc.stdout.splitlines():
            path = re.search(r"(?:^|\s)(/(?:usr/)?lib(?:64|/x86_64-linux-gnu)/\S+)\s", line)
            if path:
                p = Path(path.group(1))
                if p.resolve().parent == syslib and p.name not in seen:
                    todo.append(p)

    for f in exes:
        dependencies(f)
    while todo:
        lib = todo.pop()
        if lib.name in seen:
            continue
        assert lib.resolve().parent == syslib and re.fullmatch(r"[\w.+-]+", lib.name)
        assert (
            lib.name.startswith(("lib", "ld-linux"))
            and ".so" in lib.name
            and not lib.name.startswith("libcuda")
            and "nvidia" not in lib.name
        ), lib.name
        seen[lib.name] = sha(lib)
        copy(lib, libs / lib.name)
        dependencies(lib)
    notices = out / "licenses"
    notices.mkdir(exist_ok=True)
    packages = {}
    listing = subprocess.run(
        ["dpkg-query", "-S", *[str((syslib / name).resolve()) for name in sorted(seen)]],
        text=True,
        capture_output=True,
    )
    for line in listing.stdout.splitlines():
        if ": /" not in line:
            continue
        pkg, fn = line.split(": /", 1)
        name = pkg.split(":")[0]
        lic = Path("/usr/share/doc") / name / "copyright"
        if lic.exists():
            copy(lic, notices / (name + ".txt"))
        packages[Path(fn).name] = pkg
    write(out / "system-libs.json", dict(os="Ubuntu 24.04 x86_64", packages=packages, files=seen))
    copy(Path("/usr/share/vulkan/icd.d/lvp_icd.json"), out / "lvp.json")
    copy(Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json"), out / "egl.json")
    (out / "vk").mkdir(exist_ok=True)
    vk = out / "vk/libvulkan.so.1"
    if not vk.exists():
        vk.symlink_to("../syslib/libvulkan.so.1")
    print("Bundled", len(seen), "system libs under the private loader", flush=True)


if __name__ == "__main__":
    (out / "bin").mkdir(parents=True, exist_ok=True)
    if "--libs-only" not in sys.argv:
        base()
    libraries()
    for f in out.rglob("*"):
        if f.is_symlink():
            assert f.is_file() and f.resolve().is_relative_to(out) and not f.readlink().is_absolute(), f
    print("Prepared runtime")
