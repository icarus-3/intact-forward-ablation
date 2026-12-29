"""Load the unmodified model classes and utility functions from a pinned LeRobot wheel.
The framework wrapper, Hub, camera drivers and dataset loaders are not used.
"""

import ast, sys, zipfile, types, functools, os
from common import VENDOR, CACHE, sha

PINS = {
    "lerobot-0.4.3-py3-none-any.whl": "b08c1c15b2356bd4e658122deabfb9dacd2d7447de4a4327720991723d4edf2c",
    "diffusers-0.35.2-py3-none-any.whl": "d50d5e74fdd6dcf55e5c1d304bc52cc7c2659abd1752740d736d7b54078b4db5",
    "resnet18-f37072fd.pth": "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
}


def locked(k):
    f = VENDOR / next(name for name in PINS if name.startswith(k))
    assert sha(f) == PINS[f.name], f
    return f


def deps():
    import fcntl

    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "extract.lock").open("a") as l:
        fcntl.flock(l, fcntl.LOCK_EX)
        mark = CACHE / "diffusers.sha256"
        f = locked("diffusers")
        if (
            not mark.is_file()
            or mark.read_text() != PINS[f.name]
            or not (CACHE / "pip/diffusers/__init__.py").exists()
        ):
            with zipfile.ZipFile(f) as z:
                z.extractall(CACHE / "pip")
            mark.write_text(PINS[f.name])
        ck = CACHE / "torch/hub/checkpoints"
        ck.mkdir(parents=True, exist_ok=True)
        if (VENDOR / "resnet18-f37072fd.pth").is_file():
            res = locked("resnet18")
            p = ck / res.name
            if p.is_symlink() and p.resolve() != res.resolve():
                p.unlink()
            if not p.exists():
                p.symlink_to(res)
            assert sha(p) == PINS[p.name]
    sys.path.insert(0, str(CACHE / "pip"))
    os.environ["TORCH_HOME"] = str(CACHE / "torch")
    os.environ["HF_HUB_OFFLINE"] = "1"


@functools.lru_cache(None)
def implementation(family):
    assert family in ("act", "diffusion")
    deps()
    module = types.ModuleType("lerobot_pinned_" + family)
    sys.modules[module.__name__] = module
    ns = module.__dict__
    ns.update(
        ACTConfig=types.SimpleNamespace,
        DiffusionConfig=types.SimpleNamespace,
        ACTION="action",
        OBS_STATE="observation.state",
        OBS_IMAGES="observation.images",
        OBS_ENV_STATE="observation.environment_state",
    )
    with zipfile.ZipFile(locked("lerobot")) as wheel:
        fn = f"lerobot/policies/{family}/modeling_{family}.py"
        m = ast.parse(wheel.read(fn), filename=fn)
        # Leave the computational graph, sampling and loss implementations unchanged.
        body = []
        for node in m.body:
            if isinstance(node, ast.ImportFrom) and node.module.startswith("lerobot"):
                continue
            if isinstance(node, ast.ClassDef) and node.name in (
                "DiffusionPolicy",
                "ACTPolicy",
                "ACTTemporalEnsembler",
            ):
                continue
            body.append(node)
        if family == "diffusion":
            utils = ast.parse(wheel.read("lerobot/policies/utils.py"))
            body.extend(
                node
                for node in utils.body
                if isinstance(node, ast.FunctionDef)
                and node.name
                in ("get_device_from_parameters", "get_dtype_from_parameters", "get_output_shape")
            )
        m.body = body
        exec(compile(m, fn, "exec"), ns)
    return module


if __name__ == "__main__":
    for name in ("act", "diffusion"):
        print(name, implementation(name))
