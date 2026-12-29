"""Choose the upstream memory-for-compute path before configuring the encoder."""

from pathlib import Path
import sys
import json
from argparse import Namespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "SADL/src"))


def retain():
    # This runs after importing train_mixed, before the MixedModel is constructed.
    import execution
    import sadl_execution
    import sadl_portable
    from functools import wraps

    whole = sadl_execution.configure_whole_encoder
    mlp = sadl_portable.configure_portable_mlp

    @wraps(whole)
    def encoder(model, **opts):
        assert opts["attention"] == "portable" and opts["replay"] == "attention"
        return whole(model, **{**opts, "replay": "none"})

    @wraps(mlp)
    def feedforward(model, **opts):
        assert opts["recompute"]
        return mlp(model, recompute=False)

    sadl_execution.configure_whole_encoder = encoder
    sadl_portable.configure_portable_mlp = feedforward
    execution.configure_fast = execution.configure


def bench():
    import train_mixed as tm

    retain()
    cell = "INTACT_PUSHT_S3074"
    old = ROOT / "smoke" / (cell + "-w9")
    out = old.with_name(cell + "-retain")
    assert json.loads((old / "contract.json").read_text())["workers"] == 9
    tm.run(
        Namespace(
            output=out,
            matrix=old / "matrix-single.json",
            datasets=old / "manifest.json",
            cell=cell,
            temporal_causal_bn=False,
            resume=False,
            restart_unstarted=False,
        )
    )


if __name__ == "__main__":
    bench()
