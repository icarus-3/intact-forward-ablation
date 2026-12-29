"""Run one combination, from the archived images and weights, without the training data.
The default is one CPU case. To reproduce GPU batches pass --limit 100 --device cuda.
"""

import argparse
import hashlib
import json
from check_push import GROUPS, SEEDS, CROSS, P1, SIX, original, base, read, digest, ACT, ENC
from cases import as_sha
import recheck
import torch, numpy as np
from policy import Policy
from frozen_cache import subhash

DIRECT = ("BB", "DD", "BD", "DB", "BD_lin", "DB_lin")
FROZEN = ("frozen_B", "frozen_D", "frozen_h_B", "frozen_h_D")


def load(seed, label, device):
    if label in FROZEN:
        mode, g = label.rsplit("_", 1)
        folder = P1 / mode / str(seed) / g
        info = read(folder / "train/frozen.json")
        policy = Policy(folder / "model", device)
        assert policy.sha == info["model_sha256"]
        for k in ENC + ACT:
            assert subhash(policy.model.state_dict(), [k]) == info["final"][k]
        return folder, policy
    if label in GROUPS or label in ("BB", "DD"):
        g = label[0]
        policy = Policy(original(seed, g) / "model", device)
        assert policy.sha == read(original(seed, g) / "train/training.json")["model_sha256"]
        return base(seed) / g, policy
    assert label in DIRECT
    v, a = label[:2]
    folder = CROSS / str(seed) / label
    evidence = read(folder / "policy.json")
    identity = evidence.pop("policy_sha256")
    assert hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest() == identity
    assert evidence["actor"] == a and evidence["encoder"] == v and evidence["finetuning_steps"] == 0
    policy = Policy(original(seed, a) / "model", device)
    assert policy.sha == evidence["actor_model"]
    donor = original(seed, v) / "model/weights_epoch_1.pt"
    assert digest(donor) == evidence["encoder_model"]
    visual = torch.load(donor, weights_only=True, map_location="cpu")
    state = policy.model.state_dict()
    # Enumerate every key. BN running_mean, running_var and num_batches_tracked are state too.
    composite = {}
    for k, tensor in state.items():
        module = k.split(".")[0]
        assert module in ACT + ENC
        composite[k] = visual[k] if module in ENC else tensor
    policy.model.load_state_dict(composite, strict=True)
    for key in ACT + ENC:
        assert subhash(policy.model.state_dict(), [key]) == evidence["modules"][key]
    assert all(not m.training for m in policy.model.modules())
    assert not any(p.requires_grad for p in policy.model.parameters())
    if label.endswith("_lin"):
        path = folder.parent / "alignment/maps.npz"
        assert digest(path) == read(path.with_name("fit.json"))["map_sha256"]
        arr = np.load(path)[label[:2]]
        assert as_sha(arr) == evidence["map_sha256"]
        w = torch.from_numpy(arr).to(device)
        # Both live and target encodings go through this same projector.
        policy.model.projector.register_forward_hook(lambda layer, args, z: z @ w)
    policy.sha = identity
    return folder, policy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("group", choices=[*GROUPS, *DIRECT, *FROZEN])
    p.add_argument("test", choices=SIX, default="novel", nargs="?")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int, default=1, help="zero selects all remaining cases")
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--check-exact", action="store_true")
    p.add_argument("--save")
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.075, 0)
    folder, policy = load(a.seed, a.group, a.device)
    if not (folder / "traces" / (a.test + ".json")).exists():
        raise ValueError("No saved comparator for this condition. See summary/counts.csv.")
    # Reuse the original numeric comparison and rollout loop, keeping the archive read-only.
    recheck.RESULTS = folder.parent
    recheck.Policy = lambda *args: policy
    print("Policy", a.seed, a.group, a.test, policy.sha, flush=True)
    a.group = folder.name
    recheck.run(a)


if __name__ == "__main__":
    main()
