"""A deployment-only change for Direct with one executed block per replan. The training model is unchanged."""

import torch


@torch.inference_mode()
def first_block(model, info):
    if model.training or model.intent_mode != "goal_displacement" or not model.actor_warmstart:
        raise ValueError("Requires an eval-mode goal-displacement INTACT actor")
    param = next(model.parameters())
    pixels = info["pixels"].to(device=param.device)
    goal = info["goal"].to(device=param.device)
    prev = model._coerce_action_history(
        info["action"],
        batch_size=pixels.shape[0],
        seq_len=pixels.shape[1],
        action_dim=model.get_action_dim(),
        device=param.device,
        dtype=param.dtype,
    )
    z = model.encode({"pixels": pixels})["emb"][:, -1]
    target = model.encode({"pixels": goal})["emb"][:, -1]
    prior = model.action_encoder(prev[:, -1:])[:, -1]
    # The next decision receives fresh pixels. No predicted latent or later action is consumed.
    return model.intent_actor.action_mean(z, model.goal_intent(z, target, 1), prior)[:, None, :]
