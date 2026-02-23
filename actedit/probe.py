"""
Activation probing for ActEdit.

Registers forward hooks on every transformer layer to collect hidden states
during forward passes. Averages over token positions to get one vector per
(prompt, layer). Supports Set A (target behavior) and Set B (contrasting behavior).
"""

from __future__ import annotations

import torch
from typing import Callable, List, Optional

from .model_manager import get_transformer_layers


def _make_hook(store: dict[int, list], layer_idx: int) -> Callable:
    """Create a forward hook that stores mean-pooled hidden states to CPU."""

    def hook(module, input, output):
        # output is typically (hidden_states,) or (hidden_states, ...)
        hidden = output[0] if isinstance(output, tuple) else output
        # hidden: [batch, seq_len, hidden_dim]
        # Average over sequence length -> [batch, hidden_dim]
        pooled = hidden.mean(dim=1).detach().cpu()
        if layer_idx not in store:
            store[layer_idx] = []
        store[layer_idx].append(pooled)

    return hook


def collect_activations(
    model: torch.nn.Module,
    tokenizer,
    prompts: List[str],
    progress_callback: Optional[Callable[[str], None]] = None,
) -> dict[int, list]:
    """
    Run forward passes for each prompt and collect mean-pooled hidden states
    from every transformer layer.

    Returns:
        activations[layer_idx] = list of tensors, each [batch, hidden_dim]
        (batch=1 for single prompt)
    """
    layers = get_transformer_layers(model)
    store: dict[int, list] = {}
    handles = []

    def log(msg: str):
        if progress_callback:
            progress_callback(msg)

    # Register hooks on each layer
    for i, layer in enumerate(layers):
        h = layer.register_forward_hook(_make_hook(store, i))
        handles.append(h)

    try:
        for idx, prompt in enumerate(prompts):
            log(f"Probing prompt {idx + 1}/{len(prompts)}...")
            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=False,
            )
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            with torch.no_grad():
                model(**inputs)
    finally:
        for h in handles:
            h.remove()

    return store


def probe_model(
    model: torch.nn.Module,
    tokenizer,
    prompts_a: List[str],
    prompts_b: List[str],
    progress_callback: Optional[Callable[[str], None]] = None,
) -> tuple[dict[int, list], dict[int, list]]:
    """
    Collect activations for both prompt sets.

    Returns:
        (activations_a, activations_b)
        Each is activations[layer_idx] = list of tensors [1, hidden_dim]
    """
    activations_a = collect_activations(
        model, tokenizer, prompts_a, progress_callback=progress_callback
    )
    activations_b = collect_activations(
        model, tokenizer, prompts_b, progress_callback=progress_callback
    )
    return activations_a, activations_b
