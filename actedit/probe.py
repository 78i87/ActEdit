"""
Activation probing for ActEdit.

Registers forward hooks on every transformer layer to collect hidden states
during forward passes. Averages over token positions to get one vector per
(prompt, layer). Supports Set A (target behavior) and Set B (contrasting behavior).
"""

from __future__ import annotations

import torch
from typing import Callable, List, Optional

from .model_manager import get_model_input_device, get_transformer_layers


def _make_hook(
    store: dict[int, torch.Tensor],
    layer_idx: int,
    n_prompts: int,
    index_getter: Callable[[], int],
    storage_dtype: torch.dtype,
) -> Callable:
    """Create a forward hook that writes pooled hidden states into a preallocated buffer."""

    def hook(module, input, output):
        # output is typically (hidden_states,) or (hidden_states, ...)
        hidden = output[0] if isinstance(output, tuple) else output
        # hidden: [batch, seq_len, hidden_dim]
        # Average over sequence length -> [batch, hidden_dim]
        pooled = hidden.mean(dim=1).detach()
        if layer_idx not in store:
            store[layer_idx] = torch.empty(
                (n_prompts, pooled.shape[-1]),
                dtype=storage_dtype,
                device="cpu",
            )
        prompt_index = index_getter()
        store[layer_idx][prompt_index].copy_(pooled[0].to(dtype=storage_dtype, device="cpu"))

    return hook


def collect_activations(
    model: torch.nn.Module,
    tokenizer,
    prompts: List[str],
    input_device: Optional[torch.device] = None,
    storage_dtype: torch.dtype = torch.float16,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> dict[int, torch.Tensor]:
    """
    Run forward passes for each prompt and collect mean-pooled hidden states
    from every transformer layer.

    Returns:
        activations[layer_idx] = tensor [n_prompts, hidden_dim]
    """
    layers = get_transformer_layers(model)
    if not prompts:
        return {}

    device = input_device or get_model_input_device(model)
    store: dict[int, torch.Tensor] = {}
    handles = []
    current_prompt = -1

    def get_prompt_index() -> int:
        return current_prompt

    def log(msg: str):
        if progress_callback:
            progress_callback(msg)

    # Register hooks on each layer
    for i, layer in enumerate(layers):
        h = layer.register_forward_hook(
            _make_hook(
                store=store,
                layer_idx=i,
                n_prompts=len(prompts),
                index_getter=get_prompt_index,
                storage_dtype=storage_dtype,
            )
        )
        handles.append(h)

    try:
        for idx, prompt in enumerate(prompts):
            current_prompt = idx
            log(f"Probing prompt {idx + 1}/{len(prompts)}...")
            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=False,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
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
    input_device: Optional[torch.device] = None,
    storage_dtype: torch.dtype = torch.float16,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """
    Collect activations for both prompt sets.

    Returns:
        (activations_a, activations_b)
        Each is activations[layer_idx] = tensor [n_prompts, hidden_dim]
    """
    activations_a = collect_activations(
        model,
        tokenizer,
        prompts_a,
        input_device=input_device,
        storage_dtype=storage_dtype,
        progress_callback=progress_callback,
    )
    activations_b = collect_activations(
        model,
        tokenizer,
        prompts_b,
        input_device=input_device,
        storage_dtype=storage_dtype,
        progress_callback=progress_callback,
    )
    return activations_a, activations_b
