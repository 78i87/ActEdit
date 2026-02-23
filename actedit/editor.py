"""
Norm-preserving orthogonal projection for ActEdit.

Removes identified directions from model weights via:
  W_new = W - (W @ v) @ v^T   (orthogonal projection)
  then rescale to preserve Frobenius norm.

Handles 4-bit/8-bit quantized weights by dequantizing, editing, and replacing
with standard nn.Linear (fp16).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Callable, Dict, List, Literal, Optional

from .model_manager import get_transformer_layers, get_target_projection_names

try:
    import bitsandbytes as bnb
    HAS_BNB = True
except ImportError:
    HAS_BNB = False

EditMode = Literal["basic", "advanced", "aggressive"]

MODE_CONFIG = {
    "basic": {"k": 1, "refinement_passes": 0},
    "advanced": {"k": 4, "refinement_passes": 1},
    "aggressive": {"k": 8, "refinement_passes": 2},
}


def _get_weight_tensor(module: nn.Module) -> tuple[torch.Tensor, bool]:
    """
    Extract fp16/fp32 weight from a linear layer.
    For bnb Linear4bit/Linear8bit, dequantize first.
    Returns (weight_tensor, was_quantized).
    """
    if not hasattr(module, "weight"):
        return None, False  # type: ignore

    w = module.weight
    if isinstance(w, nn.Parameter) and w.dtype in (torch.float16, torch.bfloat16, torch.float32):
        return w.data.clone(), False

    if HAS_BNB:
        if hasattr(w, "quant_state") and w.quant_state is not None:
            # Params4bit
            W_fp = bnb.functional.dequantize_4bit(
                w.data,
                w.quant_state,
                quant_type=getattr(w.quant_state, "quant_type", "nf4"),
            )
            return W_fp, True
        # 8-bit uses different structure; try dequantize_blockwise if needed
        if "Params8bit" in type(w).__name__ or (hasattr(w, "quant_state") and hasattr(w.quant_state, "absmax")):
            try:
                W_fp = bnb.functional.dequantize_blockwise(w.data, quant_state=w.quant_state)
                return W_fp.float().half(), True
            except Exception:
                pass

    return None, False


def _apply_projection(
    W: torch.Tensor,
    v: torch.Tensor,
    project_output: bool = False,
    preserve_norm: bool = True,
) -> torch.Tensor:
    """
    Orthogonal projection: remove component of W along v.
    - project_output=False (input projection): v in in_features. W_new = W - (W @ v) @ v^T
    - project_output=True (output projection): v in out_features. W_new = W - v @ (v^T @ W)
    """
    v = v.to(W.device, W.dtype)
    v = v / (v.norm() + 1e-8)
    original_norm = W.norm().item()
    if project_output:
        # v is [out_features]; remove output component so v^T @ W = 0
        # proj = v @ (v^T @ W) = v.unsqueeze(-1) @ (v.unsqueeze(0) @ W)
        coefs = v.unsqueeze(0) @ W  # [1, in_features]
        proj = v.unsqueeze(-1) @ coefs  # [out, in]
        W_new = W - proj
    else:
        # v is [in_features]; remove input component: W - (W @ v) @ v^T
        proj = (W @ v.unsqueeze(-1)) @ v.unsqueeze(0)
        W_new = W - proj
    if preserve_norm:
        new_norm = W_new.norm().item()
        if new_norm > 1e-8:
            W_new = W_new * (original_norm / new_norm)
    return W_new


def _replace_with_linear(parent: nn.Module, name: str, W: torch.Tensor, bias: Optional[torch.Tensor] = None):
    """Replace a submodule with a standard nn.Linear holding the given weight."""
    old = getattr(parent, name)
    new_linear = nn.Linear(W.shape[1], W.shape[0], bias=old.bias is not None, device=W.device, dtype=W.dtype)
    new_linear.weight.data = W
    if old.bias is not None and bias is None:
        new_linear.bias.data = old.bias.data.clone()
    elif bias is not None:
        new_linear.bias.data = bias
    setattr(parent, name, new_linear)


def apply_edits(
    model: nn.Module,
    directions: Dict[int, torch.Tensor],
    layer_range: Optional[tuple[int, int]] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> None:
    """
    Apply norm-preserving orthogonal projection to remove directions from
    target layers (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj).
    """
    target_names = get_target_projection_names(model)
    layers = get_transformer_layers(model)

    def log(msg: str):
        if progress_callback:
            progress_callback(msg)

    start, end = layer_range or (0, len(layers) - 1)
    start = max(0, start)
    end = min(len(layers) - 1, end)

    for layer_idx in range(start, end + 1):
        if layer_idx not in directions:
            continue
        dirs = directions[layer_idx]  # [k, hidden_dim]
        block = layers[layer_idx]

        # Output projection for layers whose output feeds residual stream (hidden_dim)
        output_proj_layers = {"o_proj", "down_proj"}

        for name in target_names:
            if not hasattr(block, name):
                continue
            sub = getattr(block, name)
            result = _get_weight_tensor(sub)
            if result[0] is None:
                continue
            W, was_quantized = result
            W = W.clone()
            project_output = name in output_proj_layers

            for i in range(dirs.shape[0]):
                v = dirs[i]
                # For output projection, v must match W's out_features. For input, in_features.
                if project_output and v.shape[0] != W.shape[0]:
                    continue  # v is hidden_dim, W out_features must match
                if not project_output and v.shape[0] != W.shape[1]:
                    continue  # v is hidden_dim, W in_features must match
                W = _apply_projection(W, v, project_output=project_output)

            if was_quantized:
                _replace_with_linear(block, name, W)
            else:
                sub.weight.data = W.to(sub.weight.device, sub.weight.dtype)

        log(f"Edited layer {layer_idx + 1}/{end + 1}")


def run_full_edit(
    model: nn.Module,
    directions: Dict[int, torch.Tensor],
    mode: EditMode,
    layer_range: Optional[tuple[int, int]] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> None:
    """
    Run the edit pipeline with mode-specific k and optional refinement.
    For now, refinement is a placeholder (would re-probe and re-run SVD);
    we apply a single edit pass with the given directions.
    """
    config = MODE_CONFIG[mode]
    k = config["k"]
    # Truncate directions to top-k if needed
    dirs_trimmed = {}
    for layer_idx, D in directions.items():
        actual_k = min(k, D.shape[0])
        dirs_trimmed[layer_idx] = D[:actual_k]
    apply_edits(model, dirs_trimmed, layer_range=layer_range, progress_callback=progress_callback)
