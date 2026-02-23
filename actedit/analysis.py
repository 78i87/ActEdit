"""
SVD analysis of activation differences for ActEdit.

For each layer:
  1. Stack Set A and Set B activations
  2. Compute difference matrix D = A - B
  3. Center D
  4. Run SVD and take top-k right singular vectors as edit directions
"""

from __future__ import annotations

import torch
from typing import Callable, Dict, List, Optional, Tuple


def run_svd_per_layer(
    activations_a: Dict[int, List[torch.Tensor]],
    activations_b: Dict[int, List[torch.Tensor]],
    top_k: int = 4,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """
    Run SVD on the per-layer difference matrices.

    For each layer l:
      - A_l = stack(activations_a[l])  [n_prompts, hidden_dim]
      - B_l = stack(activations_b[l])  [n_prompts, hidden_dim]
      - D_l = A_l - B_l
      - Center: D_l = D_l - D_l.mean(dim=0)
      - U, S, Vh = svd(D_l)
      - directions[l] = Vh[:k]  [k, hidden_dim]
      - singular_values[l] = S[:k]

    Returns:
        (directions, singular_values)
        directions[layer_idx]: [k, hidden_dim]
        singular_values[layer_idx]: [k]
    """
    directions: Dict[int, torch.Tensor] = {}
    singular_values: Dict[int, torch.Tensor] = {}

    def log(msg: str):
        if progress_callback:
            progress_callback(msg)

    layer_indices = sorted(set(activations_a.keys()) & set(activations_b.keys()))
    n_pairs_a = len(activations_a.get(layer_indices[0], []))
    n_pairs_b = len(activations_b.get(layer_indices[0], []))

    if n_pairs_a != n_pairs_b:
        raise ValueError(
            f"Set A and Set B must have same number of prompts (got {n_pairs_a} vs {n_pairs_b})"
        )

    n_pairs = n_pairs_a
    actual_k = min(top_k, n_pairs, activations_a[layer_indices[0]][0].shape[-1])

    for i, layer_idx in enumerate(layer_indices):
        log(f"SVD layer {i + 1}/{len(layer_indices)}...")
        list_a = activations_a[layer_idx]
        list_b = activations_b[layer_idx]
        A = torch.cat(list_a, dim=0)  # [n_pairs, hidden_dim]
        B = torch.cat(list_b, dim=0)  # [n_pairs, hidden_dim]
        D = A.float() - B.float()  # [n_pairs, hidden_dim]
        D = D - D.mean(dim=0)  # center

        U, S, Vh = torch.linalg.svd(D, full_matrices=False)
        # Vh rows are right singular vectors; top-k by singular value
        dirs = Vh[:actual_k].clone()  # [k, hidden_dim]
        svs = S[:actual_k].clone()  # [k]
        directions[layer_idx] = dirs
        singular_values[layer_idx] = svs

    return directions, singular_values
