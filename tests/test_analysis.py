import pytest
import torch

from actedit.analysis import run_svd_per_layer


def test_run_svd_per_layer_accepts_tensor_buffers():
    activations_a = {
        0: torch.randn(5, 8),
        1: torch.randn(5, 8),
    }
    activations_b = {
        0: torch.randn(5, 8),
        1: torch.randn(5, 8),
    }

    directions, singular_values = run_svd_per_layer(activations_a, activations_b, top_k=3)

    assert set(directions.keys()) == {0, 1}
    assert directions[0].shape == (3, 8)
    assert singular_values[0].shape == (3,)


def test_run_svd_per_layer_validates_shapes():
    activations_a = {0: torch.randn(3, 8)}
    activations_b = {0: torch.randn(3, 7)}

    with pytest.raises(ValueError, match="Activation shape mismatch"):
        run_svd_per_layer(activations_a, activations_b, top_k=2)
