"""Tests for waveform utiliities."""

import numpy as np
import pytest
from simpeg.electromagnetics.utils import generate_diffusive_time_steps


def test_generate_diffusive_time_steps_output_properties():
    """Verify output shape, dtype, total duration, and step progression."""
    time_length = 1.5
    n_unique_sizes = 4
    n_steps_per_size = 5
    scale_factor = 2.0

    steps = generate_diffusive_time_steps(
        time_length, n_unique_sizes, n_steps_per_size, scale_factor
    )

    assert isinstance(steps, np.ndarray)
    assert steps.ndim == 1
    assert steps.shape == (n_unique_sizes * n_steps_per_size,)
    assert np.isclose(np.sum(steps), time_length)

    # Verify each block is constant and scales by scale_factor
    blocks = steps.reshape(n_unique_sizes, n_steps_per_size)
    for i in range(n_unique_sizes):
        assert np.allclose(blocks[i], blocks[i, 0])
        if i > 0:
            assert np.isclose(blocks[i, 0] / blocks[i - 1, 0], scale_factor)


@pytest.mark.parametrize(
    "time_length, n_unique_sizes, n_steps_per_size, scale_factor",
    [
        (0.01, 3, 4, 1.5),
        (10.0, 5, 2, 3.0),
        (2.0, 1, 10, 2.5),
        (5.0, 4, 1, 1.2),
        (1.0, 4, 5, 1.0),  # Uniform time stepping edge case
    ],
)
def test_generate_diffusive_time_steps_parameter_combinations(
    time_length, n_unique_sizes, n_steps_per_size, scale_factor
):
    """Test valid parameter combinations including uniform steps."""
    steps = generate_diffusive_time_steps(
        time_length, n_unique_sizes, n_steps_per_size, scale_factor
    )

    assert len(steps) == n_unique_sizes * n_steps_per_size
    assert np.isclose(np.sum(steps), time_length)
    assert np.all(steps > 0)


def test_generate_diffusive_time_steps_exact_values():
    """Compare output against hand-calculated analytical step values."""
    # With time_length=7.0, n_unique=3, n_per=1, scale=2.0:
    # intervals =, sum = 7 -> dt = 1.0 -> steps = [1.0, 2.0, 4.0]
    steps = generate_diffusive_time_steps(
        time_length=7.0,
        n_unique_sizes=3,
        n_steps_per_size=1,
        scale_factor=2.0,
    )
    expected = np.array([1.0, 2.0, 4.0])
    np.testing.assert_allclose(steps, expected)
