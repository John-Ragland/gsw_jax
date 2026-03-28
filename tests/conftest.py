"""Shared fixtures for gsw_jax tests."""

from __future__ import annotations

import os

import gsw
import jax
import numpy as np
import pytest
from gsw.tests.check_functions import Bunch

# JAX must be configured for float64 before any JAX code runs.
jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="session")
def cv() -> Bunch:
    """Load the TEOS-10 check-value dataset bundled with gsw-python.

    This dataset contains canonical oceanographic test profiles used as
    inputs and reference outputs for all GSW function validation.
    """
    data_path = os.path.join(os.path.dirname(gsw.__file__), "tests", "gsw_cv_v3_0.npz")
    return Bunch(np.load(data_path))
