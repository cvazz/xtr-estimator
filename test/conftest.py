import os

import pytest

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def data_dir():
    """Absolute path to examples/data."""
    return os.path.join(_BASE, "examples", "data")


@pytest.fixture
def rsegfp2_dir(data_dir):
    return os.path.join(data_dir, "rsEGFP2")


@pytest.fixture
def photolyase_dir(data_dir):
    return os.path.join(data_dir, "photolyase")


@pytest.fixture
def typed_ds():
    """Factory for a tiny in-memory ``rs.DataSet`` with columns of chosen MTZ dtype.

    Usage: ``typed_ds({"F": "F", "PHI": "P", "SIGF": "Q", "I": "J", "Rfree": "I"})``
    — values are dummy; only the dtype (F/P/Q/J amplitude/phase/stddev/intensity,
    I = MTZInt) matters for column classification / inference / R-free detection.
    No HKL index is set (not needed by those code paths).
    """
    import numpy as np
    import reciprocalspaceship as rs

    _MTZ = {
        "F": rs.StructureFactorAmplitudeDtype,
        "P": rs.PhaseDtype,
        "Q": rs.StandardDeviationDtype,
        "J": rs.IntensityDtype,
        "I": rs.MTZIntDtype,
    }

    def _make(cols: dict[str, str], n: int = 6):
        data = {
            name: rs.DataSeries(np.arange(1, n + 1), dtype=_MTZ[letter]())
            for name, letter in cols.items()
        }
        return rs.DataSet(data)

    return _make
