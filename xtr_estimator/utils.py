import os

import numpy as np
from meteor import rsmap

GridShape = tuple[int, int, int]


def load_homepath() -> str:
    """Return the project root path (the directory named ``xtr_estimator``) with a
    trailing slash, located by walking up the current working directory."""
    path_parts = os.getcwd().split(os.sep)
    idx = path_parts.index("xtr_estimator")
    return os.sep.join(path_parts[: idx + 1]) + "/"

def map_to_array(m: rsmap.Map, grid_shape: GridShape) -> np.ndarray:
    """Sample `m` onto exactly `grid_shape`, bypassing gemmi's per-map auto-sizing."""
    mtz = m.to_gemmi()
    grid = mtz.transform_f_phi_to_map(
        m.amplitude_column_name,
        m.phase_column_name,
        exact_size=[int(n) for n in grid_shape],
    )
    return np.array(grid)