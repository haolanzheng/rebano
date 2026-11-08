from pathlib import Path
import shutil

import numpy as np
from scipy.interpolate import RegularGridInterpolator


def stage_input(filename, input_dir):
    filename = Path(filename)
    staged = Path(input_dir) / filename.name
    if not staged.is_file():
        staged.parent.mkdir(parents=True, exist_ok=True)
        print(f"Copying {filename} to {staged}", flush=True)
        shutil.copyfile(filename, staged)
    return staged


def load_coefficients(filename, points, start, count, cache_file):
    cache_file = Path(cache_file)
    if cache_file.exists():
        values = np.load(cache_file)
        if values.shape == (count, len(points)):
            return values.astype(np.float32, copy=False)

    fields = np.load(filename, mmap_mode="r")
    if start + count > fields.shape[-1]:
        raise ValueError("Requested samples exceed the available Darcy data")
    grid_x = np.linspace(0, 1, fields.shape[0])
    grid_y = np.linspace(0, 1, fields.shape[1])
    values = np.empty((count, len(points)), dtype=np.float32)
    for i in range(count):
        a = RegularGridInterpolator((grid_x, grid_y), fields[:, :, start + i], method="cubic")
        values[i] = a(points)
        if (i + 1) % 100 == 0:
            print(f"Interpolated {i + 1}/{count} fields", flush=True)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_file, values)
    return values
