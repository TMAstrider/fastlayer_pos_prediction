"""Optional C++ projected-union rasterizer (native/raster_union.dll).

The DLL is a drop-in accelerator for ``rasterize_projected_union``. When it is
absent the NumPy implementation is used instead, so the pipeline keeps working
on machines without the compiled binary.
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

_DLL_NAME = "raster_union.dll"
_library: ctypes.CDLL | None = None
_load_attempted = False


def _candidate_paths() -> list[Path]:
    paths: list[Path] = []
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        paths.append(Path(bundle) / "native" / _DLL_NAME)
        paths.append(Path(bundle) / _DLL_NAME)
    paths.append(Path(__file__).resolve().parents[1] / "native" / _DLL_NAME)
    return paths


def _library_or_none() -> ctypes.CDLL | None:
    global _library, _load_attempted
    if os.environ.get("FASTPOSE_DISABLE_NATIVE"):
        return None
    if _load_attempted:
        return _library
    _load_attempted = True
    for path in _candidate_paths():
        if not path.is_file():
            continue
        try:
            library = ctypes.CDLL(str(path))
        except OSError:
            continue
        library.raster_union.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_longlong,
            ctypes.c_double,
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.POINTER(ctypes.c_ubyte),
        ]
        library.raster_union.restype = ctypes.c_longlong
        _library = library
        if os.environ.get("FASTPOSE_NATIVE_LOG"):
            print(f"[fastpose] native raster loaded: {path}", file=sys.stderr)
        break
    return _library


def available() -> bool:
    return _library_or_none() is not None


def rasterize(
    projected: np.ndarray,
    cell_size_mm: float,
    minimum: np.ndarray,
    maximum: np.ndarray,
) -> tuple[np.ndarray, int] | None:
    """Return ``(occupied, covered_cells)`` or ``None`` when unavailable."""
    library = _library_or_none()
    if library is None:
        return None
    projected = np.ascontiguousarray(
        np.asarray(projected, dtype=np.float64)
    )
    if not len(projected):
        return np.zeros((0, 0), dtype=bool), 0
    min_x, min_y = int(minimum[0]), int(minimum[1])
    width = int(maximum[0]) - min_x + 1
    height = int(maximum[1]) - min_y + 1
    mask = np.zeros((height, width), dtype=np.uint8)
    covered = library.raster_union(
        projected.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_longlong(len(projected)),
        ctypes.c_double(float(cell_size_mm)),
        ctypes.c_longlong(min_x),
        ctypes.c_longlong(min_y),
        ctypes.c_longlong(width),
        ctypes.c_longlong(height),
        mask.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
    )
    occupied = np.ascontiguousarray(mask.T).astype(bool)
    return occupied, int(covered)
