"""Optional C++ layered-projection accelerator (native/layered_projection).

Mirrors ``tools/native_raster.py``: when the shared library is absent the
NumPy implementation is used, so the pipeline keeps working everywhere.
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

_DLL_NAMES = ("liblayered_projection.so", "layered_projection.dll")
_library: ctypes.CDLL | None = None
_load_attempted = False


def _candidate_paths() -> list[Path]:
    paths: list[Path] = []
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        for name in _DLL_NAMES:
            paths.append(Path(bundle) / "native" / name)
            paths.append(Path(bundle) / name)
    for name in _DLL_NAMES:
        paths.append(Path(__file__).resolve().parents[1] / "native" / name)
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
        library.layered_projection.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_longlong,
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_longlong),
            ctypes.POINTER(ctypes.c_longlong),
        ]
        library.layered_projection.restype = ctypes.c_longlong
        _library = library
        if os.environ.get("FASTPOSE_NATIVE_LOG"):
            print(f"[fastpose] native layered loaded: {path}", file=sys.stderr)
        break
    return _library


def available() -> bool:
    return _library_or_none() is not None


def layered_projection(
    triangles: np.ndarray,
    protected_flags: np.ndarray,
    cell_size_mm: float,
    layer_gap_mm: float,
) -> tuple[int, int, int] | None:
    """Return ``(layer_count, protected_layers, cell_count)`` or ``None``."""
    library = _library_or_none()
    if library is None:
        return None
    triangles = np.ascontiguousarray(np.asarray(triangles, dtype=np.float64))
    flags = np.ascontiguousarray(np.asarray(protected_flags, dtype=np.uint8))
    if not len(triangles):
        return 0, 0, 0
    protected_layers = ctypes.c_longlong(0)
    cell_count = ctypes.c_longlong(0)
    layer_count = library.layered_projection(
        triangles.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_longlong(len(triangles)),
        flags.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
        ctypes.c_double(float(cell_size_mm)),
        ctypes.c_double(float(layer_gap_mm)),
        ctypes.byref(protected_layers),
        ctypes.byref(cell_count),
    )
    return int(layer_count), int(protected_layers.value), int(cell_count.value)
