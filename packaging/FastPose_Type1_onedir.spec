# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller onedir variant.

Unlike the default onefile spec this keeps the runtime in a plain folder next
to the executable: nothing is unpacked to %TEMP% at startup, which is what
endpoint agents usually flag.
"""
import os
import sys
from pathlib import Path

ROOT = Path(SPEC).resolve().parents[1]

runtime_dll_names = [
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "msvcp140.dll",
    "msvcp140_1.dll",
    "ucrtbase.dll",
    "api-ms-win-crt-runtime-l1-1-0.dll",
    "api-ms-win-crt-math-l1-1-0.dll",
    "api-ms-win-crt-stdio-l1-1-0.dll",
    "api-ms-win-crt-string-l1-1-0.dll",
    "api-ms-win-crt-locale-l1-1-0.dll",
    "api-ms-win-crt-heap-l1-1-0.dll",
    "api-ms-win-crt-filesystem-l1-1-0.dll",
    "api-ms-win-crt-convert-l1-1-0.dll",
    "api-ms-win-crt-time-l1-1-0.dll",
    "api-ms-win-crt-environment-l1-1-0.dll",
    "api-ms-win-crt-utility-l1-1-0.dll",
]
runtime_search_dirs = [
    Path(sys.base_prefix),
    Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32",
]
runtime_binaries = []
for dll_name in runtime_dll_names:
    for search_dir in runtime_search_dirs:
        candidate = search_dir / dll_name
        if candidate.is_file():
            runtime_binaries.append((str(candidate), "."))
            break

analysis = Analysis(
    [str(ROOT / "scripts" / "run_fastpose_exe.py")],
    pathex=[str(ROOT)],
    binaries=runtime_binaries
    + [(str(ROOT / "native" / "raster_union.dll"), "native")],
    datas=[
        (
            str(ROOT / "configs" / "support_rules_v0.json"),
            "configs",
        ),
    ],
    hiddenimports=["onnxruntime"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "torch",
        "torchvision",
        "matplotlib",
        "PIL",
        "trimesh",
        "IPython",
        "pytest",
        "scipy.tests",
        "scipy.*.tests",
    ],
    noarchive=False,
)
pyz = PYZ(analysis.pure)

exe = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="FastPose_Type1",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
)

collection = COLLECT(
    exe,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    name="FastPose_Type1",
)
