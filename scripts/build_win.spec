# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir Windows build specification for PhotoCull.

Engineering Red Line #7:
- Strictly --onedir portable folder mode (NEVER --onefile).
- Offline AI model weights stay EXTERNAL in dist/PhotoCull/models/ alongside PhotoCull.exe.
- Excludes PyTorch / TensorFlow / CUDA / test packages.
"""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent

datas = [
    (str(ROOT / "app" / "web"), "app/web"),
]
# Collect mediapipe & pywebview runtime data assets (excluding large model files)
datas += collect_data_files("mediapipe", include_py_files=False)

hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "sklearn.utils._typedefs",
    "sklearn.neighbors._partition_nodes",
    "webview",
    "clr_loader",
    "pythonnet",
]
hiddenimports += collect_submodules("app")

excludes = [
    "torch",
    "torchvision",
    "torchaudio",
    "tensorflow",
    "keras",
    "ultralytics",
    "pytest",
    "tkinter",
    "matplotlib.tests",
]

a = Analysis(
    [str(ROOT / "app" / "main.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PhotoCull",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="PhotoCull",
)
