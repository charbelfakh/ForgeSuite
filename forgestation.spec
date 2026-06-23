# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for ForgeStation (Windows standalone build)."""

from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

block_cipher = None

project_dir = Path(SPECPATH)
forgevision_dir = project_dir.parent / "forgevision"

datas = [(str(project_dir / "assets" / "forgestation.png"), "assets")]
binaries = []
hiddenimports = [
    "forgevision",
    "forgevision.config",
    "forgevision.core.factory",
    "sklearn",
    "sklearn.utils",
    "sklearn.utils._typedefs",
    "sklearn.neighbors._partition_nodes",
    "sklearn.neighbors._quad_tree",
    "cv2",
    "numpy",
    "PIL",
]

hiddenimports += collect_submodules("reportlab")

for package in ("torch", "torchvision", "reportlab"):
    pkg_datas, pkg_binaries, pkg_hidden = collect_all(package)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hidden

pathex = [str(project_dir)]
if forgevision_dir.is_dir():
    pathex.append(str(forgevision_dir))

a = Analysis(
    ["main.py"],
    pathex=pathex,
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="ForgeStation",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(project_dir / "assets" / "forgestation.png"),
)
