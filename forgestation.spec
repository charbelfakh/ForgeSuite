# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for ForgeStation (Windows standalone build)."""

from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

block_cipher = None

project_dir = Path(SPECPATH)
forgevision_dir = project_dir.parent / "forgevision"

datas = [
    (str(project_dir / "assets" / name), "assets")
    for name in (
        "forgestation.ico",
        "forgestation_tab.ico",
        "forgestation_mark_only.png",
        "forgestation_app_icon.png",
        "forgestation_lockup.png",
        "forgestation_favicon.png",
    )
]
# Bundle trained model weights when a models/ folder is present at build time, so
# the frozen exe can resolve them via core.models.locations.weights_search_base_dirs
# (they land under <_MEIPASS>/models/...). Skipped silently when absent.
models_dir = project_dir / "models"
if models_dir.is_dir():
    for weight_file in models_dir.rglob("*"):
        if weight_file.is_file():
            rel_parent = weight_file.relative_to(models_dir).parent
            datas.append((str(weight_file), str(Path("models") / rel_parent)))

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

# Optional network SDKs for ForgeAssist / the MCP server. They are lazy-imported
# (function-level), so PyInstaller would still bundle them whenever they happen to
# be installed in the build venv (e.g. a dev machine with requirements-dev.txt).
# Exclude them explicitly so the frozen app ships no network SDK regardless of the
# build environment — the app stays offline-by-default and inert without a
# credential. See docs/assistant-panel-plan.md §Guardrails (exfil risk).
excludes = [
    "anthropic",
    "openai",
    "google.genai",
    "mcp",
]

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
    excludes=excludes,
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
    icon=str(project_dir / "assets" / "forgestation.ico"),
)
