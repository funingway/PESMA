# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for IASRSystem - 视频智能添加字幕软件

Use collect_all for comprehensive dependency bundling.
"""
import os, sys
from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

PROJECT_ROOT = os.path.dirname(os.path.abspath(SPECPATH))

# ── Data files ──────────────────────────────────────────────
datas = [
    ('config/settings.json', 'config'),
    ('core', 'core'),
    ('ui', 'ui'),
    ('utils', 'utils'),
]

# ── Hidden imports base ─────────────────────────────────────
hiddenimports = [
    # Our modules
    'core.video_parser', 'core.asr_engine',
    'core.subtitle_renderer', 'core.thread_manager',
    'ui.main_window', 'ui.video_widget', 'ui.subtitle_table',
    'utils.logger', 'utils.audio_utils', 'utils.memory_manager',
    # stdlib extras
    'json', 'logging', 'threading', 'queue', 'bisect',
    'gc', 'weakref', 'collections', 'dataclasses',
    'concurrent.futures', 'traceback', 'typing', 'copy',
    'shutil', 'datetime', 'argparse', 'configparser',
    'os', 'sys', 'time', 'io', 'pathlib', 're', 'math',
    'subprocess', 'signal', 'atexit', 'tempfile',
]

# ── Use collect_all for key packages ────────────────────────
# This ensures ALL submodules, binaries, and metadata are included.
for pkg in ['transformers', 'torch', 'torchaudio', 'accelerate',
            'PyQt5', 'cv2', 'numpy', 'PIL', 'soundfile', 'sounddevice',
            'sentencepiece', 'huggingface_hub', 'safetensors',
            'pydub', 'ffmpeg', 'moviepy', 'librosa',
            'imageio', 'imageio_ffmpeg', 'tqdm', 'yaml', 'psutil']:
    try:
        __import__(pkg)
        d, b, h = collect_all(pkg, include_py_files=True)
        datas += d
        hiddenimports += h
        print(f'  [+] {pkg}: {len(d)} datas, {len(h)} hiddenimports')
    except (ImportError, Exception) as e:
        print(f'  [-] {pkg}: skipped ({e})')

# ── Exclude heavy unused packages ───────────────────────────
excludes = [
    'tkinter', 'matplotlib', 'scipy', 'jupyter', 'IPython',
    'notebook', 'pytest', 'setuptools', 'pip', 'wheel',
    'numba', 'llvmlite', 'networkx', 'sympy', 'yaml',
    'torchvision',  # not needed for ASR
]

a = Analysis(
    ['main.py'],
    pathex=[PROJECT_ROOT],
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
    name='IASRSystem',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='IASRSystem',
)
