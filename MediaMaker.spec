# PyInstaller recipe for the single-file MediaMaker.exe.
# Build:  pyinstaller MediaMaker.spec   ->  dist/MediaMaker.exe
from pathlib import Path

ROOT = Path(SPECPATH)

a = Analysis(
    [str(ROOT / "mediamaker.py")],
    pathex=[str(ROOT)],
    datas=[
        (str(ROOT / "mediamaker" / "static"), "mediamaker/static"),   # web UI page
        (str(ROOT / "profiles.yaml"), "."),                            # default model list (used if none next to the exe)
        (str(ROOT / "assets"), "assets"),                              # icon (exe + browser tab)
    ],
    hiddenimports=[
        "mediamaker.webui", "mediamaker.setup", "mediamaker.service",
        "mediamaker.workflows.image", "mediamaker.workflows.video",
    ],
    excludes=["tkinter", "pytest"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="MediaMaker",
    icon=str(ROOT / "assets" / "mediamaker.ico"),
    console=True,          # the console window shows progress and the UI address
    upx=False,
)
