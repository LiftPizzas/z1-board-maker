# PyInstaller's build settings, used by build.ps1.
import os

SCRIPT = os.environ.get("BOARDMAKER_SCRIPT", "boardmaker.py")
a = Analysis([SCRIPT], pathex=[SPECPATH], excludes=["tkinter", "matplotlib", "PIL", "cv2"])
# Qt's software 3D renderer: 20 MB, and this app draws nothing in 3D
a.binaries = [b for b in a.binaries if not b[0].lower().endswith("opengl32sw.dll")]
exe = EXE(PYZ(a.pure), a.scripts, a.binaries, a.datas, name=os.environ.get("BOARDMAKER_NAME", "boardmaker"),
          console=False)
