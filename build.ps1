# Builds boardmaker.exe. Run from this folder:  .\build.ps1
# Needs:  pip install -r requirements.txt pyinstaller
# Pass a name to build a differently named copy, e.g.  .\build.ps1 boardmakerB
param([string]$Name = "boardmaker")
$python = "E:\Claude Projects\tools\python\venv\Scripts\python.exe"     # the author's; otherwise the one on the PATH
if (-not (Test-Path $python)) { $python = "python" }
$env:BOARDMAKER_NAME = $Name
& $python -m PyInstaller --noconfirm --distpath . --workpath build\work boardmaker.spec
