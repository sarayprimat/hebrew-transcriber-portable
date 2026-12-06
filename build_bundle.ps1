<#
Builds the full offline package in this folder: portable Python, libraries and models.
Needs internet ONCE (on the build machine). The resulting folder runs with no internet and no installation.

Usage (PowerShell, from this folder):
    powershell -ExecutionPolicy Bypass -File build_bundle.ps1
Requirements on the build machine: Windows x64 and Python 3.12 with pip (used only to download wheels).
#>
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$pyVer = "3.12.9"
$py = Join-Path $root "python"
$sp = Join-Path $py "Lib\site-packages"
$models = Join-Path $root "models"
$tmp = Join-Path $root "_build_tmp"
New-Item -ItemType Directory -Force $tmp | Out-Null

function Get-Checked($url, $out, $sha256) {
    if (-not (Test-Path $out)) {
        Write-Host "Downloading $url"
        Invoke-WebRequest $url -OutFile "$out.part" -UseBasicParsing
        Move-Item "$out.part" $out
    }
    if ($sha256 -and (Get-FileHash $out -Algorithm SHA256).Hash.ToLower() -ne $sha256) {
        Remove-Item $out
        throw "Checksum mismatch: $out"
    }
}

# 1. Portable Python (embeddable distribution)
if (-not (Test-Path (Join-Path $py "python.exe"))) {
    $zip = Join-Path $tmp "python-embed.zip"
    Get-Checked "https://www.python.org/ftp/python/$pyVer/python-$pyVer-embed-amd64.zip" $zip $null
    Expand-Archive $zip $py -Force
}
# Search path: stdlib zip, site-packages, app folder; enable site.
Set-Content (Join-Path $py "python312._pth") -Encoding ascii -Value "python312.zip`r`n.`r`nLib\site-packages`r`n..\app`r`nimport site"

# 2. Libraries (pinned wheels for Windows x64 / CPython 3.12)
Write-Host "Installing libraries"
python -m pip install --target $sp --upgrade --only-binary=:all: --python-version 3.12 --platform win_amd64 `
    -r (Join-Path $root "requirements.txt")
# sherpa-onnx-core puts its DLLs in <target>\Scripts, where nothing finds them: move them next to sherpa's module.
if (Test-Path "$sp\Scripts") {
    Get-ChildItem "$sp\Scripts\*.dll" | Move-Item -Destination "$sp\sherpa_onnx\lib\" -Force
    Remove-Item -Recurse -Force "$sp\Scripts"
}
if (Test-Path "$sp\bin") { Remove-Item -Recurse -Force "$sp\bin" }   # converter .exe tools, not needed

# 3. Visual C++ runtime DLLs, so a machine without the VC++ redistributable works
foreach ($f in 'msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll', 'vcruntime140.dll', 'vcruntime140_1.dll',
               'concrt140.dll', 'vcomp140.dll') {
    $s = Join-Path $env:WINDIR "System32\$f"
    if ((Test-Path $s) -and -not (Test-Path (Join-Path $py $f))) { Copy-Item $s $py }
}

# 4. Models
$asr = Join-Path $models "whisper-large-v3-turbo-he-ivrit"
New-Item -ItemType Directory -Force $asr, (Join-Path $models "speaker") | Out-Null
$hf = "https://huggingface.co/ivrit-ai/whisper-large-v3-turbo-ct2/resolve/main"
foreach ($f in 'config.json', 'preprocessor_config.json', 'tokenizer.json', 'vocabulary.json', 'README.md') {
    Get-Checked "$hf/$f" (Join-Path $asr $f) $null
}
Get-Checked "$hf/model.bin" (Join-Path $asr "model.bin") "db2a2265aa012c16c7db9edda3d699c99f984efdd3f2e22a72a8ce7e9720f3a2"
Get-Checked "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx" `
    (Join-Path $models "speaker\3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx") `
    "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b"

Remove-Item -Recurse -Force $tmp
& (Join-Path $py "python.exe") -c "import faster_whisper, onnxruntime, sherpa_onnx; print('Bundle OK')"
Write-Host "Done. Drag an audio file onto transcribe.bat."
