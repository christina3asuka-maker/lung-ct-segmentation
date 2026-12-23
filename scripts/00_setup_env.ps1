# =====================================================================
#  00_setup_env.ps1  -  One-click Anaconda environment for lung CT seg
#
#  Usage (from the project root):
#     powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\00_setup_env.ps1
#
#  Options:
#     -EnvName lungseg          conda env name
#     -CondaRoot D:\software\anaconda3
#     -PipIndex  <url>          PyPI mirror for ordinary packages
#     -TorchIndex <url>         CUDA wheel index for torch/torchvision
#     -TorchPkgs "torch==2.5.1 torchvision==0.20.1"
#     -Recreate                 delete the env first if it exists
#     -SkipTorch                install everything except torch
# =====================================================================
[CmdletBinding()]
param(
    [string]$EnvName    = 'lungseg',
    [string]$PythonVer  = '3.11',
    [string]$CondaRoot  = 'D:\software\anaconda3',
    [string]$PipIndex   = 'https://pypi.tuna.tsinghua.edu.cn/simple',
    [string]$TorchIndex = 'https://download.pytorch.org/whl/cu121',
    [string]$TorchPkgs  = 'torch==2.5.1 torchvision==0.20.1',
    [switch]$Recreate,
    [switch]$SkipTorch
)

# 注意：PowerShell 5.1 里原生命令往 stderr 写内容会被当成 NativeCommandError，
# 在 ErrorActionPreference='Stop' 下会直接终止脚本（conda 的 WARNING 就会触发）。
# 因此这里用 Continue，并且所有外部命令的成败一律由 $LASTEXITCODE 判断。
$ErrorActionPreference = 'Continue'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$LogDir      = Join-Path $ProjectRoot 'docs\logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogFile     = Join-Path $LogDir ('setup_{0}.log' -f (Get-Date -Format 'yyyyMMdd_HHmmss'))

function Write-Step {
    param([string]$Msg)
    $line = '[{0}] {1}' -f (Get-Date -Format 'HH:mm:ss'), $Msg
    Write-Host $line -ForegroundColor Cyan
    Add-Content -LiteralPath $LogFile -Value $line -Encoding UTF8
}

function Invoke-Logged {
    param([string]$Exe, [string[]]$ArgList)
    # *>&1 汇总所有流；配合 Continue，原生命令的 stderr 不会中断脚本
    & $Exe @ArgList *>&1 | Tee-Object -FilePath $LogFile -Append | Out-Host
    return $LASTEXITCODE
}

Write-Step "project root : $ProjectRoot"
Write-Step "log file     : $LogFile"

# ---------------------------------------------------------------- 1. conda
$conda = Join-Path $CondaRoot 'Scripts\conda.exe'
if (-not (Test-Path -LiteralPath $conda)) {
    throw "conda.exe not found at '$conda'. Pass -CondaRoot <your anaconda dir>."
}
$envPy = Join-Path $CondaRoot ("envs\{0}\python.exe" -f $EnvName)
Write-Step "conda        : $conda"
Write-Step "env python   : $envPy"

if ($Recreate -and (Test-Path -LiteralPath (Join-Path $CondaRoot "envs\$EnvName"))) {
    Write-Step "removing existing env '$EnvName' ..."
    Invoke-Logged $conda @('env', 'remove', '-y', '-n', $EnvName) | Out-Null
}

# ------------------------------------------------------- 2. create the env
if (-not (Test-Path -LiteralPath $envPy)) {
    Write-Step "creating conda env '$EnvName' (python $PythonVer) ..."
    $code = Invoke-Logged $conda @('create', '-y', '-n', $EnvName, ("python={0}" -f $PythonVer))
    if ($code -ne 0) {
        Write-Step "defaults channel failed (exit $code), retrying with conda-forge ..."
        $code = Invoke-Logged $conda @('create', '-y', '-n', $EnvName, ("python={0}" -f $PythonVer), '-c', 'conda-forge')
    }
    if ($code -ne 0) { throw "conda create failed with exit code $code" }
} else {
    Write-Step "env already exists, reusing it"
}

# ------------------------------------------------------------ 3. pip tools
Write-Step 'upgrading pip / setuptools / wheel ...'
$code = Invoke-Logged $envPy @('-m', 'pip', 'install', '--progress-bar', 'off', '--upgrade', 'pip', 'setuptools', 'wheel', '-i', $PipIndex)
if ($code -ne 0) { Write-Step 'WARNING: pip upgrade failed, continuing' }

# ----------------------------------------------------------------- 4. torch
if (-not $SkipTorch) {
    Write-Step "installing torch from $TorchIndex ..."
    $torchArgs = @('-m', 'pip', 'install', '--progress-bar', 'off') + ($TorchPkgs -split '\s+') + @('--index-url', $TorchIndex)
    $code = Invoke-Logged $envPy $torchArgs
    if ($code -ne 0) {
        Write-Step "torch install from CUDA index failed (exit $code), retrying from PyPI mirror ..."
        $torchArgs = @('-m', 'pip', 'install', '--progress-bar', 'off') + ($TorchPkgs -split '\s+') + @('-i', $PipIndex)
        $code = Invoke-Logged $envPy $torchArgs
    }
    if ($code -ne 0) { throw "torch install failed with exit code $code" }
}

# ---------------------------------------------------- 5. project dependencies
$req = Join-Path $ProjectRoot 'requirements.txt'
if (-not (Test-Path -LiteralPath $req)) { throw "requirements.txt not found: $req" }
Write-Step "installing project dependencies from $req ..."
$code = Invoke-Logged $envPy @('-m', 'pip', 'install', '--progress-bar', 'off', '-r', $req, '-i', $PipIndex)
if ($code -ne 0) { throw "dependency install failed with exit code $code" }

# ------------------------------------------- 6. re-assert the CUDA torch build
# 有些依赖（如 MONAI 新版本）会声明更高的 torch 下限，pip 可能把 cu121 版
# 换成 PyPI 上的 CPU 版。这里在最后一步强制装回，保证 GPU 可用。
if (-not $SkipTorch) {
    Write-Step 're-asserting the pinned CUDA torch build ...'
    $torchArgs = @('-m', 'pip', 'install', '--progress-bar', 'off', '--no-deps',
                   '--force-reinstall') + ($TorchPkgs -split '\s+') + @('--index-url', $TorchIndex)
    $code = Invoke-Logged $envPy $torchArgs
    if ($code -ne 0) { Write-Step 'WARNING: torch re-assert failed; check GPU availability manually' }
}

# ------------------------------------------- 7. optional auto-labelling tool
Write-Step 'attempting optional package: lungmask (auto pre-labelling) ...'
$code = Invoke-Logged $envPy @('-m', 'pip', 'install', '--progress-bar', 'off', 'lungmask', '-i', $PipIndex)
if ($code -ne 0) { Write-Step 'WARNING: lungmask not installed (optional). Install later if needed.' }

# ------------------------------------------------------------- 7. verify
$verify = Join-Path $ProjectRoot 'scripts\99_verify_env.py'
if (Test-Path -LiteralPath $verify) {
    Write-Step 'running environment verification ...'
    Invoke-Logged $envPy @($verify) | Out-Null
}

# ------------------------------------------------------------- 8. freeze
$lock = Join-Path $ProjectRoot 'requirements.lock.txt'
Write-Step "freezing exact versions to $lock ..."
& $envPy -m pip freeze | Out-File -LiteralPath $lock -Encoding utf8
Write-Step 'DONE. Activate with:  conda activate '"$EnvName"
