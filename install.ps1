# Install and smoke-test TerraSense in a private native Windows environment.
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$python = Join-Path $root 'env\Scripts\python.exe'
$cli = Join-Path $root 'env\Scripts\terrasense.exe'

function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program exited with code $LASTEXITCODE" }
}

if (!(Test-Path -LiteralPath $python)) {
    if (Test-Path -LiteralPath "$root\env") { throw "Existing env is not a Windows virtual environment: $root\env" }
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.11 -V 2>$null
        if ($LASTEXITCODE -eq 0) { Invoke-Checked py @('-3.11','-m','venv',"$root\env") }
    }
    if (!(Test-Path $python) -and (Get-Command uv -ErrorAction SilentlyContinue)) {
        Invoke-Checked uv @('python','install','3.11')
        $base = & uv python find --no-project 3.11
        if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 was not found' }
        Invoke-Checked $base @('-m','venv',"$root\env")
    }
    if (!(Test-Path $python)) {
        Invoke-Checked python @('-c','import sys; sys.exit(sys.version_info < (3,11))')
        Invoke-Checked python @('-m','venv',"$root\env")
    }
}
$work = Join-Path ([IO.Path]::GetTempPath()) ('terrasense-' + [Guid]::NewGuid())
$stage = Join-Path $work 'source'
$task = Join-Path $work 'task'
New-Item -ItemType Directory -Path $stage,$task | Out-Null
$names = 'PYTHONHOME','PYTHONPATH','TERRASENSE_WORKSPACE','TERRASENSE_SESSION_PATH','TERRASENSE_LOG_DIR','TERRASENSE_TRAJECTORY_DIR'
$saved = @{}
Push-Location $task
try {
    foreach ($name in $names) {
        $saved[$name] = [Environment]::GetEnvironmentVariable($name)
        [Environment]::SetEnvironmentVariable($name, $null)
    }
    foreach ($item in 'src','docs','manifests','pyproject.toml','MANIFEST.in','README.md','LICENSE','THIRD_PARTY_NOTICES.md') {
        Copy-Item -LiteralPath (Join-Path $root $item) -Destination $stage -Recurse
    }
    Invoke-Checked $python @('-m','pip','install','--disable-pip-version-check','--constraint',"$root\manifests\environment.freeze.txt",$stage)
    Invoke-Checked $python @('-m','pip','check')
    $mesa = Join-Path $root 'env\mesa'
    if (!(Test-Path "$mesa/opengl32.dll") -or !(Test-Path "$mesa/libgallium_wgl.dll")) {
        $archive = $env:TERRASENSE_MESA_ARCHIVE
        if (!$archive) {
            $archive = Join-Path $work 'mesa.7z'
            $url = 'https://github.com/pal1000/mesa-dist-win/releases/download/26.3.1/mesa3d-26.3.1-release-msvc.7z'
            Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $archive
        }
        Invoke-Checked tar.exe @('-xf',$archive,'-C',$work,'x64/opengl32.dll','x64/libgallium_wgl.dll')
        New-Item -ItemType Directory -Force $mesa | Out-Null
        Copy-Item "$work/x64/libgallium_wgl.dll","$work/x64/opengl32.dll" -Destination $mesa
    }
    Invoke-Checked $cli @('new')
    Invoke-Checked $cli @('render-frame','0','recording.jsonc','check')
    Invoke-Checked $python @('-c',"from pathlib import Path; from TerraSense.sdk import validate_episode_hdf5; print(validate_episode_hdf5(Path('check/walk/episode.h5')))")
} finally {
    Pop-Location
    foreach ($name in $saved.Keys) { [Environment]::SetEnvironmentVariable($name, $saved[$name]) }
    Remove-Item -LiteralPath $work -Recurse -Force
}
Write-Host "Installed: $cli"
