# Desde la copia local del motor. Requiere una GPU, FFmpeg y FFprobe.
[CmdletBinding()]
param([switch]$Release)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Join-Path $PSScriptRoot '..')
try {
    foreach ($exe in @('cargo','ffmpeg','ffprobe')) {
        Get-Command $exe -ErrorAction Stop | Out-Null
    }
    $codecs = & ffmpeg -hide_banner -encoders
    if ($LASTEXITCODE -ne 0 -or -not ($codecs -match '\blibx264rgb\b')) {
        throw 'El FFmpeg instalado necesita libx264rgb para verificar el máster RGB.'
    }
    $options = @('test', '--locked')
    if ($Release) { $options += '--release' }
    & cargo @options --workspace --quiet
    if ($LASTEXITCODE -ne 0) { throw 'Fallaron las pruebas del motor.' }
    & cargo @options -p xrust3d-cli --test gpu -- --ignored
    if ($LASTEXITCODE -ne 0) { throw 'Falló la comprobación visual en GPU.' }
    Write-Output 'Verificación terminada. Pasaron las pruebas de imagen, vídeo y movimiento.'
} finally {
    Pop-Location
}
