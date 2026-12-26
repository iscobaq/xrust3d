# From the repository root, after cargo build --release
# .\scripts\benchmark.ps1 -Repeats 3
[CmdletBinding()]
param(
    [ValidateRange(1,20)][int]$Repeats = 1,
    [string]$Executable = (Join-Path $PSScriptRoot '../target/release/xrust3d.exe'),
    [string]$Output = (Join-Path ([System.IO.Path]::GetTempPath()) "xrust-bench-$([guid]::NewGuid())")
)
$ErrorActionPreference = 'Stop'
$exe = (Resolve-Path -LiteralPath $Executable).Path
$dir = (New-Item -ItemType Directory -Path $Output).FullName
$plans = Join-Path $PSScriptRoot '../examples'
$cases = @(
    @{Name='academia_practica'; First=5; Last=64; Width=960; Frames=118},
    @{Name='fluidez'; First=0; Last=90; Width=960; Frames=90},
    @{Name='motor_vivo'; First=465; Last=525; Width=540; Frames=120}
)
$oldDepth = $env:XRUST3D_READBACKS
$oldProfile = $env:XRUST3D_DATOS
Write-Host "Resultados en $dir"
try {
    $env:XRUST3D_DATOS = '1'
    $rows = foreach ($case in $cases) {
        $name = $case.Name
        $plan = Join-Path $plans "$name/plan.json"
        $ref = $null
        for ($run = 1; $run -le $Repeats; $run++) {
            # Alternate the order to distribute startup and thermal effects.
            $depths = if ($run % 2) { 1,3 } else { 3,1 }
            foreach ($depth in $depths) {
                $base = Join-Path $dir "$name-$run-$depth"
                $env:XRUST3D_READBACKS = "$depth"
                $timer = [System.Diagnostics.Stopwatch]::StartNew()
                $params = @('--root',$dir,'produce',$name,'--plan',$plan,'--rapido',
                    '--tramo',$case.First,$case.Last,'--width',$case.Width,
                    '--encoder','x264','--out',"$base.mp4")
                $log = & $exe @params 2>&1
                $timer.Stop()
                $code = $LASTEXITCODE
                $log | Set-Content -LiteralPath "$base.log" -Encoding utf8
                if ($code -ne 0) { throw "Render $code. Consulta $base.log" }
                $stats = [string]($log | Select-Object -Last 1)
                if ($stats -notmatch '\| (\d+)f en ([0-9.]+)s \(([0-9.]+) fps\)') { throw $stats }
                $frames = [int]$Matches[1]
                $seconds = [double]$Matches[2]
                $fps = [double]$Matches[3]
                $hashes = & ffmpeg -v error -i "$base.mp4" -map '0:v:0' -f framemd5 -
                if ($LASTEXITCODE -ne 0) { throw "FFmpeg no pudo leer $base.mp4" }
                $framesDecoded = @($hashes | Where-Object { $_ -notmatch '^#' })
                if ($frames -ne $case.Frames -or $framesDecoded.Count -ne $frames) {
                    throw "Recuento inesperado en $base.mp4"
                }
                if ($null -eq $ref) { $ref = $framesDecoded }
                for ($i = 0; $i -lt $frames; $i++) {
                    if ($ref[$i] -ne $framesDecoded[$i]) { throw "Diferencia en $base.mp4, cuadro $i" }
                }
                [pscustomobject]@{
                    Scene=$name; Run=$run; Buffers=$depth; Frames=$frames
                    RenderSec=$seconds; RenderFps=$fps; WallSec=[math]::Round($timer.Elapsed.TotalSeconds,3)
                }
            }
        }
    }
    $csvOptions = @{}
    if ($PSVersionTable.PSVersion.Major -lt 6) { $csvOptions['NoTypeInformation'] = $true }
    $rows | Export-Csv @csvOptions -Encoding utf8 -LiteralPath (Join-Path $dir 'results.csv')
    $rows | Format-Table -AutoSize
} finally {
    $env:XRUST3D_READBACKS = $oldDepth
    $env:XRUST3D_DATOS = $oldProfile
}
