param(
    [ValidateSet("chat","server","bench")]
    [string]$Mode = "chat",
    [string]$Prompt = "",
    [string]$Model = "",
    [string]$Excp = "",
    [int]$Port = 8080,
    [string]$LlamaBin = "d:\proyectos\rush\llama.cpp\build\bin"
)

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Model) {
    $found = Get-ChildItem (Join-Path $RootDir "models") -Recurse -Filter "*.gguf" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($found) { $Model = $found.FullName }
}
if (-not $Model -or -not (Test-Path $Model)) {
    Write-Error "No GGUF model found in $RootDir\models (or pass -Model <path>)."
    exit 1
}

$os = Get-CimInstance Win32_OperatingSystem
$ramGB = [int][math]::Round($os.TotalVisibleMemorySize / 1MB)
$cores = [Environment]::ProcessorCount
$threads = [math]::Max(2, [math]::Min(12, $cores - 1))

if ($ramGB -le 10) {
    $cacheCap = 32; $ctx = 1024
} elseif ($ramGB -le 24) {
    $cacheCap = 80; $ctx = 4096
} else {
    $cacheCap = 112; $ctx = 8192
}

$env:EXACTOR_MODE = "prefetch"
$env:EXACTOR_PREFETCH_DIR = Join-Path $RootDir "sidecars\qwen3-30b-a3b"
$env:EXACTOR_CACHE_CAP = "$cacheCap"
$env:EXACTOR_PREFETCH_BUDGET = "4"
$env:EXACTOR_PREFETCH_STATS = "1"

if (-not $Excp) {
    $defExcp = Join-Path $RootDir "models\qwen3_circuits.excp"
    if (Test-Path $defExcp) { $Excp = $defExcp }
}
if ($Excp -and (Test-Path $Excp)) {
    $env:EXACTOR_CIRCUIT_FILE = $Excp
}

Write-Host "=== ExactorMoE Runtime (Windows) ==="
Write-Host "  RAM detected : $ramGB GB -> cache_cap=$cacheCap/128, ctx=$ctx, threads=$threads"
Write-Host "  Model        : $Model"
Write-Host "  Sidecars     : $($env:EXACTOR_PREFETCH_DIR)"
Write-Host "  Circuit EXCP : $($env:EXACTOR_CIRCUIT_FILE)"

switch ($Mode) {
    "chat" {
        $exe = Join-Path $LlamaBin "llama-completion.exe"
        if ($Prompt) {
            & $exe -m $Model -p $Prompt -no-cnv -c $ctx -t $threads -n 256 --temp 0.6
        } else {
            & $exe -m $Model -c $ctx -t $threads
        }
    }
    "server" {
        $exe = Join-Path $LlamaBin "llama-server.exe"
        & $exe -m $Model -c $ctx -t $threads --host 0.0.0.0 --port $Port
    }
    "bench" {
        $exe = Join-Path $LlamaBin "llama-perplexity.exe"
        $txt = if ($Prompt) { $Prompt } else { Join-Path $RootDir "python\README.md" }
        & $exe -m $Model -f $txt -c 512 --chunks 2 -t $threads
    }
}
