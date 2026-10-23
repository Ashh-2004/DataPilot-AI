# DataPilot AI - Local Development Launcher
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "   Starting DataPilot AI Platform        " -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan

# Configure Ollama environment: enable NVIDIA GPU (CUDA) while bypassing Intel iGPU Vulkan
Remove-Item env:OLLAMA_LLM_LIBRARY -ErrorAction SilentlyContinue
$env:OLLAMA_VULKAN = "0"
$env:GGML_VK_VISIBLE_DEVICES = "-1"

# 1. Check Virtual Environment
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Error: .venv not found. Please create and install dependencies first." -ForegroundColor Red
    exit 1
}

# 2. Check and start Ollama if not running
$ollamaRunning = $false
try {
    $check = Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -Method Get -TimeoutSec 5 -ErrorAction Stop
    $ollamaRunning = $true
} catch {
    $ollamaRunning = $false
}

if (-not $ollamaRunning) {
    Write-Host "[INFO] Starting Ollama server in background (CPU mode with Vulkan disabled)..." -ForegroundColor Yellow
    $ollamaExe = (Get-Command ollama.exe -ErrorAction SilentlyContinue).Source
    if (-not $ollamaExe -and (Test-Path "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe")) {
        $ollamaExe = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
    }
    if ($ollamaExe) {
        Start-Process $ollamaExe -ArgumentList "serve" -WindowStyle Hidden
    } else {
        Start-Process "ollama" -ArgumentList "serve" -WindowStyle Hidden -ErrorAction SilentlyContinue
    }
    
    # Wait up to 10 seconds for Ollama to become ready
    for ($i = 0; $i -lt 10; $i++) {
        Start-Sleep -Seconds 1
        try {
            $check = Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -Method Get -TimeoutSec 2 -ErrorAction Stop
            $ollamaRunning = $true
            break
        } catch { }
    }
}

if ($ollamaRunning) {
    $models = ($check.models | ForEach-Object { $_.name }) -join ", "
    Write-Host "[OK] Ollama is active with models: $models" -ForegroundColor Green
} else {
    Write-Host "[WARN] Ollama could not be started automatically. You can start it manually with 'ollama serve'." -ForegroundColor Yellow
}

# 3. Clean up any existing instances on port 8000 (API) and 8501 (Streamlit)
foreach ($port in @(8000, 8501)) {
    $existing = Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique
    foreach ($pidToKill in $existing) {
        if ($pidToKill -gt 0) {
            Write-Host "[INFO] Stopping previous process on port $port (PID: $pidToKill)..." -ForegroundColor Yellow
            Stop-Process -Id $pidToKill -Force -ErrorAction SilentlyContinue
        }
    }
}

# 4. Start Backend API in a separate terminal process
Write-Host "[INFO] Starting FastAPI Backend on http://localhost:8000..." -ForegroundColor Cyan
$pythonExe = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
Start-Process powershell -WorkingDirectory $PSScriptRoot -ArgumentList "-NoExit", "-Command", "Write-Host 'DataPilot API Server (Port 8000)' -ForegroundColor Cyan; & '$pythonExe' main.py"

Start-Sleep -Seconds 3

# 5. Start Streamlit Frontend in this terminal
Write-Host "[INFO] Starting Streamlit UI on http://localhost:8501..." -ForegroundColor Cyan
$streamlitExe = Join-Path $PSScriptRoot ".venv\Scripts\streamlit.exe"
& $streamlitExe run app.py
