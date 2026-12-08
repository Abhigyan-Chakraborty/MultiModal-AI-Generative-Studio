$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting Generative Studio services from $Root" -ForegroundColor Cyan

# Ensure .env exists
if (-not (Test-Path "$Root\.env") -and (Test-Path "$Root\.env.example")) {
    Copy-Item "$Root\.env.example" "$Root\.env"
    Write-Host "Created .env from .env.example" -ForegroundColor Yellow
}

# Start Python AI Worker
$VenvPython = "$Root\ai-worker\.venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Error "Python virtual environment not found at $VenvPython. Run setup first."
    exit 1
}

Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\ai-worker'; & '$VenvPython' -m uvicorn main:app --host 127.0.0.1 --port 8000" -WindowStyle Normal
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\server'; npm run dev" -WindowStyle Normal
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\frontend'; npm run dev" -WindowStyle Normal

Write-Host "Launched AI Worker (:8000), Express BFF (:3001), and Frontend (:5173)." -ForegroundColor Green
Write-Host "Make sure Ollama is running: ollama serve (with llama3.2 pulled)." -ForegroundColor Gray
