$VenvPython = ".\venv\Scripts\python.exe"
if (Test-Path $VenvPython) {
    Write-Host "Running main.py using the virtual environment..." -ForegroundColor Cyan
    & $VenvPython main.py
} else {
    Write-Host "Virtual environment not found! Please ensure 'venv' exists." -ForegroundColor Red
}
