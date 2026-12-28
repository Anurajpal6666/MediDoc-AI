# Starts Jupyter Server inside WSL Ubuntu using ~/ml-env (PyTorch + CUDA GPU)
# Run this from PowerShell: .\start_gpu_jupyter.ps1

$Port = 8888
$Token = "medidoc"
$ProjectWslPath = "/mnt/c/Users/anura/OneDrive/Desktop/MediDoc-AI"

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  MediDoc-AI — WSL CUDA GPU Jupyter Server" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "Browser URL (JupyterLab):" -ForegroundColor Green
Write-Host "  http://127.0.0.1:$Port/lab?token=$Token" -ForegroundColor Yellow
Write-Host ""
Write-Host "VS Code / IDE (.ipynb -> Select Kernel -> Existing Jupyter Server):" -ForegroundColor Green
Write-Host "  http://127.0.0.1:$Port/?token=$Token" -ForegroundColor Yellow
Write-Host "  Then choose kernel: Python (PyTorch CUDA)" -ForegroundColor Yellow
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "Press Ctrl+C to stop the server." -ForegroundColor DarkGray
Write-Host ""

wsl -d Ubuntu -- bash -lc "cd '$ProjectWslPath' && ~/ml-env/bin/jupyter lab --no-browser --ip=127.0.0.1 --port=$Port --IdentityProvider.token='$Token' --ServerApp.allow_origin='*'"
