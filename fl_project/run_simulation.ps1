# ==========================================
# Run Federated Learning Simulation locally
# ==========================================
Write-Host "Starting Federated Learning Server..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit -Command `"cd c:\Users\Manikanta\OneDrive\Desktop\mini_project\fl_project; python server.py`"" -WindowStyle Normal

Start-Sleep -Seconds 3

Write-Host "Starting Client 0..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit -Command `"cd c:\Users\Manikanta\OneDrive\Desktop\mini_project\fl_project; python client.py --cid=0`"" -WindowStyle Normal

Start-Sleep -Seconds 1

Write-Host "Starting Client 1..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit -Command `"cd c:\Users\Manikanta\OneDrive\Desktop\mini_project\fl_project; python client.py --cid=1`"" -WindowStyle Normal

Start-Sleep -Seconds 1

Write-Host "Starting Client 2..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit -Command `"cd c:\Users\Manikanta\OneDrive\Desktop\mini_project\fl_project; python client.py --cid=2`"" -WindowStyle Normal

Write-Host "Simulation initialized! Switching to generated terminals." -ForegroundColor Green
