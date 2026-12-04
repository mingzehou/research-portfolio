@echo off
cd /d "%~dp0"
if not exist "apps\web\dist\index.html" (
  echo Frontend is not built. Run: npm ci ^&^& npm run build
  pause
  exit /b 1
)
python -m services.api.app
