@echo off
setlocal
cd /d "%~dp0"

if not exist "node_modules" (
  echo Installing dependencies...
  call pnpm install
  if errorlevel 1 (
    pause
    exit /b %errorlevel%
  )
)

call pnpm tauri dev
if errorlevel 1 (
  pause
  exit /b %errorlevel%
)
