@echo off
echo Starting Multimodal Fake News Detection - Full Stack
echo.
echo [1/2] Starting Flask Backend...
start "Flask Backend" cmd /k "start_flask.bat"
echo.
echo [2/2] Starting React Frontend...
cd /d "my-react-app"
echo Installing dependencies if needed...
npm install
echo.
echo Starting Vite dev server on http://localhost:5173
echo Flask backend will be available at http://localhost:5000 ^(proxied^)
echo.
npm run dev
pause

