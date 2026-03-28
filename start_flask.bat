@echo off
echo Starting Flask Backend Server...
echo Navigate to: multimodal-fake-news-detection/deployment
cd /d "multimodal-fake-news-detection\deployment"
echo.
echo Installing requirements if needed...
pip install -r ..\requirements.txt
echo.
echo Starting Flask app on http://localhost:5000
echo Press Ctrl+C to stop
echo.
python flask_app.py
pause

