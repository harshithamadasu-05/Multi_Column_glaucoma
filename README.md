# Multi-Column Glaucoma Detection API

This repository contains a multi-column CNN for glaucoma detection and a simple Flask API to serve predictions.

Usage (local):

1. Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Set the model path and run the API:

```powershell
$env:MODEL_PATH="C:\full\path\to\multi_column_glaucoma_best.h5"
python app.py
```

3. Predict with curl:

```bash
curl -F "image=@/path/to/image.jpg" http://localhost:5000/predict
```

Docker:

```powershell
docker build -t glaucoma-api .
docker run -p 5000:5000 -e MODEL_PATH="/app/multi_column_glaucoma_best.h5" glaucoma-api
```
