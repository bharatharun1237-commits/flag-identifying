# Flag Identifier

A React/Vite frontend with a FastAPI service that uses OpenAI CLIP (`openai/clip-vit-base-patch32`) to compare an uploaded image with descriptions of 195 national flags. The pretrained model is loaded once when the backend starts and reused for predictions. No mock prediction path is included.

CLIP is a general-purpose image/text model, not a flag-specific classifier. Its scores are softmax-normalized across these 195 candidate labels and are shown as model-relative scores, not calibrated probabilities. Similar flag designs and non-flag imagery may be misidentified.

## Project layout

```text
frontend/    React + Vite application
backend/     FastAPI API and CLIP inference
README.md
.gitignore
```

## Requirements

- Python 3.10 or later
- Node.js 20 or later and npm
- Internet access for the first model download (the CLIP weights are several hundred MB)
- A CUDA-capable PyTorch installation is optional; CPU inference works but is slower

## Run locally

### Backend

From the project root, create and activate a virtual environment, then install the backend packages:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend/requirements.txt
Copy-Item backend/.env.example backend/.env
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

The first startup downloads the model from Hugging Face and loads it into memory. Check `http://127.0.0.1:8000/health`; prediction becomes available when `model.status` is `ready`. To use a different model cache or model ID, set `CLIP_MODEL_ID`. Set `CORS_ORIGINS` to a comma-separated list of trusted frontend origins in production.

For GPU acceleration, install the PyTorch build matching the host's CUDA version using the official PyTorch installation selector before installing the remaining requirements.

### Frontend

In a second terminal:

```powershell
cd frontend
Copy-Item .env.example .env
npm install
npm run dev
```

Open the URL Vite prints (normally `http://localhost:5173`). Set `VITE_API_URL` in `frontend/.env` to the reachable backend origin when deploying or using a different port. Vite reads this value at build time.

### Production build

```powershell
cd frontend
npm run build
```

Serve `frontend/dist` from a static host and run the FastAPI app as an ASGI service. Configure `VITE_API_URL` before building, allow that origin in backend `CORS_ORIGINS`, and use HTTPS for both services in production. Keep the model cache persisted between backend restarts if the deployment platform supports persistent storage.

## API

- `GET /health` reports API status, model load status/details, and country candidate count.
- `POST /predict` accepts multipart form data with a `file` field (JPG/JPEG, PNG, or WEBP; maximum 10 MB). A successful response contains `country`, the top five `predictions`, the model ID, and a note explaining score interpretation.

The backend validates the decoded image format, corrects EXIF orientation, enforces an image pixel limit, and reports model or prediction failures with HTTP error responses.
