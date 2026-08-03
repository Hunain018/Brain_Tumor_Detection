# 🧠 Brain Tumor Detection — YOLOv11

Full-stack app for detecting brain tumors (**Astrocytoma**, **Glioblastoma**) in MRI
scans, using a YOLOv11 (`yolo11n`) model fine-tuned on the Brain Tumor Detection dataset.

- **Model**: YOLOv11n fine-tuned for 100 epochs — mAP50 ≈ 0.90, mAP50-95 ≈ 0.53
- **Backend**: FastAPI (serves the model, exposes `/predict`)
- **Frontend**: Streamlit + custom HTML/CSS
- **Deployment**: Docker-ready, works on Render/Railway (backend) + Streamlit
  Community Cloud / Hugging Face Spaces (frontend), or a single VM with
  `docker compose`.

```
brain-tumor-detection/
├── backend/
│   ├── main.py            # FastAPI app
│   ├── requirements.txt
│   ├── Dockerfile
│   └── weights/
│       └── best.pt        # <-- put your trained weights here
├── frontend/
│   ├── app.py              # Streamlit app (custom CSS/HTML)
│   ├── style.css
│   ├── requirements.txt
│   └── Dockerfile
├── notebook/
│   └── brain_tumor_YOLO11.ipynb
├── docker-compose.yml
└── README.md
```

## 1. Add your trained weights

Copy the `best.pt` file produced by training
(`/content/runs/detect/Brain_runs/exp1/weights/best.pt` in your Colab
notebook) into:

```
backend/weights/best.pt
```

## 2. Run locally

### Option A — Docker Compose (recommended)

```bash
docker compose up --build
```

- Backend: http://localhost:8000/docs
- Frontend: http://localhost:8501

### Option B — Manually, in two terminals

```bash
# Terminal 1 — backend
cd backend
python -m venv venv && source venv/bin/activate     # optional
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

# Terminal 2 — frontend
cd frontend
pip install -r requirements.txt
export BACKEND_URL=http://localhost:8000
streamlit run app.py
```

## 3. API reference

| Method | Endpoint   | Description                                   |
|--------|-----------|------------------------------------------------|
| GET    | `/health`  | Model load status + class names               |
| POST   | `/predict` | Upload an image (`file`), get detections back |

`POST /predict` — multipart form, field `file`; optional query param `conf`
(default 0.5). Response:

```json
{
  "success": true,
  "num_detections": 1,
  "detections": [
    {"class_id": 1, "class_name": "Glioblastoma", "confidence": 0.91, "box": [x1, y1, x2, y2]}
  ],
  "annotated_image_base64": "iVBORw0KGgoAAAANSUhEUgAA...",
  "image_width": 640,
  "image_height": 640
}
```

## 4. Deploying live

### Backend (FastAPI) — Render.com (free tier works)
1. Push this repo to GitHub (make sure `backend/weights/best.pt` is included —
   remove the `.pt` line from `.gitignore` if you want it in git, or use
   Git LFS since the file is a few MB).
2. On Render: **New → Web Service** → connect the repo → root directory
   `backend` → Environment: Docker (it will pick up `backend/Dockerfile`).
3. Note the deployed URL, e.g. `https://brain-tumor-api.onrender.com`.

*(Railway, Fly.io, or a VM with `docker run` work the same way.)*

### Frontend (Streamlit) — Streamlit Community Cloud
1. On https://share.streamlit.io: **New app** → select the repo → main file
   path `frontend/app.py`.
2. In the app's **Settings → Secrets**, add:
   ```
   BACKEND_URL = "https://brain-tumor-api.onrender.com"
   ```
   and set the same value as an environment variable, or edit `app.py`'s
   default if you prefer not to use secrets.
3. Deploy — you'll get a `https://<app-name>.streamlit.app` link.

### Alternative: single VM (e.g. AWS/GCP/DigitalOcean droplet)
```bash
git clone <your-repo-url>
cd brain-tumor-detection
# add backend/weights/best.pt
docker compose up --build -d
```
Then point a domain / reverse proxy (nginx, Caddy) at ports 8000 and 8501.

## 5. Submission checklist

- [ ] `backend/weights/best.pt` added and backend tested (`/health` shows
      `model_loaded: true`)
- [ ] Backend deployed, `/docs` reachable publicly
- [ ] Frontend deployed, `BACKEND_URL` pointing at the live backend
- [ ] GitHub repo pushed (public or shared with reviewers)
- [ ] Submit: GitHub repo link + live frontend link (+ live backend link)

## Notes

- Model classes: `{0: 'Astrocytoma', 1: 'Glioblastoma'}`.
- This is a research/educational demo, not a medical diagnostic device.
- `best.onnx` (exported in the notebook) isn't required by this app — the
  backend loads `best.pt` directly via `ultralytics.YOLO`. If you'd rather
  deploy the ONNX model for lighter/faster CPU inference, swap the loading
  code in `backend/main.py` to use `onnxruntime` and adjust
  `MODEL_WEIGHTS_PATH` accordingly.
