# PP&DT Analysis

Minimal post-session PP&DT upload and review tool using React + Vite (`frontend/`) and Python FastAPI (`backend/`).

Uploads:
1. Original PP&DT picture (`JPG` or `PNG`)
2. Handwritten character details and story (`JPG`, `PNG`, or `PDF`)
3. Previously recorded narration video (`MP4` or `WebM`)

No database, login, Docker, background workers, or persistent history. Uploaded files are processed in a temporary directory that is automatically deleted after processing or failure.

## Required Tools

- **Python** 3.12+ (3.13 supported)
- **Node.js** 20+ and `npm`
- **FFmpeg** (including `ffprobe`) on `PATH` for audio extraction and sampled video frames

## Install Dependencies

### Backend
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate
pip install -r backend/requirements.txt
```

### Frontend
```bash
cd frontend
npm install
```

## Environment Variables

Copy `.env.example` to `.env` in the project root and set your credentials:

- `MULTIMODAL_PROVIDER`: `gemini` or `openai`
- `STT_PROVIDER`: `openai` (Whisper segment timestamps) or `gemini`
- `GEMINI_API_KEY` / `OPENAI_API_KEY`: required for the selected providers
- Size/duration limits: `MAX_IMAGE_SIZE_MB`, `MAX_SHEET_SIZE_MB`, `MAX_PDF_PAGES`, `MAX_VIDEO_SIZE_MB`, `MAX_VIDEO_DURATION_SECONDS`, `MAX_SAMPLED_FRAMES`

Never commit `.env`. If credentials are missing, the upload UI still works and explains that analysis requires API configuration (no fake results are returned).

## Start Backend and Frontend

Backend (from project root):
```bash
uvicorn main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

Frontend (second terminal):
```bash
cd frontend
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api` to `http://127.0.0.1:8000`.

## Checks

```bash
pytest -v backend/test_app.py
cd frontend && npm run build
```

## Known Limitations

- Real AI analysis requires valid API keys in `.env` and FFmpeg installed on `PATH`.
- `OpenAI` multimodal adapter accepts JPG/PNG answer sheets directly; use `MULTIMODAL_PROVIDER=gemini` for PDF answer sheets.
- Visual observations come strictly from a few sampled still frames and cannot establish continuous movement or infer personality, confidence, honesty, nervousness, or SSB suitability.
- Outputs are provisional review aids only — no arbitrary scores or official selection results.
- On Windows, if the project folder path contains `&` (e.g. `D:\PP&DT`), `npm` `.cmd` shims may fail; run `node ./node_modules/typescript/bin/tsc --noEmit` and `node ./node_modules/vite/bin/vite.js build` directly or rename the folder.
http://localhost:8501