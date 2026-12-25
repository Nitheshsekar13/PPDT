# PP&DT Analysis

Post-session PP&DT upload and review tool built with **Streamlit** (`streamlit_app.py`) and **Google Gemini** (`google-genai`).

Uploads:
1. Original PP&DT picture (`JPG` or `PNG`)
2. Handwritten character details and story (`JPG`, `PNG`, or `PDF`)
3. Previously recorded narration video (`MP4` or `WebM`)

Includes a downloadable PDF report (`ppdt_analysis_report.pdf`) covering all 8 review sections. No database, login, Docker, background workers, or persistent history — uploaded files are processed in a temporary directory that is automatically deleted after processing or failure.

## Required Tools

- **Python** 3.12+ (3.13 supported)
- **FFmpeg** (including `ffprobe`) on `PATH` for audio extraction and sampled video frames (installed automatically via `packages.txt` on Streamlit Community Cloud)

## Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Environment Variables / Secrets

### Local
Copy `.env.example` to `.env` in the project root and set:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

Never commit `.env`.

### Streamlit Community Cloud
Add `GEMINI_API_KEY` (and optional `GEMINI_MODEL`) in **App Settings → Secrets**:

```toml
GEMINI_API_KEY = "your_gemini_api_key_here"
GEMINI_MODEL = "gemini-3.5-flash-lite"
```

## Run Locally

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Open `http://localhost:8501`.

## Known Limitations

- Real AI analysis requires a valid `GEMINI_API_KEY` and FFmpeg installed.
- Visual observations come strictly from a few sampled still frames and cannot establish continuous movement or infer personality, confidence, honesty, nervousness, or SSB suitability.
- Outputs are provisional review aids only — no arbitrary scores or official selection results.
