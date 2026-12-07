# Careflow — Hospital Intake & Review Demo

Careflow is a local development demo for collecting a patient intake and helping a clinician review the submitted text. The patient flow accepts typed complaints, optional speech transcription in Hindi/English/Hinglish, and optional image/PDF documents. The clinician dashboard supports search, filtering, clinician-assigned priority, AI text review, and summaries.

> **Development demo only.** Do not enter real patient information. This app has no authentication, has not been clinically validated, and is not for diagnosis, triage, or production use. AI output can be wrong and requires clinician review.

## Screens

- **Patient intake** — `/` — guided intake form with speech and document review steps.
- **Clinician workspace** — `/doctor` — records, review status, filters, and summaries.
- **Health check** — `/health` — reports the local app/database connection status.

## Requirements

- Python 3.10 or later
- Tesseract OCR installed locally for image/PDF OCR
- A Groq API key for speech transcription and AI text features

## Run locally

1. Create and activate a virtual environment.

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install Python packages.

   ```powershell
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and add your Groq API key. Set `TESSERACT_CMD` if Tesseract is not installed at the Windows default path.

4. Start the Flask development server.

   ```powershell
   python app.py
   ```

   Open the local address printed by Flask, then use **Clinician dashboard** to open `/doctor`.

The app initializes and migrates the SQLite database (`hospital.db`) in the project directory. Keep fictional data in local development only.

## Configuration

| Variable | Purpose |
| --- | --- |
| `GROQ_API_KEY` | Enables speech transcription and AI text features. |
| `TESSERACT_CMD` | Optional path to the Tesseract executable; defaults to `C:\Program Files\Tesseract-OCR\tesseract.exe`. |

Audio is sent to Groq for processing and is not stored by this application. Submitted intake text and extracted document text are stored in the local SQLite database. Configure and review any external service before using it.

## Project structure

```text
app.py          Flask routes, SQLite persistence, OCR and AI integrations
index.html      Patient intake experience
doctor.html     Clinician dashboard
requirements.txt
.env.example    Local configuration template
```

## Notes

- OCR output and speech transcripts are editable and should be checked before submission.
- AI review identifies text indicators only. It does not determine clinical urgency or assign priority.
- The dashboard's priority field is clinician assigned.
- The built-in SQLite database and development server are intended for local demonstration, not deployment.
