# AI Interview Mocker

FastAPI backend for mock interview questions, answer evaluation, and interview feedback.

Set `GROQ_API_KEY` for LLM-powered responses. Without it, the service uses local fallback logic.

## Run Locally

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8004
```

API docs: `http://localhost:8004/docs`
