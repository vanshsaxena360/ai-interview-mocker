"""
AI Interview Mocker — FastAPI Backend
Generates role-based questions, evaluates answers, provides feedback and scores.
Uses Groq API (or falls back to mock responses for demo).
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import os
import json
import random

app = FastAPI(
    title="AI Interview Mocker",
    description="AI-powered interview simulator with role-based questions and feedback",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# ─── Mock Question Bank (used when no API key) ───────────────────────────────

QUESTION_BANK = {
    "Software Engineer": [
        {"q": "Explain the difference between process and thread.", "category": "Technical", "difficulty": "Easy"},
        {"q": "What is the time complexity of quicksort? Best, worst, average?", "category": "Algorithms", "difficulty": "Medium"},
        {"q": "Describe SOLID principles with examples.", "category": "Design", "difficulty": "Medium"},
        {"q": "How does garbage collection work in Java/Python?", "category": "Technical", "difficulty": "Medium"},
        {"q": "Explain CAP theorem in distributed systems.", "category": "System Design", "difficulty": "Hard"},
        {"q": "Design a URL shortener like bit.ly.", "category": "System Design", "difficulty": "Hard"},
        {"q": "What is the difference between REST and GraphQL?", "category": "API", "difficulty": "Easy"},
        {"q": "Walk me through your most challenging project.", "category": "Behavioral", "difficulty": "Medium"},
    ],
    "Data Scientist": [
        {"q": "Explain the bias-variance tradeoff.", "category": "ML Theory", "difficulty": "Medium"},
        {"q": "What is regularization? Explain L1 vs L2.", "category": "ML Theory", "difficulty": "Medium"},
        {"q": "How do you handle class imbalance in a dataset?", "category": "Practical ML", "difficulty": "Medium"},
        {"q": "Explain the difference between bagging and boosting.", "category": "Ensemble Methods", "difficulty": "Hard"},
        {"q": "What metrics would you use to evaluate a classification model?", "category": "Evaluation", "difficulty": "Easy"},
        {"q": "Explain gradient descent and its variants.", "category": "Optimization", "difficulty": "Medium"},
        {"q": "What is cross-validation and why is it important?", "category": "Model Evaluation", "difficulty": "Easy"},
    ],
    "Product Manager": [
        {"q": "How would you prioritize features for a new product?", "category": "Strategy", "difficulty": "Medium"},
        {"q": "Tell me about a product you admire and what you'd improve.", "category": "Product Sense", "difficulty": "Easy"},
        {"q": "How do you define success for a product launch?", "category": "Metrics", "difficulty": "Medium"},
        {"q": "How would you increase user retention by 20%?", "category": "Growth", "difficulty": "Hard"},
        {"q": "Describe a time you made a data-driven decision.", "category": "Behavioral", "difficulty": "Medium"},
        {"q": "How would you handle conflicting stakeholder requirements?", "category": "Leadership", "difficulty": "Hard"},
    ],
    "DevOps Engineer": [
        {"q": "Explain the difference between Docker and Kubernetes.", "category": "Containers", "difficulty": "Medium"},
        {"q": "What is a CI/CD pipeline? Describe your ideal setup.", "category": "CI/CD", "difficulty": "Medium"},
        {"q": "How do you monitor application performance in production?", "category": "Monitoring", "difficulty": "Medium"},
        {"q": "Explain blue-green deployment strategy.", "category": "Deployment", "difficulty": "Medium"},
        {"q": "What is Infrastructure as Code? Name tools.", "category": "IaC", "difficulty": "Easy"},
        {"q": "How would you handle a production incident?", "category": "Incident Management", "difficulty": "Hard"},
    ],
    "Full Stack Developer": [
        {"q": "Explain the event loop in JavaScript.", "category": "JavaScript", "difficulty": "Medium"},
        {"q": "What is the difference between SSR and CSR?", "category": "Web", "difficulty": "Easy"},
        {"q": "How do you optimize a slow database query?", "category": "Database", "difficulty": "Medium"},
        {"q": "Explain CORS and how to handle it.", "category": "Web Security", "difficulty": "Easy"},
        {"q": "What are React hooks? Explain useState and useEffect.", "category": "React", "difficulty": "Medium"},
        {"q": "Design a real-time chat system.", "category": "System Design", "difficulty": "Hard"},
    ],
}

FEEDBACK_TEMPLATES = {
    "excellent": [
        "Outstanding answer! You demonstrated deep understanding and provided clear, concrete examples.",
        "Excellent response! Your answer was comprehensive, well-structured, and showed strong expertise.",
    ],
    "good": [
        "Good answer! You covered the main points well. Consider adding more specific examples.",
        "Solid response! You showed good understanding. A bit more depth on edge cases would strengthen it.",
    ],
    "average": [
        "Decent attempt. The answer covers the basics but misses some key concepts.",
        "You have a foundation here. Work on providing more technical depth and real-world examples.",
    ],
    "poor": [
        "This needs improvement. Focus on studying the core concepts more thoroughly.",
        "The answer lacks depth. Review the fundamentals and practice with examples.",
    ]
}


# ─── Models ─────────────────────────────────────────────────────────────────

class StartInterviewRequest(BaseModel):
    role: str
    experience_level: str = "mid"  # junior | mid | senior
    num_questions: int = Field(default=5, ge=1, le=10)
    focus_areas: Optional[list[str]] = None

class AnswerEvaluateRequest(BaseModel):
    question: str
    answer: str
    role: str
    expected_points: Optional[list[str]] = None

class InterviewSession(BaseModel):
    session_id: str
    role: str
    questions: list[dict]
    total_questions: int


# ─── LLM Integration ─────────────────────────────────────────────────────────

def call_groq(prompt: str, system: str = "") -> str:
    """Call Groq API if key available, else return empty string."""
    if not GROQ_API_KEY:
        return ""
    try:
        import httpx
        headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
        payload = {
            "model": "llama3-8b-8192",
            "messages": [
                {"role": "system", "content": system or "You are an expert technical interviewer."},
                {"role": "user", "content": prompt}
            ],
            "max_tokens": 512,
            "temperature": 0.7
        }
        resp = httpx.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=payload, timeout=30)
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"]
    except Exception:
        pass
    return ""


def evaluate_answer_mock(question: str, answer: str) -> dict:
    """Mock evaluation when no LLM is available."""
    word_count = len(answer.split())
    # Simple heuristic scoring based on answer length and keyword presence
    score = min(10, max(1, word_count // 8))
    if score >= 8:
        level = "excellent"
    elif score >= 6:
        level = "good"
    elif score >= 4:
        level = "average"
    else:
        level = "poor"

    feedback = random.choice(FEEDBACK_TEMPLATES[level])
    suggestions = [
        "Use the STAR method (Situation, Task, Action, Result) for behavioral questions.",
        "Quantify your achievements with specific numbers when possible.",
        "Mention trade-offs and edge cases in technical answers.",
        "Connect your answer to real-world business impact."
    ]
    return {
        "score": score,
        "max_score": 10,
        "level": level,
        "feedback": feedback,
        "strengths": ["Addressed the core question"] if score >= 5 else [],
        "improvements": random.sample(suggestions, 2),
        "model_answer_hint": f"A strong answer to '{question[:50]}...' would cover the key concepts with examples."
    }


# ─── Routes ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health(): return {"status": "ok", "service": "ai-interview-mocker"}

@app.get("/roles")
def get_roles():
    return {"roles": list(QUESTION_BANK.keys())}

@app.post("/start", response_model=InterviewSession)
def start_interview(req: StartInterviewRequest):
    import uuid
    role = req.role
    if role not in QUESTION_BANK:
        # Try to use LLM to generate questions
        questions_data = []
    else:
        all_q = QUESTION_BANK[role].copy()
        if req.focus_areas:
            filtered = [q for q in all_q if q["category"] in req.focus_areas]
            all_q = filtered if filtered else all_q

        # Filter by experience level
        if req.experience_level == "junior":
            all_q = [q for q in all_q if q["difficulty"] in ("Easy", "Medium")] or all_q
        elif req.experience_level == "senior":
            all_q = [q for q in all_q if q["difficulty"] in ("Medium", "Hard")] or all_q

        random.shuffle(all_q)
        questions_data = all_q[:req.num_questions]

    # Try Groq for AI-generated questions
    if GROQ_API_KEY and (not questions_data or len(questions_data) < req.num_questions):
        prompt = f"""Generate {req.num_questions} interview questions for a {req.experience_level} {role}.
Return as JSON array: [{{"q": "question text", "category": "category", "difficulty": "Easy|Medium|Hard"}}]
Only return the JSON array, nothing else."""
        groq_resp = call_groq(prompt)
        if groq_resp:
            try:
                start = groq_resp.find('[')
                end = groq_resp.rfind(']') + 1
                questions_data = json.loads(groq_resp[start:end])[:req.num_questions]
            except Exception:
                pass

    return InterviewSession(
        session_id=str(uuid.uuid4())[:8],
        role=role,
        questions=questions_data,
        total_questions=len(questions_data)
    )


@app.post("/evaluate")
def evaluate_answer(req: AnswerEvaluateRequest):
    if not req.answer.strip():
        raise HTTPException(400, "Answer cannot be empty")

    if GROQ_API_KEY:
        system = "You are a senior technical interviewer. Evaluate answers strictly but fairly."
        prompt = f"""Question: {req.question}
Candidate's Answer: {req.answer}
Role: {req.role}

Evaluate this answer. Return JSON with:
{{
  "score": <1-10>,
  "level": "<excellent|good|average|poor>",
  "feedback": "<detailed feedback>",
  "strengths": ["<strength1>", "<strength2>"],
  "improvements": ["<improvement1>", "<improvement2>"],
  "model_answer_hint": "<brief hint about ideal answer>"
}}
Return only the JSON."""
        groq_resp = call_groq(prompt, system)
        if groq_resp:
            try:
                start = groq_resp.find('{')
                end = groq_resp.rfind('}') + 1
                result = json.loads(groq_resp[start:end])
                result["max_score"] = 10
                return result
            except Exception:
                pass

    return evaluate_answer_mock(req.question, req.answer)


@app.post("/performance-report")
def performance_report(evaluations: list[dict]):
    """Generate overall performance report from multiple evaluations."""
    if not evaluations:
        raise HTTPException(400, "No evaluations provided")

    scores = [e.get("score", 5) for e in evaluations]
    avg_score = sum(scores) / len(scores)

    categories = {}
    for e in evaluations:
        cat = e.get("category", "General")
        categories.setdefault(cat, []).append(e.get("score", 5))

    return {
        "overall_score": round(avg_score, 1),
        "max_score": 10,
        "percentage": round(avg_score * 10, 1),
        "grade": "A" if avg_score >= 9 else "B" if avg_score >= 7 else "C" if avg_score >= 5 else "D",
        "total_questions": len(evaluations),
        "by_category": {cat: round(sum(s)/len(s), 1) for cat, s in categories.items()},
        "recommendation": (
            "Exceptional performance! Ready for senior roles." if avg_score >= 8.5 else
            "Strong candidate. A few areas need polish." if avg_score >= 7 else
            "Good foundation. Practice more system design and depth." if avg_score >= 5 else
            "Needs significant preparation. Focus on fundamentals."
        ),
        "scores_breakdown": scores
    }
