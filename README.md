# AI Resume Shortlisting & Interview Assistant

> **Assignment 5 — JanoHealth AI Track**
> 
> A fully implemented AI system that automates candidate evaluation by comparing resumes against Job Descriptions, verifying public claims (GitHub/LinkedIn), and generating tailored interview paths.

---

## What's Implemented

All three implementation options are covered:

| Option | Module | Description |
|--------|--------|-------------|
| **A** | `src/scoring_engine.py` | 4-dimensional scoring: Exact Match, Semantic Similarity, Achievement, Ownership |
| **B** | `src/verification_engine.py` | GitHub profile verification + LinkedIn URL check |
| **C** | `src/question_generator.py` | Tier classification + GPT-4o personalised interview questions |

Plus:
- `src/resume_parser.py` — PDF → structured JSON via pdfplumber + GPT-4o-mini
- `src/jd_parser.py` — JD text → structured schema
- `src/pipeline.py` — End-to-end orchestrator
- `app.py` — Streamlit UI with dark glassmorphism theme
- `System_Design.md` — Full architecture, scalability, and AI strategy documentation

---

## Project Structure

```
ai_resume_evaluator/
├── app.py                    # Streamlit UI
├── requirements.txt          # All dependencies
├── .env                      # API keys (not committed)
├── System_Design.md          # Full architecture document
├── src/
│   ├── __init__.py
│   ├── models.py             # Pydantic v2 data models
│   ├── resume_parser.py      # PDF → ResumeData (pdfplumber + GPT-4o-mini)
│   ├── jd_parser.py          # JD text → JobDescription
│   ├── scoring_engine.py     # 4-dimensional scoring engine
│   ├── verification_engine.py # GitHub + LinkedIn verification
│   ├── question_generator.py # Tier classifier + interview question generator
│   └── pipeline.py           # End-to-end orchestrator
└── sample_data/              # Place sample PDFs here for testing
```

---

## Quick Start

### 1. Set Up Environment

```bash
# Clone the repo
git clone <your-repo-url>
cd ai_resume_evaluator

# Create and activate virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure API Keys

Edit `.env`:

```env
OPENAI_API_KEY=sk-your-key-here
GITHUB_TOKEN=ghp_your-token-here    # Optional but recommended
```

Or enter them directly in the Streamlit sidebar.

### 3. Run the App

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### 4. Try the Demo Mode

If you don't have a resume PDF handy:
1. Check ✅ **"Use demo resume & JD"** in the UI
2. Click **Evaluate Candidates**
3. The system will run a full evaluation on a pre-built Backend Engineer demo candidate

---

## How It Works

### Scoring Engine (Option A)

Four dimensions, each with explicit explanations:

```
Composite = Exact Match × 0.35
          + Semantic Similarity × 0.30
          + Achievement Score × 0.20
          + Ownership Score × 0.15
```

**Semantic Similarity — The Key Feature:**

The system recognises that a developer with **AWS Kinesis** experience is a strong fit for a **Kafka** role:

1. `all-MiniLM-L6-v2` embeds both terms into the same vector space — streaming platforms cluster together
2. A **Tech Cluster** table provides a deterministic +0.15 bonus for same-family technologies

So `Kafka ↔ AWS Kinesis` gets similarity ~0.77 → Strong match, even without exact keyword match.

### Verification Engine (Option B)

GitHub checks:
- Account age, repo count, recent activity (90-day event window), top languages
- **Authenticity flag:** `VERIFIED | PARTIALLY_VERIFIED | SUSPICIOUS | UNVERIFIED`

LinkedIn checks:
- URL format validation + HEAD request reachability

### Tier & Question Generator (Option C)

| Tier | Threshold | Action |
|------|-----------|--------|
| A | ≥ 80 | Fast-track to final interview |
| B | 60–79 | Technical screen required |
| C | < 60 | Deeper evaluation / take-home |

GPT-4o generates 5–8 personalised questions based on the candidate's specific:
- Skill gaps vs. JD requirements
- Achievement patterns
- Ownership language
- Tier classification

---

## Using the API Directly (Without UI)

```python
from src.pipeline import EvaluationPipeline

pipeline = EvaluationPipeline(
    llm_model="gpt-4o-mini",
    question_model="gpt-4o",
    run_verification=True,
    generate_questions=True,
)

# From PDF bytes
with open("resume.pdf", "rb") as f:
    result = pipeline.run(
        jd_text="Senior Backend Engineer...",
        resume_pdf_bytes=f.read(),
    )

print(f"Candidate: {result.candidate_name}")
print(f"Tier: {result.tier}")
print(f"Composite Score: {result.scores.composite_score}")
print(f"Exact Match: {result.scores.exact_match.score} — {result.scores.exact_match.explanation}")

for q in result.interview_questions:
    print(f"\n[{q.difficulty}] {q.question}")
```

---

## Design Decisions

### Why `gpt-4o-mini` for scoring and `gpt-4o` for questions?

- Parsing + scoring are structured extraction tasks → `gpt-4o-mini` is accurate and 10× cheaper
- Question generation requires creative reasoning about a candidate's unique profile → `gpt-4o` produces significantly better, more personalised questions

### Why `pdfplumber` over `PyPDF2`?

`pdfplumber` is layout-aware — it handles multi-column resumes, tables, and header/footer text correctly. `PyPDF2` frequently mangles skill lists and work history when columns are used.

### Why in-memory state for this implementation?

The assignment focuses on AI logic depth. Adding PostgreSQL would obscure the core implementation. The `EvaluationPipeline.run()` method returns a complete `CandidateEvaluation` Pydantic model that can trivially be `.model_dump()`'d to JSON for persistence.

### Explainability is a first-class concern

Every score comes with:
- An `explanation` string (human-readable rationale)
- `matched_items` (specific skills/phrases that drove the score)
- Gap analysis (what's missing)

This means reviewers understand **why** a candidate scored 72/100, not just that they did.

---

## Scalability Notes

See `System_Design.md` for the full architecture. In brief:
- **10K resumes/day target:** Achievable with 8-worker Celery pool + Redis task queue (~36K/hr theoretical throughput)
- **Cost estimate:** ~$65/day at 10K resumes with gpt-4o for questions, gpt-4o-mini for everything else
- **Caching:** JD embeddings cached per hash; GitHub profiles cached 24hr in Redis
- **Async:** LangChain supports async chains; `pipeline.run()` can be converted to `async def` with minimal changes

---

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENAI_API_KEY` | ✅ Yes | OpenAI API key (`sk-...`) |
| `GITHUB_TOKEN` | ⚡ Recommended | Raises GitHub API rate limit from 60/hr to 5,000/hr |
