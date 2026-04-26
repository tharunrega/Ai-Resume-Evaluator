# System Design — AI Resume Shortlisting & Interview Assistant

## 1. High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Streamlit / API Layer                     │
│  (Input: JD Text + Resume PDFs)   (Output: Evaluation JSON)     │
└────────────────────────────┬────────────────────────────────────┘
                             │
                    EvaluationPipeline
                             │
          ┌──────────────────┼──────────────────┐
          │                  │                  │
          ▼                  ▼                  ▼
    ┌──────────┐      ┌──────────────┐   ┌──────────────────┐
    │ JDParser │      │ ResumeParser │   │VerificationEngine│
    │          │      │              │   │                  │
    │ GPT-4o-  │      │ pdfplumber → │   │ GitHub API v3    │
    │ mini +   │      │ GPT-4o-mini  │   │ LinkedIn HEAD    │
    │ JSON out │      │ → ResumeData │   │ requests         │
    └────┬─────┘      └──────┬───────┘   └────────┬─────────┘
         │                   │                     │
         └─────────┬─────────┘                     │
                   ▼                               │
          ┌──────────────────┐                     │
          │  ScoringEngine   │                     │
          │                  │                     │
          │ ┌──────────────┐ │                     │
          │ │ ExactMatch   │ │                     │
          │ │ (keywords)   │ │                     │
          │ └──────────────┘ │                     │
          │ ┌──────────────┐ │                     │
          │ │ Semantic     │ │                     │
          │ │ Similarity   │ │  sentence-          │
          │ │ (embeddings) │ │  transformers       │
          │ └──────────────┘ │                     │
          │ ┌──────────────┐ │                     │
          │ │ Achievement  │ │  GPT-4o-mini        │
          │ │ Score (LLM)  │ │                     │
          │ └──────────────┘ │                     │
          │ ┌──────────────┐ │                     │
          │ │ Ownership    │ │  GPT-4o-mini        │
          │ │ Score (LLM)  │ │                     │
          │ └──────────────┘ │                     │
          └────────┬─────────┘                     │
                   │                               │
                   ▼                               │
          ┌──────────────────┐                     │
          │  TierClassifier  │◄────────────────────┘
          │  A / B / C       │
          └────────┬─────────┘
                   │
                   ▼
          ┌──────────────────┐
          │ QuestionGenerator│
          │ GPT-4o tailored  │
          │ interviews       │
          └────────┬─────────┘
                   │
                   ▼
          ┌──────────────────┐
          │CandidateEvaluation│
          │ (Pydantic model) │
          └──────────────────┘
```

---

## 2. Component Descriptions

### 2.1 JD Parser
- **Input:** Raw job description text (any format)
- **Output:** `JobDescription` — structured required/preferred skills, responsibilities, experience
- **Method:** GPT-4o-mini with JSON-mode prompt; explicit separation of required vs. preferred skills

### 2.2 Resume Parser
- **Input:** PDF bytes (primary) or plain text (fallback)
- **Output:** `ResumeData` — skills, achievements, ownership signals, contact info
- **Method:**
  - `pdfplumber` for layout-aware PDF extraction (handles columns, tables, headers)
  - GPT-4o-mini with structured JSON extraction prompt
  - Regex fallback for email, phone, GitHub, LinkedIn URL detection when LLM fails
- **Key design:** Extracts `achievements` (quantified: %, $, scale) and `ownership_signals` (strong action verbs) as first-class fields

### 2.3 Scoring Engine (4 Dimensions)

| Dimension | Weight | Method | Explainability |
|-----------|--------|--------|----------------|
| Exact Match | 35% | Keyword token overlap | Lists matched + missing skills |
| Semantic Similarity | 30% | sentence-transformers (`all-MiniLM-L6-v2`) + tech cluster bonus | Shows top matched pairs with similarity score |
| Achievement Score | 20% | GPT-4o-mini analysis | Explains notable achievements and gaps |
| Ownership Score | 15% | GPT-4o-mini verb analysis | Identifies strong vs. weak ownership language |

**Composite:** `score = exact×0.35 + semantic×0.30 + achievement×0.20 + ownership×0.15`

### 2.4 Semantic Similarity — Key Design Decision

The semantic scorer solves the "Kafka ↔ RabbitMQ" problem via two mechanisms:

1. **Embedding similarity:** `all-MiniLM-L6-v2` embeds both JD skills and resume skills into a shared vector space. Functionally similar technologies (streaming platforms, container orchestrators, etc.) cluster together in this space, yielding high cosine similarity even without exact keyword match.

2. **Technology cluster bonus:** An explicit lookup table of technology families (message queues, cloud platforms, databases, etc.) adds a deterministic +0.15 bonus when two skills belong to the same family. This handles cases where embeddings may under-represent very specific terms.

**Example:** AWS Kinesis (resume) vs. Apache Kafka (JD)
- Embedding cosine similarity: ~0.62
- Cluster bonus: +0.15 (both in `streaming` cluster)
- Final: 0.77 → Strong match ✅

### 2.5 Verification Engine

**GitHub (via REST API v3):**
| Check | Threshold | Flag |
|-------|-----------|------|
| Account exists | — | Pass/Fail |
| Account age | < 30 days = suspicious | ⚠️ |
| Public repos | 0 = no portfolio | ⚠️ |
| Recent events (90d) | 0 = inactive | ⚠️ |
| Top languages | Extracted automatically | Info |

**LinkedIn:**
- URL format validation (regex)
- HTTP HEAD reachability check (respects 301/302 redirects)
- Note: Full LinkedIn scraping is blocked by ToS; this verifies the URL is real

**Authenticity flags:** `VERIFIED | PARTIALLY_VERIFIED | SUSPICIOUS | UNVERIFIED`

### 2.6 Tier Classifier

```
Composite Score ≥ 80 → Tier A (Fast-track)
Composite Score 60–79 → Tier B (Technical screen)
Composite Score < 60  → Tier C (Deeper evaluation)
```

Each classification includes a human-readable rationale identifying the weakest dimension and calling it out explicitly.

### 2.7 Question Generator

Uses GPT-4o (higher-capability model intentionally) to generate 5–8 tailored questions:
- **Tier A:** Advanced system design + leadership depth questions
- **Tier B:** Technical validation questions targeting identified skill gaps
- **Tier C:** Fundamental questions to assess baseline competency

Questions are personalised to the specific candidate — they reference actual skills listed, specific gaps, and achievement patterns.

---

## 3. Data Strategy — PDF to Structured JSON

```
Raw PDF
  │
  ▼ pdfplumber (layout-aware extraction)
  │  • Handles multi-column layouts
  │  • Preserves table structure
  │  • Joins hyphenated words across lines
  │
Raw Text
  │
  ▼ GPT-4o-mini (structured extraction)
  │  • Explicit field extraction prompt
  │  • Separates: skills, achievements, ownership signals
  │  • Identifies quantified achievements (%, $, numbers)
  │  • Truncated to 8,000 chars to stay within token budget
  │
ResumeData (Pydantic v2)
  │
  ▼ ScoringEngine + downstream modules
```

**Fallback chain:**
1. LLM-parsed JSON → validated Pydantic model
2. If LLM fails → regex extractor (email, phone, URLs)
3. If regex fails → minimal model with only raw text (scoring still runs on available data)

---

## 4. AI Strategy

### LLM Selection

| Task | Model | Reason |
|------|-------|--------|
| PDF Parsing | `gpt-4o-mini` | Low cost, high accuracy for structured extraction |
| JD Parsing | `gpt-4o-mini` | Fast JSON-mode extraction |
| Achievement Scoring | `gpt-4o-mini` | Nuanced metric recognition at low cost |
| Ownership Scoring | `gpt-4o-mini` | Verb/language analysis |
| Question Generation | `gpt-4o` | Higher reasoning quality for personalised questions |

### Embedding Model

- **`all-MiniLM-L6-v2` (sentence-transformers):** 384-dim embeddings, runs locally (no API cost), 5ms per sentence, excellent for short skill phrases
- Loaded once as a class-level singleton to avoid reload overhead

### Prompt Engineering Principles

1. **Structured output first:** All prompts request JSON with explicit field names; `JsonOutputParser` enforces parsing
2. **Separation of concerns:** Required vs. preferred skills explicitly separated in JD parser
3. **Explainability by design:** Scoring prompts request `explanation`, `gaps`, `notable_achievements` fields — not just a number
4. **Token budget management:** Inputs trimmed to safe limits (8,000 chars for resumes, 6,000 for JDs)

---

## 5. Scalability — Handling 10,000+ Resumes/Day

### Current Bottlenecks

| Bottleneck | Current approach | Scaled approach |
|------------|------------------|-----------------|
| LLM API calls | Sequential, per-resume | Async batch with `asyncio` + LangChain async chains |
| PDF parsing | In-memory | Worker pool (Celery/Ray) |
| Embedding | Single-threaded | GPU batch inference with ONNX-optimised model |
| GitHub API | 60 req/hr (unauth) | GitHub token → 5,000/hr; cache responses in Redis |

### Scaled Architecture

```
Load Balancer
     │
     ├── API Gateway (FastAPI)
     │        │
     │        ▼
     │   Task Queue (Redis + Celery)
     │        │
     │    ┌───┴──────────────┐
     │    │ Worker Pool (N)  │
     │    │  • Parse PDF     │
     │    │  • Score         │
     │    │  • Verify        │
     │    │  • Generate Qs   │
     │    └───┬──────────────┘
     │        │
     │   ┌────▼──────┐  ┌──────────────┐
     │   │PostgreSQL │  │ Redis Cache  │
     │   │(results)  │  │(GitHub data) │
     │   └───────────┘  └──────────────┘
     │
     └── Streamlit / React dashboard (read-only polling)
```

**Estimated throughput with 8-worker Celery pool:**
- Each resume: ~8–12 LLM calls (5–8s each with gpt-4o-mini batch)
- With async: ~0.8s wall clock per resume
- 8 workers × 3,600s/hr ÷ 0.8s = **~36,000 resumes/hour** (well above 10K/day target)

### Caching Strategy

- **JD embeddings:** Cache per JD hash (same JD used for hundreds of resumes)
- **GitHub profiles:** TTL=24hr in Redis (profiles don't change hourly)
- **Sentence-transformer model:** Singleton pattern (loaded once per worker)
- **LLM responses:** Optional prompt-hash cache for identical resumes

### Cost Estimate (10K resumes/day with gpt-4o-mini)

| Call | Tokens (avg) | Cost/call | Daily (10K) |
|------|-------------|-----------|-------------|
| Resume parse | 2,000 | $0.000120 | $1.20 |
| JD parse (cached) | 1,500 | $0.000090 | $0.90 |
| Achievement score | 800 | $0.000048 | $0.48 |
| Ownership score | 600 | $0.000036 | $0.36 |
| Question gen (gpt-4o) | 2,500 | $0.006250 | $62.50 |
| **Total** | | | **~$65/day** |

---

## 6. Tech Stack Summary

| Layer | Technology | Reason |
|-------|-----------|--------|
| Language | Python 3.11+ | Ecosystem maturity, async support |
| LLM SDK | LangChain 0.2 | Prompt templates, output parsers, chain abstraction |
| LLM | OpenAI GPT-4o / GPT-4o-mini | Best structured output, cost-efficient mini variant |
| Embeddings | sentence-transformers | Local, fast, no API cost |
| PDF Parsing | pdfplumber | Layout-aware, better than PyPDF2 for columns |
| Data Models | Pydantic v2 | Type safety, JSON serialization, validation |
| UI | Streamlit | Rapid ML app development |
| Verification | GitHub REST API v3 | Official, unauthenticated access available |
| Config | python-dotenv | Secure env var management |
| Async (scale) | FastAPI + Celery + Redis | Production message queue + async workers |
