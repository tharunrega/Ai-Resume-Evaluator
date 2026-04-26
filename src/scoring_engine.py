"""
scoring_engine.py — Option A: Multi-dimensional Resume Scoring Engine

Four scoring dimensions:
  1. Exact Match Score    (35% weight) — literal keyword matching
  2. Semantic Similarity  (30% weight) — sentence-transformers embedding cosine similarity
  3. Achievement Score    (20% weight) — LLM extraction of quantified impact
  4. Ownership Score      (15% weight) — LLM analysis of individual ownership language

Key feature: The SemanticSimilarityScorer recognises that a candidate with
AWS Kinesis experience is a strong fit for a Kafka role, because both are
distributed streaming platforms — even though the exact keyword doesn't match.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from .models import (
    JobDescription,
    ResumeData,
    DimensionScore,
    ScoreBreakdown,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Semantic knowledge graph — technology equivalences
# ---------------------------------------------------------------------------

# These clusters help the embedding model but also serve as an explicit
# "technology family" boost: if resume and JD contain items from the same
# cluster, we add a bonus even if cosine similarity is moderate.
TECH_CLUSTERS: list[set[str]] = [
    # Message queues / streaming
    {"kafka", "rabbitmq", "sqs", "kinesis", "pulsar", "nats", "activemq", "redis streams"},
    # Containers / orchestration
    {"kubernetes", "docker", "helm", "ecs", "openshift", "k8s", "containerd"},
    # Cloud platforms
    {"aws", "gcp", "azure", "google cloud", "amazon web services"},
    # Databases (relational)
    {"postgresql", "postgres", "mysql", "mariadb", "aurora", "rds"},
    # Databases (NoSQL)
    {"mongodb", "dynamodb", "couchdb", "firestore", "cosmosdb"},
    # Search
    {"elasticsearch", "opensearch", "solr", "meilisearch"},
    # CI/CD
    {"jenkins", "github actions", "gitlab ci", "circleci", "travis ci", "tekton"},
    # IaC
    {"terraform", "pulumi", "cloudformation", "cdk", "ansible"},
    # ML frameworks
    {"pytorch", "tensorflow", "keras", "jax", "mxnet"},
    # LLM/AI
    {"openai", "anthropic", "langchain", "llamaindex", "hugging face", "ollama"},
    # API
    {"rest", "graphql", "grpc", "soap", "fastapi", "flask", "django"},
    # Frontend
    {"react", "vue", "angular", "svelte", "nextjs", "nuxtjs"},
    # Monitoring
    {"prometheus", "grafana", "datadog", "newrelic", "cloudwatch", "jaeger"},
]


def _cluster_bonus(skill_a: str, skill_b: str) -> float:
    """Return 0.15 bonus if two skills are in the same technology cluster."""
    a = skill_a.lower()
    b = skill_b.lower()
    for cluster in TECH_CLUSTERS:
        if any(a in c for c in cluster) and any(b in c for c in cluster):
            return 0.15
    return 0.0


# ---------------------------------------------------------------------------
# Sub-scorer 1: Exact Match
# ---------------------------------------------------------------------------

class ExactMatchScorer:
    """
    Literal token-level keyword overlap between resume skills and JD requirements.

    Formula: score = (matched_required / total_required) * 100
    Preferred skills add a small bonus up to 10 points.
    """

    def score(self, resume: ResumeData, jd: JobDescription) -> DimensionScore:
        resume_skills_lower = {s.lower().strip() for s in resume.skills}
        required_lower = {s.lower().strip() for s in jd.required_skills}
        preferred_lower = {s.lower().strip() for s in jd.preferred_skills}

        if not required_lower:
            return DimensionScore(
                score=50.0,
                explanation="No required skills specified in the JD; baseline score applied.",
                matched_items=[],
            )

        matched_required = resume_skills_lower & required_lower
        matched_preferred = resume_skills_lower & preferred_lower

        base_score = (len(matched_required) / len(required_lower)) * 90.0
        preferred_bonus = min(10.0, (len(matched_preferred) / max(len(preferred_lower), 1)) * 10.0)
        final_score = min(100.0, round(base_score + preferred_bonus, 2))

        missing = required_lower - resume_skills_lower
        explanation_parts = [
            f"Matched {len(matched_required)}/{len(required_lower)} required skills.",
        ]
        if matched_preferred:
            explanation_parts.append(f"Also matched {len(matched_preferred)} preferred skills.")
        if missing:
            explanation_parts.append(f"Missing required: {', '.join(sorted(missing)[:5])}{'...' if len(missing) > 5 else ''}.")

        return DimensionScore(
            score=final_score,
            explanation=" ".join(explanation_parts),
            matched_items=sorted(matched_required | matched_preferred),
        )


# ---------------------------------------------------------------------------
# Sub-scorer 2: Semantic Similarity
# ---------------------------------------------------------------------------

class SemanticSimilarityScorer:
    """
    Uses sentence-transformer embeddings to find semantically equivalent skills.

    For each required JD skill, we find the most similar resume skill via
    cosine similarity. A cluster bonus is added when two skills belong to the
    same recognised technology family (e.g., Kafka ↔ RabbitMQ).

    This allows the system to recognise that:
      - AWS Kinesis ↔ Apache Kafka  (both are distributed streaming platforms)
      - PyTorch ↔ TensorFlow        (both are deep-learning frameworks)
      - PostgreSQL ↔ Aurora         (both are relational databases)
    """

    _model: Optional[SentenceTransformer] = None  # class-level singleton

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        if SemanticSimilarityScorer._model is None:
            logger.info("Loading sentence-transformer model: %s", model_name)
            SemanticSimilarityScorer._model = SentenceTransformer(model_name)
        self._model = SemanticSimilarityScorer._model

    def _cosine(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))

    def score(self, resume: ResumeData, jd: JobDescription) -> DimensionScore:
        resume_skills = resume.skills
        required_skills = jd.required_skills

        if not required_skills:
            return DimensionScore(
                score=50.0,
                explanation="No required skills in JD; baseline applied.",
                matched_items=[],
            )
        if not resume_skills:
            return DimensionScore(
                score=0.0,
                explanation="No skills found in resume.",
                matched_items=[],
            )

        # Embed everything in one batch for efficiency
        all_texts = required_skills + resume_skills
        embeddings = self._model.encode(all_texts, normalize_embeddings=True)
        req_embs = embeddings[: len(required_skills)]
        res_embs = embeddings[len(required_skills) :]

        matched_pairs: list[tuple[str, str, float]] = []
        per_skill_scores: list[float] = []

        for i, (req_skill, req_emb) in enumerate(zip(required_skills, req_embs)):
            best_sim = 0.0
            best_res_skill = ""
            for j, (res_skill, res_emb) in enumerate(zip(resume_skills, res_embs)):
                sim = self._cosine(req_emb, res_emb)
                bonus = _cluster_bonus(req_skill, res_skill)
                total = min(1.0, sim + bonus)
                if total > best_sim:
                    best_sim = total
                    best_res_skill = res_skill

            per_skill_scores.append(best_sim)
            if best_sim >= 0.45:  # threshold — below this is likely noise
                matched_pairs.append((req_skill, best_res_skill, round(best_sim, 3)))

        avg_sim = float(np.mean(per_skill_scores)) if per_skill_scores else 0.0
        final_score = round(avg_sim * 100, 2)

        # Build explanation
        top_pairs = sorted(matched_pairs, key=lambda x: -x[2])[:5]
        pair_strings = [f"'{p[0]}' ↔ '{p[1]}' ({p[2]:.2f})" for p in top_pairs]
        explanation = (
            f"Average semantic similarity: {avg_sim:.2%}. "
            f"Top matches: {'; '.join(pair_strings) if pair_strings else 'none above threshold'}."
        )

        return DimensionScore(
            score=final_score,
            explanation=explanation,
            matched_items=[f"{p[0]} ↔ {p[1]}" for p in top_pairs],
        )


# ---------------------------------------------------------------------------
# Sub-scorer 3: Achievement Score
# ---------------------------------------------------------------------------

ACHIEVEMENT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are evaluating a candidate's quantifiable achievements for a {job_title} role.
            
Analyse the achievements and job responsibilities listed below.
Score from 0-100 based on:
- Presence of concrete metrics (%, $, numbers, scale)
- Relevance of achievements to the target role
- Impact level (individual contribution vs team/company level)

Return JSON with exactly these fields:
{{
  "score": <number 0-100>,
  "explanation": "<2-3 sentences explaining the score>",
  "notable_achievements": ["<up to 3 most impressive quantified achievements>"],
  "gaps": "<what's missing or weak in the achievements section>"
}}

Return ONLY JSON.""",
        ),
        (
            "human",
            "Job Title: {job_title}\n\nCandidate Achievements:\n{achievements}\n\nResponsibilities from resume:\n{responsibilities}",
        ),
    ]
)


class AchievementScorer:
    """Uses GPT-4o-mini to evaluate the quality and relevance of candidate achievements."""

    def __init__(self, llm_model: str = "gpt-4o-mini", temperature: float = 0.1):
        self._llm = ChatOpenAI(model=llm_model, temperature=temperature)
        self._chain = ACHIEVEMENT_PROMPT | self._llm | JsonOutputParser()

    def score(self, resume: ResumeData, jd: JobDescription) -> DimensionScore:
        if not resume.achievements and not resume.skills:
            return DimensionScore(
                score=20.0,
                explanation="No quantifiable achievements found in the resume. "
                            "Candidates should highlight measurable impact (e.g., 'Reduced latency by 40%').",
                matched_items=[],
            )

        responsibilities_text = "\n".join(f"- {r}" for r in resume.job_titles[:5])
        achievements_text = "\n".join(f"- {a}" for a in resume.achievements) or "No explicit achievements listed."

        try:
            result = self._chain.invoke(
                {
                    "job_title": jd.title,
                    "achievements": achievements_text[:3000],
                    "responsibilities": responsibilities_text[:1000],
                }
            )
            score_val = float(result.get("score", 30))
            explanation = result.get("explanation", "")
            notable = result.get("notable_achievements", [])
            gaps = result.get("gaps", "")

            full_explanation = explanation
            if gaps:
                full_explanation += f" Gap: {gaps}"

            return DimensionScore(
                score=min(100.0, max(0.0, score_val)),
                explanation=full_explanation,
                matched_items=notable,
            )
        except Exception as exc:
            logger.warning("Achievement scoring LLM call failed: %s", exc)
            # Fallback: heuristic count-based score
            count = len(resume.achievements)
            heuristic_score = min(100.0, count * 12.0)
            return DimensionScore(
                score=heuristic_score,
                explanation=f"Heuristic: found {count} achievement statements. LLM analysis unavailable.",
                matched_items=resume.achievements[:3],
            )


# ---------------------------------------------------------------------------
# Sub-scorer 4: Ownership Score
# ---------------------------------------------------------------------------

OWNERSHIP_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are assessing a candidate's degree of individual ownership and leadership from their resume.

STRONG ownership verbs: led, built, architected, designed, founded, owned, created, launched, scaled,
  spearheaded, established, pioneered, directed, managed, delivered, drove, introduced.

WEAK ownership verbs: assisted, supported, helped, contributed, participated, collaborated,
  involved in, part of team, worked with.

Score 0-100:
  80-100: Consistently led projects, clear individual accountability, strong action verbs
  60-79:  Mix of leadership and support; some quantified ownership
  40-59:  Mostly support/collaboration language, little individual initiative
  0-39:   Passive language, no clear ownership

Return JSON:
{{
  "score": <number 0-100>,
  "explanation": "<2-3 sentences>",
  "strong_signals": ["<up to 3 phrases showing strong ownership>"],
  "weak_signals": ["<up to 2 phrases showing weak ownership>"]
}}

Return ONLY JSON.""",
        ),
        (
            "human",
            "Candidate ownership signals:\n{ownership_signals}\n\nFull resume excerpt:\n{resume_excerpt}",
        ),
    ]
)


class OwnershipScorer:
    """Uses GPT-4o-mini to evaluate ownership language in the resume."""

    def __init__(self, llm_model: str = "gpt-4o-mini", temperature: float = 0.1):
        self._llm = ChatOpenAI(model=llm_model, temperature=temperature)
        self._chain = OWNERSHIP_PROMPT | self._llm | JsonOutputParser()

    def score(self, resume: ResumeData) -> DimensionScore:
        ownership_text = "\n".join(f"- {s}" for s in resume.ownership_signals) or "None identified."
        raw_excerpt = (resume.raw_text or "")[:3000]

        try:
            result = self._chain.invoke(
                {
                    "ownership_signals": ownership_text,
                    "resume_excerpt": raw_excerpt,
                }
            )
            score_val = float(result.get("score", 40))
            explanation = result.get("explanation", "")
            strong = result.get("strong_signals", [])
            weak = result.get("weak_signals", [])

            full_explanation = explanation
            if weak:
                full_explanation += f" Weak signals: {'; '.join(weak)}."

            return DimensionScore(
                score=min(100.0, max(0.0, score_val)),
                explanation=full_explanation,
                matched_items=strong,
            )
        except Exception as exc:
            logger.warning("Ownership scoring LLM call failed: %s", exc)
            count = len(resume.ownership_signals)
            heuristic = min(100.0, count * 15.0 + 10.0)
            return DimensionScore(
                score=heuristic,
                explanation=f"Heuristic: found {count} ownership signal phrases.",
                matched_items=resume.ownership_signals[:3],
            )


# ---------------------------------------------------------------------------
# Orchestrator: ScoringEngine
# ---------------------------------------------------------------------------

class ScoringEngine:
    """
    Orchestrates all four dimensional scorers and returns a ScoreBreakdown.

    Usage:
        engine = ScoringEngine()
        breakdown = engine.evaluate(resume_data, jd)
    """

    def __init__(self, llm_model: str = "gpt-4o-mini"):
        self._exact = ExactMatchScorer()
        self._semantic = SemanticSimilarityScorer()
        self._achievement = AchievementScorer(llm_model=llm_model)
        self._ownership = OwnershipScorer(llm_model=llm_model)

    def evaluate(self, resume: ResumeData, jd: JobDescription) -> ScoreBreakdown:
        """
        Run all four scorers and return a fully populated ScoreBreakdown.

        Scoring weights (must sum to 100%):
          - Exact Match      35%
          - Semantic         30%
          - Achievements     20%
          - Ownership        15%
        """
        logger.info("Scoring candidate: %s for role: %s", resume.candidate_name, jd.title)

        exact_dim      = self._exact.score(resume, jd)
        semantic_dim   = self._semantic.score(resume, jd)
        achievement_dim = self._achievement.score(resume, jd)
        ownership_dim  = self._ownership.score(resume)

        composite = ScoreBreakdown.compute_composite(
            exact=exact_dim.score,
            semantic=semantic_dim.score,
            achievement=achievement_dim.score,
            ownership=ownership_dim.score,
        )

        logger.info(
            "Scores — Exact: %.1f, Semantic: %.1f, Achievement: %.1f, Ownership: %.1f → Composite: %.1f",
            exact_dim.score, semantic_dim.score, achievement_dim.score, ownership_dim.score, composite,
        )

        return ScoreBreakdown(
            exact_match=exact_dim,
            semantic_similarity=semantic_dim,
            achievement_score=achievement_dim,
            ownership_score=ownership_dim,
            composite_score=composite,
        )
