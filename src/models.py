"""
models.py — Pydantic v2 data models for the AI Resume Evaluator system.
All structured data flows through these models to ensure type safety and
clear JSON serialization for front-end and logging purposes.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class CandidateTier(str, Enum):
    """
    Tier A  → Fast-track to final interview (composite ≥ 80)
    Tier B  → Technical screen required     (composite 60–79)
    Tier C  → Needs deeper evaluation       (composite < 60)
    """
    A = "A"
    B = "B"
    C = "C"


class QuestionDifficulty(str, Enum):
    EASY   = "easy"
    MEDIUM = "medium"
    HARD   = "hard"


# ---------------------------------------------------------------------------
# Input Models
# ---------------------------------------------------------------------------

class JobDescription(BaseModel):
    """Structured representation of a parsed Job Description."""

    title: str = Field(description="Job title / role name")
    company: Optional[str] = Field(default=None, description="Company name if mentioned")
    required_skills: list[str] = Field(
        description="Hard-required skills, tools, and technologies"
    )
    preferred_skills: list[str] = Field(
        default_factory=list,
        description="Nice-to-have skills mentioned as preferred/bonus"
    )
    responsibilities: list[str] = Field(
        description="Key responsibilities and duties"
    )
    min_experience_years: Optional[int] = Field(
        default=None, description="Minimum years of experience required"
    )
    domain: Optional[str] = Field(
        default=None,
        description="Business domain (e.g., fintech, healthcare, e-commerce)"
    )


class ResumeData(BaseModel):
    """Structured representation of a parsed resume."""

    candidate_name: str = Field(description="Full name of the candidate")
    email: Optional[str] = Field(default=None)
    phone: Optional[str] = Field(default=None)
    linkedin_url: Optional[str] = Field(default=None)
    github_url: Optional[str] = Field(default=None)
    total_experience_years: Optional[float] = Field(
        default=None,
        description="Total years of professional experience"
    )
    skills: list[str] = Field(
        description="All technical skills mentioned in the resume"
    )
    job_titles: list[str] = Field(
        default_factory=list,
        description="List of past job titles"
    )
    companies: list[str] = Field(
        default_factory=list,
        description="List of companies the candidate has worked at"
    )
    education: list[str] = Field(
        default_factory=list,
        description="Educational qualifications"
    )
    achievements: list[str] = Field(
        default_factory=list,
        description="Quantifiable achievements extracted from resume (e.g., 'reduced latency by 40%')"
    )
    ownership_signals: list[str] = Field(
        default_factory=list,
        description="Phrases indicating individual ownership (led, built, designed, architected)"
    )
    raw_text: Optional[str] = Field(
        default=None, description="Full raw text from the resume for reference"
    )


# ---------------------------------------------------------------------------
# Scoring Models
# ---------------------------------------------------------------------------

class DimensionScore(BaseModel):
    """A single scoring dimension with its numeric value and explanation."""

    score: float = Field(ge=0.0, le=100.0, description="Score from 0 to 100")
    explanation: str = Field(
        description="Human-readable explanation of why this score was given"
    )
    matched_items: list[str] = Field(
        default_factory=list,
        description="The specific skills / phrases that drove this score"
    )


class ScoreBreakdown(BaseModel):
    """
    Four-dimensional evaluation of a candidate against a JD.

    Dimensions:
      - exact_match:         Literal keyword overlap between resume skills and JD requirements
      - semantic_similarity: Fuzzy matching via embeddings (e.g. Kafka ↔ RabbitMQ)
      - achievement_score:   Quantified impact in past roles (metrics, %, $, scale)
      - ownership_score:     Degree of individual ownership inferred from action verbs
    """

    exact_match: DimensionScore
    semantic_similarity: DimensionScore
    achievement_score: DimensionScore
    ownership_score: DimensionScore
    composite_score: float = Field(
        ge=0.0, le=100.0,
        description="Weighted composite. Weights: exact=35%, semantic=30%, achievement=20%, ownership=15%"
    )

    @classmethod
    def compute_composite(
        cls,
        exact: float,
        semantic: float,
        achievement: float,
        ownership: float,
    ) -> float:
        """Weighted composite formula (percentages must sum to 100)."""
        return round(
            exact * 0.35
            + semantic * 0.30
            + achievement * 0.20
            + ownership * 0.15,
            2,
        )


# ---------------------------------------------------------------------------
# Verification Models
# ---------------------------------------------------------------------------

class GitHubStats(BaseModel):
    """Statistics extracted from a GitHub profile for authenticity checks."""

    username: str
    public_repos: int = 0
    followers: int = 0
    top_languages: list[str] = Field(default_factory=list)
    recent_commits_90d: int = 0
    account_age_days: int = 0
    is_active: bool = False
    profile_url: str = ""


class VerificationResult(BaseModel):
    """Overall claim verification output for a candidate."""

    github_verified: Optional[bool] = None
    github_stats: Optional[GitHubStats] = None
    github_notes: Optional[str] = None

    linkedin_reachable: Optional[bool] = None
    linkedin_notes: Optional[str] = None

    overall_authenticity_flag: str = Field(
        default="UNVERIFIED",
        description="One of: VERIFIED, PARTIALLY_VERIFIED, SUSPICIOUS, UNVERIFIED"
    )
    verification_summary: str = ""


# ---------------------------------------------------------------------------
# Interview Question Models
# ---------------------------------------------------------------------------

class InterviewQuestion(BaseModel):
    """A single tailored interview question."""

    question: str
    rationale: str = Field(
        description="Why this question is relevant to this specific candidate"
    )
    difficulty: QuestionDifficulty
    category: str = Field(
        description="Category: Technical, System Design, Behavioral, Culture Fit"
    )
    expected_answer_hints: Optional[str] = Field(
        default=None,
        description="Key points an ideal answer should cover"
    )


# ---------------------------------------------------------------------------
# Top-level Evaluation Output
# ---------------------------------------------------------------------------

class CandidateEvaluation(BaseModel):
    """
    The complete evaluation result for one candidate against one JD.
    This is the primary output of the EvaluationPipeline.
    """

    candidate_name: str
    job_title: str
    scores: ScoreBreakdown
    tier: CandidateTier
    tier_rationale: str = Field(
        description="Human-readable explanation of the tier decision"
    )
    verification: Optional[VerificationResult] = None
    interview_questions: list[InterviewQuestion] = Field(default_factory=list)
    recommended_action: str = Field(
        description="Next step recommendation (e.g., 'Schedule final interview', 'Technical screen on Python')"
    )
    resume_data: Optional[ResumeData] = None
