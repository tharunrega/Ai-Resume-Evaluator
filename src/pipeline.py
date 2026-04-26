"""
pipeline.py — End-to-end EvaluationPipeline orchestrator.

Ties together all modules:
  1. JDParser        — parse job description text
  2. ResumeParser    — parse resume PDF or text
  3. ScoringEngine   — 4-dimensional scoring
  4. VerificationEngine — GitHub/LinkedIn claim verification
  5. TierClassifier  — Tier A/B/C classification
  6. QuestionGenerator — Personalised interview questions

Usage:
    pipeline = EvaluationPipeline()
    result = pipeline.run(jd_text="...", resume_pdf_bytes=b"...")
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Callable

from dotenv import load_dotenv

from .models import CandidateEvaluation, JobDescription, ResumeData
from .jd_parser import JDParser
from .resume_parser import ResumeParser
from .scoring_engine import ScoringEngine
from .verification_engine import VerificationEngine
from .question_generator import TierClassifier, QuestionGenerator

load_dotenv()
logger = logging.getLogger(__name__)


class EvaluationPipeline:
    """
    Orchestrates the complete AI resume evaluation workflow.

    Args:
        llm_model:          Primary LLM model for scoring/parsing (default: gpt-4o-mini)
        question_model:     LLM model for question generation (default: gpt-4o)
        run_verification:   Whether to run GitHub/LinkedIn verification (default: True)
        generate_questions: Whether to generate interview questions (default: True)
    """

    def __init__(
        self,
        llm_model: str = "gpt-4o-mini",
        question_model: str = "gpt-4o",
        run_verification: bool = True,
        generate_questions: bool = True,
    ):
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key or api_key.startswith("your-"):
            raise ValueError(
                "OPENAI_API_KEY is not set. Add it to the .env file: OPENAI_API_KEY=sk-..."
            )

        self._jd_parser = JDParser(llm_model=llm_model)
        self._resume_parser = ResumeParser(llm_model=llm_model)
        self._scoring_engine = ScoringEngine(llm_model=llm_model)
        self._verification_engine = VerificationEngine() if run_verification else None
        self._tier_classifier = TierClassifier()
        self._question_generator = QuestionGenerator(llm_model=question_model) if generate_questions else None

        self._run_verification = run_verification
        self._generate_questions = generate_questions

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        jd_text: str,
        resume_pdf_bytes: Optional[bytes] = None,
        resume_text: Optional[str] = None,
        progress_callback: Optional[Callable[[str, int], None]] = None,
    ) -> CandidateEvaluation:
        """
        Run the full evaluation pipeline for a single candidate.

        Args:
            jd_text:              Raw job description text
            resume_pdf_bytes:     PDF bytes of the resume (preferred)
            resume_text:          Plain text fallback if no PDF provided
            progress_callback:    Optional (message, percent) callback for UI updates

        Returns:
            CandidateEvaluation — complete evaluation result
        """

        def _progress(msg: str, pct: int):
            logger.info("[%d%%] %s", pct, msg)
            if progress_callback:
                progress_callback(msg, pct)

        # Step 1: Parse JD
        _progress("Parsing Job Description...", 5)
        jd = self._jd_parser.parse(jd_text)
        logger.info("JD parsed: %s, %d required skills", jd.title, len(jd.required_skills))

        # Step 2: Parse Resume
        _progress("Parsing Resume...", 20)
        if resume_pdf_bytes:
            resume = self._resume_parser.parse_pdf(resume_pdf_bytes)
        elif resume_text:
            resume = self._resume_parser.parse_text(resume_text)
        else:
            raise ValueError("Either resume_pdf_bytes or resume_text must be provided.")
        logger.info("Resume parsed: %s, %d skills", resume.candidate_name, len(resume.skills))

        # Step 3: Score
        _progress("Scoring candidate...", 40)
        scores = self._scoring_engine.evaluate(resume, jd)

        # Step 4: Verify claims
        verification = None
        if self._run_verification and self._verification_engine:
            _progress("Verifying GitHub & LinkedIn claims...", 60)
            verification = self._verification_engine.verify(
                github_url=resume.github_url,
                linkedin_url=resume.linkedin_url,
            )

        # Step 5: Classify tier
        _progress("Classifying tier...", 75)
        tier, rationale, recommended_action = self._tier_classifier.classify(scores, resume, jd)

        # Step 6: Generate questions
        questions = []
        if self._generate_questions and self._question_generator:
            _progress("Generating interview questions...", 85)
            questions = self._question_generator.generate(resume, jd, scores, tier)

        _progress("Evaluation complete!", 100)

        return CandidateEvaluation(
            candidate_name=resume.candidate_name,
            job_title=jd.title,
            scores=scores,
            tier=tier,
            tier_rationale=rationale,
            verification=verification,
            interview_questions=questions,
            recommended_action=recommended_action,
            resume_data=resume,
        )

    def parse_jd_only(self, jd_text: str) -> JobDescription:
        """Utility: parse only the JD without running a full evaluation."""
        return self._jd_parser.parse(jd_text)

    def parse_resume_only(self, pdf_bytes: Optional[bytes] = None, text: Optional[str] = None) -> ResumeData:
        """Utility: parse only a resume without running scoring."""
        if pdf_bytes:
            return self._resume_parser.parse_pdf(pdf_bytes)
        if text:
            return self._resume_parser.parse_text(text)
        raise ValueError("Provide either pdf_bytes or text.")
