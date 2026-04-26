"""
question_generator.py — Option C: Intelligent Tiering & Interview Question Generator

Tier Classification:
  Tier A (≥ 80): Fast-track to final interview — strong candidate
  Tier B (60–79): Requires a technical screen to validate gaps
  Tier C (< 60):  Needs deeper evaluation / may not be a fit

Question Generation:
  Uses GPT-4o to generate 5-8 personalised technical interview questions
  based on:
    - The candidate's specific skill profile and gaps
    - Their achievement and ownership patterns
    - The target role's requirements
    - The tier they've been placed in
"""

from __future__ import annotations

import logging
from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from .models import (
    CandidateTier,
    InterviewQuestion,
    JobDescription,
    QuestionDifficulty,
    ResumeData,
    ScoreBreakdown,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tier Classifier
# ---------------------------------------------------------------------------

class TierClassifier:
    """
    Classifies a candidate into Tier A, B, or C based on composite score
    and provides a human-readable rationale.
    """

    TIER_A_THRESHOLD = 80.0
    TIER_B_THRESHOLD = 60.0

    def classify(
        self,
        scores: ScoreBreakdown,
        resume: ResumeData,
        jd: JobDescription,
    ) -> tuple[CandidateTier, str, str]:
        """
        Returns:
            (tier, rationale, recommended_action)
        """
        composite = scores.composite_score

        if composite >= self.TIER_A_THRESHOLD:
            tier = CandidateTier.A
            rationale = (
                f"Composite score of {composite:.1f}/100 exceeds the Tier A threshold ({self.TIER_A_THRESHOLD}). "
                f"Candidate shows strong exact skill matching ({scores.exact_match.score:.1f}/100) "
                f"and semantic alignment ({scores.semantic_similarity.score:.1f}/100) with the {jd.title} role. "
                f"Achievement score ({scores.achievement_score.score:.1f}/100) and ownership signals "
                f"({scores.ownership_score.score:.1f}/100) confirm this is a high-impact, accountable candidate."
            )
            action = (
                f"Fast-track to final interview. Focus on culture fit and leadership depth. "
                f"No technical screen required."
            )

        elif composite >= self.TIER_B_THRESHOLD:
            tier = CandidateTier.B
            rationale = (
                f"Composite score of {composite:.1f}/100 places this candidate in Tier B "
                f"({self.TIER_B_THRESHOLD}–{self.TIER_A_THRESHOLD}). "
            )
            # Identify the weakest dimension to call out
            dims = {
                "Exact Match": scores.exact_match.score,
                "Semantic Similarity": scores.semantic_similarity.score,
                "Achievements": scores.achievement_score.score,
                "Ownership": scores.ownership_score.score,
            }
            weakest = min(dims, key=dims.get)
            rationale += (
                f"The weakest dimension is {weakest} ({dims[weakest]:.1f}/100), "
                f"which should be probed during the technical screen."
            )
            action = (
                f"Schedule a 45-minute technical screen. Focus on validating "
                f"{weakest.lower()} gaps. Use the generated interview questions below."
            )

        else:
            tier = CandidateTier.C
            rationale = (
                f"Composite score of {composite:.1f}/100 falls below the Tier B threshold ({self.TIER_B_THRESHOLD}). "
                f"The candidate shows significant gaps in either skill alignment or demonstrated impact. "
                f"Exact match: {scores.exact_match.score:.1f}/100, "
                f"Semantic similarity: {scores.semantic_similarity.score:.1f}/100."
            )
            action = (
                f"Requires deeper evaluation. Consider a structured take-home assessment "
                f"before investing in a live screen. Alternatively, assess for junior-level opening."
            )

        return tier, rationale, action


# ---------------------------------------------------------------------------
# Question Generator
# ---------------------------------------------------------------------------

QUESTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a senior technical interviewer generating a tailored interview question set.
            
The candidate is applying for a {job_title} role and has been classified as Tier {tier}.

Tier Context:
- Tier A: Strong candidate, focus on advanced/system-design questions and leadership depth
- Tier B: Technical screen needed — probe skill gaps, validate depth of experience  
- Tier C: Deeper evaluation — fundamental questions, check baseline competency

Generate exactly {num_questions} interview questions, personalised to THIS candidate's specific profile.
Do NOT generate generic questions. Reference their actual skills, gaps, and achievements.

Return a JSON array. Each element:
{{
  "question": "<the full interview question>",
  "rationale": "<why this question is relevant to THIS candidate specifically>",
  "difficulty": "<easy|medium|hard>",
  "category": "<Technical|System Design|Behavioral|Culture Fit>",
  "expected_answer_hints": "<key points an ideal answer should include>"
}}

Return ONLY the JSON array, no markdown.""",
        ),
        (
            "human",
            """Candidate Profile:
Name: {candidate_name}
Skills: {skills}
Achievements: {achievements}
Ownership Signals: {ownership_signals}
Experience: {experience} years

Score Breakdown:
- Exact Match: {exact_score}/100 — {exact_explanation}
- Semantic Similarity: {semantic_score}/100 — {semantic_explanation}
- Achievements: {achievement_score}/100 — {achievement_explanation}
- Ownership: {ownership_score}/100 — {ownership_explanation}

JD Required Skills: {required_skills}
JD Preferred Skills: {preferred_skills}
Key Responsibilities: {responsibilities}

Skill Gaps (required but missing): {skill_gaps}""",
        ),
    ]
)


class QuestionGenerator:
    """
    Generates tailored interview questions using GPT-4o based on candidate profile,
    JD requirements, scores, and tier classification.
    """

    def __init__(self, llm_model: str = "gpt-4o", temperature: float = 0.7):
        # Use GPT-4o for better reasoning in question crafting
        self._llm = ChatOpenAI(model=llm_model, temperature=temperature)
        self._chain = QUESTION_PROMPT | self._llm | JsonOutputParser()

    def generate(
        self,
        resume: ResumeData,
        jd: JobDescription,
        scores: ScoreBreakdown,
        tier: CandidateTier,
        num_questions: int = 6,
    ) -> list[InterviewQuestion]:
        """
        Generate tailored interview questions for the candidate.

        Args:
            resume:        Parsed candidate resume
            jd:            Parsed job description
            scores:        Scoring breakdown
            tier:          Candidate's tier classification
            num_questions: Number of questions to generate (5-8 recommended)

        Returns:
            List of InterviewQuestion objects
        """
        # Calculate skill gaps
        resume_skills_lower = {s.lower() for s in resume.skills}
        required_lower = {s.lower() for s in jd.required_skills}
        skill_gaps = sorted(required_lower - resume_skills_lower)

        # Adjust number of questions by tier
        if tier == CandidateTier.A:
            num_questions = min(num_questions, 5)  # Fewer, harder questions
        elif tier == CandidateTier.C:
            num_questions = max(num_questions, 7)  # More questions to probe depth

        try:
            raw_questions = self._chain.invoke(
                {
                    "job_title": jd.title,
                    "tier": tier.value,
                    "num_questions": num_questions,
                    "candidate_name": resume.candidate_name,
                    "skills": ", ".join(resume.skills[:20]),
                    "achievements": "; ".join(resume.achievements[:5]) or "None listed",
                    "ownership_signals": "; ".join(resume.ownership_signals[:5]) or "None identified",
                    "experience": resume.total_experience_years or "unknown",
                    "exact_score": round(scores.exact_match.score, 1),
                    "exact_explanation": scores.exact_match.explanation[:150],
                    "semantic_score": round(scores.semantic_similarity.score, 1),
                    "semantic_explanation": scores.semantic_similarity.explanation[:150],
                    "achievement_score": round(scores.achievement_score.score, 1),
                    "achievement_explanation": scores.achievement_score.explanation[:150],
                    "ownership_score": round(scores.ownership_score.score, 1),
                    "ownership_explanation": scores.ownership_score.explanation[:150],
                    "required_skills": ", ".join(jd.required_skills[:15]),
                    "preferred_skills": ", ".join(jd.preferred_skills[:10]),
                    "responsibilities": "; ".join(jd.responsibilities[:5]),
                    "skill_gaps": ", ".join(skill_gaps[:8]) or "No major gaps",
                }
            )

            questions: list[InterviewQuestion] = []
            for q in raw_questions:
                try:
                    difficulty_str = q.get("difficulty", "medium").lower()
                    difficulty = QuestionDifficulty(difficulty_str) if difficulty_str in ("easy", "medium", "hard") else QuestionDifficulty.MEDIUM

                    questions.append(
                        InterviewQuestion(
                            question=q.get("question", ""),
                            rationale=q.get("rationale", ""),
                            difficulty=difficulty,
                            category=q.get("category", "Technical"),
                            expected_answer_hints=q.get("expected_answer_hints"),
                        )
                    )
                except Exception as parse_exc:
                    logger.warning("Skipping malformed question: %s — %s", q, parse_exc)

            return questions

        except Exception as exc:
            logger.error("Question generation failed: %s", exc)
            # Return minimal fallback questions
            return self._fallback_questions(jd, skill_gaps, tier)

    @staticmethod
    def _fallback_questions(
        jd: JobDescription,
        skill_gaps: list[str],
        tier: CandidateTier,
    ) -> list[InterviewQuestion]:
        """Minimal fallback questions when LLM call fails."""
        questions = [
            InterviewQuestion(
                question=f"Walk me through your most significant project in a {jd.title} role.",
                rationale="Open-ended baseline question to assess depth of experience.",
                difficulty=QuestionDifficulty.MEDIUM,
                category="Technical",
            ),
            InterviewQuestion(
                question="Describe a time you had to make a critical technical decision under uncertainty. What was your process?",
                rationale="Assesses decision-making and ownership.",
                difficulty=QuestionDifficulty.MEDIUM,
                category="Behavioral",
            ),
        ]
        for gap in skill_gaps[:3]:
            questions.append(
                InterviewQuestion(
                    question=f"You listed {gap} as a skill you're familiar with. Can you describe a real project where you used it?",
                    rationale=f"'{gap}' is a required skill for this role; this probes the depth of experience.",
                    difficulty=QuestionDifficulty.MEDIUM,
                    category="Technical",
                )
            )
        return questions
