"""
jd_parser.py — Converts a raw Job Description text string into a structured JobDescription model.

Uses GPT-4o-mini to identify required vs preferred skills, responsibilities,
experience requirements, and domain context.
"""

from __future__ import annotations

import logging

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import ValidationError

from .models import JobDescription

logger = logging.getLogger(__name__)


JD_PARSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert Job Description analyst. Extract structured information from the JD below.

Return ONLY a JSON object with these exact fields:
{{
  "title": "job title string",
  "company": "company name or null",
  "required_skills": ["skills explicitly marked as required/must-have"],
  "preferred_skills": ["skills marked as preferred/nice-to-have/bonus"],
  "responsibilities": ["key responsibilities as brief bullet strings"],
  "min_experience_years": "integer or null",
  "domain": "business domain (e.g. fintech, healthcare, e-commerce, SaaS) or null"
}}

Rules:
- Separate REQUIRED skills from PREFERRED skills carefully.
- Include technologies, languages, frameworks, cloud platforms, and methodologies.
- If a skill appears in required section, do NOT repeat in preferred.
- Keep responsibility strings concise (under 15 words each).
- Return ONLY the JSON, no markdown fences.""",
        ),
        ("human", "Parse this Job Description:\n\n{jd_text}"),
    ]
)


class JDParser:
    """Parses raw job description text into a structured JobDescription model."""

    def __init__(self, llm_model: str = "gpt-4o-mini", temperature: float = 0.0):
        self._llm = ChatOpenAI(model=llm_model, temperature=temperature)
        self._chain = JD_PARSE_PROMPT | self._llm | JsonOutputParser()

    def parse(self, jd_text: str) -> JobDescription:
        """Parse a raw JD string and return a validated JobDescription."""
        try:
            data = self._chain.invoke({"jd_text": jd_text[:6000]})
            return JobDescription(**data)
        except (ValidationError, Exception) as exc:
            logger.error("JD parse failed: %s", exc)
            # Minimal fallback — caller must handle partially populated JD
            return JobDescription(
                title="Unknown Role",
                required_skills=[],
                responsibilities=[],
            )
