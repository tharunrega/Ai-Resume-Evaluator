"""
resume_parser.py — Converts raw PDF bytes or text into structured ResumeData.

Strategy:
  1. Extract text from PDF using pdfplumber (layout-aware, handles tables)
  2. Feed raw text to GPT-4o with a structured output prompt
  3. Parse the JSON response into a validated ResumeData Pydantic model

Fallback:
  If the LLM call fails, a best-effort regex extractor produces a partial model
  so the pipeline is never completely blocked by a single bad resume.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Optional

import pdfplumber
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import ValidationError

from .models import ResumeData

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

RESUME_PARSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert resume parser. Extract structured information from the resume text provided.
Return a JSON object with EXACTLY these fields (use null for missing fields):

{{
  "candidate_name": "string — full name",
  "email": "string or null",
  "phone": "string or null",
  "linkedin_url": "string or null — full LinkedIn URL",
  "github_url": "string or null — full GitHub URL",
  "total_experience_years": "number or null — total professional experience",
  "skills": ["list of technical skills, tools, languages, frameworks"],
  "job_titles": ["list of all past job titles"],
  "companies": ["list of all companies worked at"],
  "education": ["list of degrees and institutions"],
  "achievements": [
    "ONLY quantifiable achievements — must contain a number, %, $, or scale metric.",
    "Examples: 'Reduced page load time by 40%', 'Grew revenue from $1M to $5M'"
  ],
  "ownership_signals": [
    "Phrases starting with strong ownership verbs: led, built, architected, designed, founded, owned, created, launched, scaled, spearheaded",
    "Example: 'Led a team of 8 engineers to build a real-time data pipeline'"
  ]
}}

Return ONLY the JSON, no markdown, no explanation.""",
        ),
        (
            "human",
            "Parse this resume:\n\n{resume_text}",
        ),
    ]
)


# ---------------------------------------------------------------------------
# Parser class
# ---------------------------------------------------------------------------

class ResumeParser:
    """
    Parses a resume PDF (or raw text string) into a validated ResumeData model.

    Args:
        llm_model: OpenAI model name to use for structured extraction.
        temperature: LLM temperature (0 = deterministic, best for parsing).
    """

    def __init__(self, llm_model: str = "gpt-4o-mini", temperature: float = 0.0):
        self._llm = ChatOpenAI(model=llm_model, temperature=temperature)
        self._chain = RESUME_PARSE_PROMPT | self._llm | JsonOutputParser()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse_pdf(self, pdf_bytes: bytes) -> ResumeData:
        """Parse resume from raw PDF bytes."""
        text = self._extract_text_from_pdf(pdf_bytes)
        return self.parse_text(text)

    def parse_text(self, raw_text: str) -> ResumeData:
        """Parse resume from a plain string (e.g., already extracted text)."""
        cleaned = self._clean_text(raw_text)
        try:
            data = self._chain.invoke({"resume_text": cleaned[:8000]})  # token budget
            data["raw_text"] = raw_text
            return ResumeData(**data)
        except (ValidationError, Exception) as exc:
            logger.warning("LLM parse failed (%s). Falling back to regex parser.", exc)
            return self._regex_fallback(raw_text)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_text_from_pdf(pdf_bytes: bytes) -> str:
        """Use pdfplumber for layout-aware PDF text extraction."""
        import io
        text_parts: list[str] = []
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        return "\n".join(text_parts)

    @staticmethod
    def _clean_text(text: str) -> str:
        """Remove excessive whitespace while preserving meaningful line breaks."""
        text = re.sub(r"\r\n", "\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def _regex_fallback(raw_text: str) -> ResumeData:
        """
        Best-effort extraction using regex when the LLM chain fails.
        Returns partial data so the pipeline can still score what it has.
        """
        email_match = re.search(r"[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}", raw_text)
        phone_match = re.search(r"[\+]?[(]?[0-9]{1,4}[)]?[-\s\.]?[(]?[0-9]{1,3}[)]?[-\s\.]?[0-9]{3,4}[-\s\.]?[0-9]{3,9}", raw_text)
        github_match = re.search(r"github\.com/[\w-]+", raw_text, re.IGNORECASE)
        linkedin_match = re.search(r"linkedin\.com/in/[\w-]+", raw_text, re.IGNORECASE)

        # Grab first non-empty line as candidate name (heuristic)
        lines = [l.strip() for l in raw_text.splitlines() if l.strip()]
        candidate_name = lines[0] if lines else "Unknown Candidate"

        return ResumeData(
            candidate_name=candidate_name,
            email=email_match.group() if email_match else None,
            phone=phone_match.group() if phone_match else None,
            github_url=f"https://{github_match.group()}" if github_match else None,
            linkedin_url=f"https://{linkedin_match.group()}" if linkedin_match else None,
            skills=[],
            raw_text=raw_text,
        )
