"""
app.py — Streamlit UI for the AI Resume Shortlisting & Interview Assistant System

Features:
  - Multi-resume PDF upload
  - Job Description input
  - Real-time evaluation progress
  - Score dashboard with radar-style metric cards
  - Tier badge with rationale
  - Expandable interview questions per candidate
  - GitHub verification stats
  - JSON export
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from typing import Optional

import streamlit as st
from dotenv import load_dotenv

# Ensure src is importable when running from project root
sys.path.insert(0, os.path.dirname(__file__))
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Page Config (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Resume Evaluator — JanoHealth",
    page_icon=":bar_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    """
<style>
  /* ── Fonts ─────────────────────────────────────────────────────────── */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

  /* ── Global reset ───────────────────────────────────────────────────── */
  html, body { font-family: 'Inter', sans-serif !important; }
  * { box-sizing: border-box; }

  /* ── App background — deep navy/indigo ──────────────────────────────── */
  .stApp,
  .stApp > header,
  [data-testid="stAppViewContainer"],
  [data-testid="stHeader"] {
    background: #0d0d1a !important;
  }
  [data-testid="stAppViewBlockContainer"] {
    background: transparent !important;
  }

  /* Subtle mesh background overlay */
  [data-testid="stAppViewContainer"]::before {
    content: "";
    position: fixed;
    inset: 0;
    background:
      radial-gradient(ellipse 80% 50% at 20% 0%, rgba(99,102,241,0.18) 0%, transparent 60%),
      radial-gradient(ellipse 60% 40% at 80% 100%, rgba(139,92,246,0.14) 0%, transparent 60%),
      radial-gradient(ellipse 50% 30% at 50% 50%, rgba(236,72,153,0.06) 0%, transparent 70%);
    pointer-events: none;
    z-index: 0;
  }

  /* ── Sidebar ────────────────────────────────────────────────────────── */
  section[data-testid="stSidebar"] {
    background: rgba(13,13,30,0.95) !important;
    border-right: 1px solid rgba(99,102,241,0.2) !important;
    backdrop-filter: blur(12px);
  }
  section[data-testid="stSidebar"] * {
    color: #c4c9e4 !important;
  }
  section[data-testid="stSidebar"] h1,
  section[data-testid="stSidebar"] h2,
  section[data-testid="stSidebar"] h3 {
    color: #a5b4fc !important;
  }

  /* Sidebar input fields — solid readable background */
  section[data-testid="stSidebar"] input,
  section[data-testid="stSidebar"] input[type="password"],
  section[data-testid="stSidebar"] input[type="text"],
  section[data-testid="stSidebar"] [data-baseweb="input"] input,
  section[data-testid="stSidebar"] [data-baseweb="base-input"] input {
    background: #1a1a3a !important;
    background-color: #1a1a3a !important;
    border: 1px solid rgba(99,102,241,0.45) !important;
    color: #f0f0ff !important;
    border-radius: 8px !important;
    caret-color: #818cf8 !important;
  }
  /* Wrapper div that BaseWeb puts around inputs */
  section[data-testid="stSidebar"] [data-baseweb="input"],
  section[data-testid="stSidebar"] [data-baseweb="base-input"] {
    background: #1a1a3a !important;
    background-color: #1a1a3a !important;
    border: 1px solid rgba(99,102,241,0.45) !important;
    border-radius: 8px !important;
  }
  /* Eye icon / right element inside input */
  section[data-testid="stSidebar"] [data-baseweb="input"] > div,
  section[data-testid="stSidebar"] [data-baseweb="base-input"] > div {
    background: #1a1a3a !important;
    background-color: #1a1a3a !important;
  }

  /* ── All text in main area ───────────────────────────────────────────── */
  .stApp p, .stApp span, .stApp li, .stApp label,
  [data-testid="stMarkdownContainer"] p,
  [data-testid="stMarkdownContainer"] span {
    color: #cbd5e1 !important;
  }
  .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    color: #e2e8f0 !important;
  }

  /* ── Text area (JD input) ───────────────────────────────────────────── */
  /* Target every possible layer Streamlit wraps around textarea */
  .stTextArea,
  .stTextArea > div,
  .stTextArea > div > div {
    background: #0f0f23 !important;
    background-color: #0f0f23 !important;
    border-radius: 12px !important;
  }
  .stTextArea textarea,
  textarea {
    background: #0f0f23 !important;
    background-color: #0f0f23 !important;
    border: 1px solid rgba(99,102,241,0.4) !important;
    color: #f0f0ff !important;
    border-radius: 12px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.9rem !important;
    line-height: 1.6 !important;
    transition: border-color 0.2s !important;
    caret-color: #818cf8 !important;
    -webkit-text-fill-color: #f0f0ff !important;
  }
  .stTextArea textarea:focus,
  textarea:focus {
    border-color: rgba(99,102,241,0.75) !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.15) !important;
    outline: none !important;
  }
  .stTextArea textarea::placeholder { color: rgba(148,163,184,0.4) !important; -webkit-text-fill-color: rgba(148,163,184,0.4) !important; }

  /* Text area label */
  .stTextArea label p { color: #94a3b8 !important; font-size: 0.85rem !important; }

  /* ── File uploader ──────────────────────────────────────────────────── */
  [data-testid="stFileUploader"] {
    background: rgba(15,15,35,0.6) !important;
    border-radius: 12px !important;
  }
  /* Dropzone inner area (white box) — force dark */
  [data-testid="stFileUploaderDropzone"],
  [data-testid="stFileUploaderDropzone"] > div,
  section[data-testid="stFileUploaderDropzone"] {
    background: #0f0f23 !important;
    background-color: #0f0f23 !important;
    border: 2px dashed rgba(99,102,241,0.4) !important;
    border-radius: 12px !important;
    transition: border-color 0.2s, background 0.2s !important;
  }
  [data-testid="stFileUploaderDropzone"]:hover {
    border-color: rgba(99,102,241,0.7) !important;
    background: rgba(99,102,241,0.05) !important;
  }
  [data-testid="stFileUploader"] p,
  [data-testid="stFileUploader"] span,
  [data-testid="stFileUploaderDropzone"] p,
  [data-testid="stFileUploaderDropzone"] span,
  [data-testid="stFileUploaderDropzoneInstructions"] p {
    color: #94a3b8 !important;
  }
  /* The Upload button inside dropzone */
  [data-testid="stFileUploaderDropzone"] button {
    background: rgba(99,102,241,0.15) !important;
    border: 1px solid rgba(99,102,241,0.4) !important;
    color: #a5b4fc !important;
    border-radius: 8px !important;
  }

  /* ── Main CTA button ────────────────────────────────────────────────── */
  .stButton > button {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 60%, #a855f7 100%) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: 0.5px !important;
    padding: 0.65rem 2rem !important;
    transition: opacity 0.18s, transform 0.18s, box-shadow 0.18s !important;
    box-shadow: 0 4px 20px rgba(99,102,241,0.35) !important;
  }
  .stButton > button:hover {
    opacity: 0.92 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 28px rgba(99,102,241,0.5) !important;
  }
  .stButton > button:active { transform: translateY(0) !important; }

  /* ── Download buttons ───────────────────────────────────────────────── */
  [data-testid="stDownloadButton"] button {
    background: rgba(99,102,241,0.12) !important;
    color: #a5b4fc !important;
    border: 1px solid rgba(99,102,241,0.4) !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: background 0.2s !important;
  }
  [data-testid="stDownloadButton"] button:hover {
    background: rgba(99,102,241,0.22) !important;
  }

  /* ── Selectbox / dropdowns ──────────────────────────────────────────── */
  .stSelectbox [data-baseweb="select"] > div {
    background: rgba(15,15,35,0.8) !important;
    border: 1px solid rgba(99,102,241,0.3) !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
  }
  .stSelectbox [data-baseweb="select"] span { color: #e2e8f0 !important; }

  /* ── Checkbox ───────────────────────────────────────────────────────── */
  .stCheckbox label p { color: #94a3b8 !important; }

  /* ── Toggle ─────────────────────────────────────────────────────────── */
  .stToggle label p { color: #94a3b8 !important; }

  /* ── Expanders ──────────────────────────────────────────────────────── */
  .stExpander {
    background: rgba(255,255,255,0.025) !important;
    border: 1px solid rgba(99,102,241,0.2) !important;
    border-radius: 14px !important;
    margin-bottom: 16px !important;
    overflow: hidden !important;
  }
  .stExpander summary {
    background: rgba(99,102,241,0.06) !important;
    padding: 14px 18px !important;
    color: #c4c9e4 !important;
    font-weight: 600 !important;
    border-radius: 14px !important;
    transition: background 0.2s !important;
  }
  .stExpander summary:hover { background: rgba(99,102,241,0.1) !important; }
  details[data-testid="stExpander"] summary { list-style: none; }

  /* ── DataFrames / tables ─────────────────────────────────────────────── */
  [data-testid="stDataFrame"] {
    border: 1px solid rgba(99,102,241,0.2) !important;
    border-radius: 12px !important;
    overflow: hidden !important;
  }
  [data-testid="stDataFrame"] th {
    background: rgba(99,102,241,0.15) !important;
    color: #a5b4fc !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
  }
  [data-testid="stDataFrame"] td { color: #cbd5e1 !important; }

  /* ── Progress bar ─────────────────────────────────────────────────────── */
  [data-testid="stProgress"] > div > div > div {
    background: linear-gradient(90deg, #6366f1, #8b5cf6, #ec4899) !important;
    border-radius: 99px !important;
  }
  [data-testid="stProgress"] > div > div {
    background: rgba(255,255,255,0.07) !important;
    border-radius: 99px !important;
  }

  /* ── Alert / error / info boxes ────────────────────────────────────── */
  [data-testid="stAlert"] {
    border-radius: 10px !important;
    border: none !important;
  }

  /* ── Horizontal rule ────────────────────────────────────────────────── */
  hr {
    border: none !important;
    border-top: 1px solid rgba(99,102,241,0.15) !important;
    margin: 24px 0 !important;
  }

  /* ── Gradient text utility ──────────────────────────────────────────── */
  .gradient-text {
    background: linear-gradient(135deg, #818cf8 0%, #a78bfa 40%, #f472b6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    display: inline-block;
  }

  /* ── Hero header ────────────────────────────────────────────────────── */
  .hero-wrapper {
    text-align: center;
    padding: 48px 0 32px;
    position: relative;
  }
  .hero-title {
    font-size: 3rem;
    font-weight: 800;
    margin: 0 0 12px;
    letter-spacing: -0.5px;
    background: linear-gradient(135deg, #818cf8 0%, #a78bfa 45%, #f472b6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
  }
  .hero-sub {
    color: rgba(148,163,184,0.85) !important;
    font-size: 1.05rem;
    margin: 0;
  }
  .hero-pill {
    display: inline-block;
    background: rgba(99,102,241,0.12);
    border: 1px solid rgba(99,102,241,0.35);
    border-radius: 50px;
    padding: 4px 16px;
    font-size: 0.78rem;
    color: #a5b4fc;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    margin-bottom: 20px;
  }
  .hero-glow {
    position: absolute;
    top: 0; left: 50%;
    transform: translateX(-50%);
    width: 600px; height: 200px;
    background: radial-gradient(ellipse, rgba(99,102,241,0.18) 0%, transparent 70%);
    pointer-events: none;
  }

  /* ── Section headings ───────────────────────────────────────────────── */
  .section-heading {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 1.25rem;
    font-weight: 700;
    color: #e2e8f0;
    margin: 32px 0 16px;
    padding-bottom: 10px;
    border-bottom: 1px solid rgba(99,102,241,0.18);
  }
  .section-heading .step-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 28px; height: 28px;
    border-radius: 8px;
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: #fff;
    font-size: 0.85rem;
    font-weight: 700;
    flex-shrink: 0;
  }

  /* ── Metric cards ───────────────────────────────────────────────────── */
  .metric-card {
    background: rgba(99,102,241,0.07);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 16px;
    padding: 20px;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
  }
  .metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 32px rgba(99,102,241,0.25);
  }
  .metric-value {
    font-size: 2.4rem;
    font-weight: 800;
    margin: 6px 0;
    letter-spacing: -1px;
  }
  .metric-label {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: #64748b;
  }

  /* ── Tier badges ────────────────────────────────────────────────────── */
  .tier-badge {
    display: inline-block;
    padding: 7px 24px;
    border-radius: 50px;
    font-size: 0.95rem;
    font-weight: 700;
    letter-spacing: 0.5px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.2);
  }
  .tier-A {
    background: linear-gradient(90deg, #059669, #10b981);
    color: #fff;
    box-shadow: 0 4px 14px rgba(16,185,129,0.35);
  }
  .tier-B {
    background: linear-gradient(90deg, #d97706, #f59e0b);
    color: #fff;
    box-shadow: 0 4px 14px rgba(245,158,11,0.35);
  }
  .tier-C {
    background: linear-gradient(90deg, #dc2626, #ef4444);
    color: #fff;
    box-shadow: 0 4px 14px rgba(239,68,68,0.3);
  }

  /* ── Score bars ─────────────────────────────────────────────────────── */
  .score-bar-bg {
    background: rgba(255,255,255,0.07);
    border-radius: 99px;
    height: 8px;
    margin: 7px 0 3px;
    overflow: hidden;
  }
  .score-bar-fill {
    height: 8px;
    border-radius: 99px;
    transition: width 0.7s ease;
  }

  /* ── Question cards ─────────────────────────────────────────────────── */
  .question-card {
    background: rgba(99,102,241,0.05);
    border: 1px solid rgba(99,102,241,0.18);
    border-left: 3px solid #6366f1;
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 12px;
    transition: background 0.2s;
  }
  .question-card:hover { background: rgba(99,102,241,0.08); }
  .q-text {
    font-size: 0.95rem;
    font-weight: 600;
    color: #e2e8f0 !important;
    margin-bottom: 7px;
    line-height: 1.5;
  }
  .q-meta { font-size: 0.78rem; color: #64748b !important; }
  .q-rationale {
    font-size: 0.83rem;
    font-style: italic;
    color: #94a3b8 !important;
    margin-top: 7px;
    padding-top: 7px;
    border-top: 1px solid rgba(255,255,255,0.05);
  }

  /* ── Verification badges ─────────────────────────────────────────────── */
  .verify-badge {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 16px;
    border-radius: 50px;
    font-size: 0.82rem;
    font-weight: 600;
  }
  .verify-VERIFIED {
    background: rgba(16,185,129,0.12);
    color: #34d399;
    border: 1px solid rgba(16,185,129,0.35);
  }
  .verify-PARTIALLY_VERIFIED {
    background: rgba(245,158,11,0.12);
    color: #fbbf24;
    border: 1px solid rgba(245,158,11,0.35);
  }
  .verify-SUSPICIOUS {
    background: rgba(239,68,68,0.12);
    color: #f87171;
    border: 1px solid rgba(239,68,68,0.35);
  }
  .verify-UNVERIFIED {
    background: rgba(148,163,184,0.1);
    color: #94a3b8;
    border: 1px solid rgba(148,163,184,0.25);
  }

  /* ── Skill chips ──────────────────────────────────────────────────── */
  .skill-chip {
    display: inline-block;
    background: rgba(99,102,241,0.14);
    border: 1px solid rgba(99,102,241,0.35);
    color: #a5b4fc;
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.76rem;
    margin: 2px;
    font-weight: 500;
    letter-spacing: 0.2px;
  }

  /* ── GitHub stats card ──────────────────────────────────────────────── */
  .gh-stats-card {
    background: rgba(10,10,25,0.6);
    border: 1px solid rgba(99,102,241,0.18);
    border-radius: 10px;
    padding: 12px 14px;
    margin-top: 10px;
    font-size: 0.82rem;
    color: #94a3b8;
    line-height: 1.7;
  }

  /* ── Captions / small text ──────────────────────────────────────────── */
  .stCaption { color: #475569 !important; }

  /* ── Scrollbar ──────────────────────────────────────────────────────── */
  ::-webkit-scrollbar { width: 6px; height: 6px; }
  ::-webkit-scrollbar-track { background: rgba(255,255,255,0.03); }
  ::-webkit-scrollbar-thumb {
    background: rgba(99,102,241,0.4);
    border-radius: 3px;
  }
  ::-webkit-scrollbar-thumb:hover { background: rgba(99,102,241,0.65); }
</style>
""",
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helper rendering functions
# ─────────────────────────────────────────────────────────────────────────────

def _score_color(score: float) -> str:
    if score >= 75:
        return "#10b981"
    elif score >= 50:
        return "#f59e0b"
    else:
        return "#ef4444"


def _render_score_bar(label: str, score: float, explanation: str = ""):
    color = _score_color(score)
    st.markdown(
        f"""
        <div style="margin-bottom:14px;">
          <div style="display:flex;justify-content:space-between;font-size:0.85rem;">
            <span style="font-weight:500;">{label}</span>
            <span style="color:{color};font-weight:700;">{score:.1f}/100</span>
          </div>
          <div class="score-bar-bg">
            <div class="score-bar-fill" style="width:{score}%;background:{color};"></div>
          </div>
          {f'<div style="font-size:0.76rem;opacity:0.65;margin-top:3px;">{explanation[:120]}{"..." if len(explanation)>120 else ""}</div>' if explanation else ""}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_tier_badge(tier: str) -> str:
    label = {"A": "Tier A — Fast-Track", "B": "Tier B — Technical Screen", "C": "Tier C — Needs Evaluation"}
    return f'<span class="tier-badge tier-{tier}">{label.get(tier, tier)}</span>'


def _render_verification_badge(flag: str) -> str:
    labels = {
        "VERIFIED": "Verified",
        "PARTIALLY_VERIFIED": "Partially Verified",
        "SUSPICIOUS": "Suspicious",
        "UNVERIFIED": "Unverified",
    }
    return f'<span class="verify-badge verify-{flag}">{labels.get(flag, flag.replace("_"," "))}</span>'


def _difficulty_color(difficulty: str) -> str:
    return {"easy": "#10b981", "medium": "#f59e0b", "hard": "#ef4444"}.get(difficulty.lower(), "#94a3b8")


def _render_questions(questions):
    if not questions:
        st.info("No interview questions generated.")
        return

    for i, q in enumerate(questions, 1):
        diff_color = _difficulty_color(q.get("difficulty", "medium"))
        category_label = q.get("category", "Technical")

        st.markdown(
            f"""
            <div class="question-card">
              <div class="q-text">Q{i}. {q.get('question','')}</div>
              <div class="q-meta">
                {category_label} &nbsp;&middot;&nbsp;
                <span style="color:{diff_color};">&#9679; {q.get('difficulty','medium').capitalize()}</span>
              </div>
              <div class="q-rationale">{q.get('rationale','')}</div>
              {f"<details><summary style='font-size:0.8rem;opacity:0.7;cursor:pointer;margin-top:8px;'>Answer hints</summary><div style='font-size:0.82rem;margin-top:6px;opacity:0.8;'>{q.get('expected_answer_hints','')}</div></details>" if q.get('expected_answer_hints') else ''}
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_evaluation(eval_data: dict, idx: int):
    """Render a single CandidateEvaluation dict as a rich card."""
    name = eval_data.get("candidate_name", f"Candidate {idx}")
    job = eval_data.get("job_title", "")
    tier = eval_data.get("tier", "C")
    scores = eval_data.get("scores", {})
    composite = scores.get("composite_score", 0)

    with st.expander(
        f"Tier {tier} — {name} ({composite:.1f} pts)",
        expanded=(idx == 0),
    ):
        # --- Header row ---
        col_left, col_right = st.columns([3, 1])
        with col_left:
            st.markdown(f"### {name}")
            st.markdown(f"*Applying for:* **{job}**")
            st.markdown(_render_tier_badge(tier), unsafe_allow_html=True)

        with col_right:
            st.markdown(
                f"""
                <div class="metric-card">
                  <div class="metric-label">Composite Score</div>
                  <div class="metric-value" style="color:{_score_color(composite)};">{composite:.1f}</div>
                  <div class="metric-label">/ 100</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # --- Tier rationale ---
        st.markdown(f"**Decision Rationale:** {eval_data.get('tier_rationale','')}")
        st.markdown(f"**Recommended Action:** `{eval_data.get('recommended_action','')}`")

        st.markdown("---")

        # --- Score breakdown ---
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Score Breakdown")
            dims = [
                ("Exact Match (35%)", "exact_match"),
                ("Semantic Similarity (30%)", "semantic_similarity"),
                ("Achievements (20%)", "achievement_score"),
                ("Ownership (15%)", "ownership_score"),
            ]
            for label, key in dims:
                dim = scores.get(key, {})
                _render_score_bar(label, dim.get("score", 0), dim.get("explanation", ""))

        with c2:
            st.markdown("#### Verification")
            verification = eval_data.get("verification")
            if verification:
                flag = verification.get("overall_authenticity_flag", "UNVERIFIED")
                st.markdown(_render_verification_badge(flag), unsafe_allow_html=True)
                st.markdown("")

                gh_stats = verification.get("github_stats")
                if gh_stats:
                    st.markdown(
                        f"""
                        <div class="gh-stats-card">
                          <b style="color:#a5b4fc;">@{gh_stats.get('username','')}</b><br>
                           {gh_stats.get('public_repos',0)} repos &nbsp;&middot;&nbsp;
                           {gh_stats.get('followers',0)} followers<br>
                           {gh_stats.get('recent_commits_90d',0)} events (last 90d) &nbsp;&middot;&nbsp;
                           {gh_stats.get('account_age_days',0)} days old<br>
                           {', '.join(gh_stats.get('top_languages',[])[:3]) or 'N/A'}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                if verification.get("github_notes"):
                    st.caption(f" {verification['github_notes']}")
                if verification.get("linkedin_notes"):
                    st.caption(f" {verification['linkedin_notes']}")
            else:
                st.info("Verification not run.")

            # --- Matched skills ---
            exact_dim = scores.get("exact_match", {})
            matched = exact_dim.get("matched_items", [])
            if matched:
                st.markdown("#### Matched Skills")
                chips = " ".join(
                    [f'<span class="skill-chip">{s}</span>' for s in matched[:12]]
                )
                st.markdown(chips, unsafe_allow_html=True)

        st.markdown("---")

        # --- Interview questions ---
        st.markdown("#### Tailored Interview Questions")
        questions = eval_data.get("interview_questions", [])
        _render_questions(questions)

        # --- Export ---
        st.markdown("---")
        json_str = json.dumps(eval_data, indent=2, default=str)
        st.download_button(
            label=f"Export {name}'s evaluation as JSON",
            data=json_str,
            file_name=f"{name.replace(' ','_').lower()}_evaluation.json",
            mime="application/json",
            key=f"export_{idx}",
        )


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        '<h2 class="gradient-text">Configuration</h2>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    api_key_input = st.text_input(
        "OpenAI API Key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        help="Your OpenAI API key (sk-...)",
        key="api_key_input",
    )
    if api_key_input and not api_key_input.startswith("your-"):
        os.environ["OPENAI_API_KEY"] = api_key_input

    github_token = st.text_input(
        "GitHub Token (optional)",
        value=os.getenv("GITHUB_TOKEN", ""),
        type="password",
        help="Increases GitHub API rate limit from 60 to 5,000 req/hr",
        key="github_token_input",
    )
    if github_token and not github_token.startswith("your-"):
        os.environ["GITHUB_TOKEN"] = github_token

    st.markdown("---")
    st.markdown("#### Options")
    run_verification = st.toggle("Run Claim Verification", value=True, key="run_verify")
    generate_questions = st.toggle("Generate Interview Questions", value=True, key="gen_questions")

    llm_model = st.selectbox(
        "Scoring LLM",
        ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
        index=0,
        key="llm_model",
    )
    question_model = st.selectbox(
        "Question Generator LLM",
        ["gpt-4o", "gpt-4o-mini"],
        index=0,
        key="q_model",
    )

    st.markdown("---")
    st.markdown(
        """
        <div style="font-size:0.75rem;opacity:0.5;text-align:center;">
          AI Resume Evaluator v1.0<br>
          Built for JanoHealth Assignment 5
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main Page
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    """
    <div class="hero-wrapper">
      <div class="hero-glow"></div>
      <div class="hero-pill">AI-Powered Talent Intelligence</div>
      <h1 class="hero-title">AI Resume Evaluator</h1>
      <p class="hero-sub">
        Multi-dimensional scoring &nbsp;&middot;&nbsp; Semantic skill matching &nbsp;&middot;&nbsp;
        Claim verification &nbsp;&middot;&nbsp; Tailored interview questions
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="section-heading"><span class="step-num">1</span> Add Job Description</div>', unsafe_allow_html=True)
jd_text = st.text_area(
    "Paste the full Job Description below",
    height=260,
    placeholder="""Example:
We are looking for a Senior Backend Engineer to join our Platform team.

Required Skills: Python, FastAPI, PostgreSQL, Redis, Docker, Kubernetes, AWS
Preferred Skills: Kafka, Terraform, Prometheus, GraphQL

Responsibilities:
- Design and build scalable microservices
- Maintain CI/CD pipelines
- Mentor junior engineers

Minimum Experience: 4 years
Domain: HealthTech SaaS""",
    key="jd_input",
)

st.markdown('<div class="section-heading"><span class="step-num">2</span> Upload Resumes (PDF)</div>', unsafe_allow_html=True)
uploaded_files = st.file_uploader(
    "Upload one or more resume PDFs",
    type=["pdf"],
    accept_multiple_files=True,
    key="resume_upload",
)

# Demo mode
st.markdown("---")
st.markdown("#### Or try with a demo candidate")
use_demo = st.checkbox(
    "Use demo resume & JD (no PDF required — good for API key testing)",
    value=False,
    key="use_demo",
)

st.markdown('<div class="section-heading"><span class="step-num">3</span> Evaluate</div>', unsafe_allow_html=True)
run_btn = st.button("Evaluate Candidates", use_container_width=True, key="run_btn")

if run_btn:
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key or api_key.startswith("your-"):
        st.error("Failed Please enter your OpenAI API Key in the sidebar before running.")
        st.stop()

    if not jd_text.strip() and not use_demo:
        st.error("Failed Please paste a Job Description.")
        st.stop()

    if not uploaded_files and not use_demo:
        st.error("Failed Please upload at least one resume PDF.")
        st.stop()

    try:
        from src.pipeline import EvaluationPipeline
        pipeline = EvaluationPipeline(
            llm_model=llm_model,
            question_model=question_model,
            run_verification=run_verification,
            generate_questions=generate_questions,
        )
    except ValueError as e:
        st.error(f"Failed Pipeline initialization failed: {e}")
        st.stop()

    # Build resume sources
    resume_sources: list[tuple[str, Optional[bytes], Optional[str]]] = []

    if use_demo:
        demo_jd = """
Senior Data Engineer — HealthTech Platform Team

Required Skills: Python, Apache Kafka, PostgreSQL, Docker, Kubernetes, dbt, Airflow, AWS
Preferred Skills: Terraform, Spark, Snowflake, Prometheus, DataOps

Responsibilities:
- Design and maintain real-time data pipelines processing 10M+ events/day
- Collaborate with ML engineers to productionise models
- Mentor junior data engineers and define data contracts
- Own the end-to-end reliability of the ingestion layer

Experience: 5+ years | Domain: HealthTech
"""
        demo_resume_text = """
Alex Johnson
alex.johnson@email.com | +1-555-0192
GitHub: https://github.com/alexjohnson | LinkedIn: https://linkedin.com/in/alexjohnson

EXPERIENCE

Senior Data Engineer @ DataStream Inc (2021–2024)
- Led migration of ETL pipelines from Hadoop to Apache Kafka + Flink, reducing latency by 68%
- Architected a real-time patient data ingestion system processing 8M events/day on AWS ECS
- Designed and owned dbt data models serving 15+ downstream teams
- Mentored 4 junior engineers; introduced DataOps practices reducing deployment time by 40%
- Spearheaded migration to Kubernetes, cutting infrastructure costs by $120K/year

Data Engineer @ HealthMetrics Ltd (2019–2021)
- Built Airflow DAGs for clinical data transformation (50+ pipelines)
- Created PostgreSQL schemas for HIPAA-compliant patient records
- Implemented Docker-based local dev environment adopted by entire team

SKILLS
Python, Apache Kafka, AWS Kinesis, PostgreSQL, MySQL, Docker, Kubernetes, dbt, Airflow,
Terraform, Spark, Git, GitHub Actions, Prometheus, Grafana, FastAPI, Redis

EDUCATION
B.Sc. Computer Science — University of Toronto (2019)

ACHIEVEMENTS
- Reduced data pipeline latency by 68% via Kafka migration
- Saved $120K/year in infrastructure costs after Kubernetes adoption
- Grew data platform from 1M to 8M events/day in 18 months
- Reduced deployment cycle from 2 weeks to 3 days with DataOps practices
"""
        if not jd_text.strip():
            jd_text = demo_jd
        resume_sources.append(("Alex Johnson (Demo)", None, demo_resume_text))

    for f in uploaded_files:
        resume_sources.append((f.name, f.read(), None))

    # ── Run evaluations ──────────────────────────────────────────────────
    results: list[dict] = []
    st.markdown("---")
    st.markdown("##  Results")

    for i, (source_name, pdf_bytes, text) in enumerate(resume_sources):
        st.markdown(f"### Evaluating: `{source_name}`")
        progress_bar = st.progress(0)
        status_text = st.empty()

        def _callback(msg: str, pct: int, _pb=progress_bar, _st=status_text):
            _pb.progress(pct)
            _st.markdown(f"<span style='opacity:0.7;font-size:0.85rem;'>Processing {msg}</span>", unsafe_allow_html=True)

        try:
            evaluation = pipeline.run(
                jd_text=jd_text,
                resume_pdf_bytes=pdf_bytes,
                resume_text=text,
                progress_callback=_callback,
            )
            progress_bar.progress(100)
            status_text.markdown(
                "<span style='color:#10b981;font-size:0.85rem;'>Complete Complete</span>",
                unsafe_allow_html=True,
            )
            results.append(evaluation.model_dump())
        except Exception as exc:
            progress_bar.empty()
            status_text.empty()
            st.error(f"Failed Failed to evaluate `{source_name}`: {exc}")
            import traceback
            with st.expander("Error details"):
                st.code(traceback.format_exc())

    # ── Render results ───────────────────────────────────────────────────
    if results:
        # Summary table
        st.markdown("### Candidate Rankings")
        sorted_results = sorted(results, key=lambda r: r["scores"]["composite_score"], reverse=True)

        table_rows = []
        for rank, r in enumerate(sorted_results, 1):
            tier = r["tier"]
            score = r["scores"]["composite_score"]
            medal = f"#{rank}"
            table_rows.append({
                "Rank": medal,
                "Candidate": r["candidate_name"],
                "Composite Score": f"{score:.1f}/100",
                "Tier": f"{'[A]' if tier=='A' else '[B]' if tier=='B' else '[C]'} Tier {tier}",
                "Verification": r.get("verification", {}).get("overall_authenticity_flag", "N/A") if r.get("verification") else "N/A",
            })

        import pandas as pd
        df = pd.DataFrame(table_rows)
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("###  Detailed Evaluations")
        for idx, eval_data in enumerate(sorted_results):
            _render_evaluation(eval_data, idx)

        # ── Bulk export ──────────────────────────────────────────────────
        st.markdown("---")
        all_json = json.dumps(sorted_results, indent=2, default=str)
        st.download_button(
            label="Export All Results as JSON",
            data=all_json,
            file_name="all_evaluations.json",
            mime="application/json",
            key="export_all",
        )
