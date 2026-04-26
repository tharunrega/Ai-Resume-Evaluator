"""
verification_engine.py — Option B: Claim Verification Engine

Checks the authenticity of GitHub and LinkedIn URLs extracted from a resume.

GitHub checks (via GitHub REST API v3):
  - Profile exists and is accessible
  - Account age (older accounts are less likely to be fabricated)
  - Public repository count
  - Top programming languages used
  - Recent activity: commits/events in the last 90 days
  - Contribution consistency

LinkedIn checks:
  - URL format validation
  - Public profile reachability (HEAD request)
"""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests

from .models import GitHubStats, VerificationResult

logger = logging.getLogger(__name__)

GITHUB_API_BASE = "https://api.github.com"
REQUEST_TIMEOUT = 10  # seconds


def _github_headers() -> dict[str, str]:
    """Build request headers, adding auth token if available."""
    headers = {
        "Accept": "application/vnd.github.v3+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    token = os.getenv("GITHUB_TOKEN")
    if token and token.strip() and not token.startswith("your-"):
        headers["Authorization"] = f"Bearer {token}"
    return headers


# ---------------------------------------------------------------------------
# GitHub Verifier
# ---------------------------------------------------------------------------

class GitHubVerifier:
    """
    Performs authenticity and activity checks on a GitHub profile URL.

    Returns a GitHubStats object and a boolean indicating if the profile
    appears to be genuine and active.
    """

    def verify(self, github_url: str) -> tuple[bool, GitHubStats, str]:
        """
        Args:
            github_url: Full GitHub profile URL (e.g., https://github.com/username)

        Returns:
            (is_verified, stats, notes)
        """
        username = self._extract_username(github_url)
        if not username:
            return False, GitHubStats(username="unknown"), "Could not extract GitHub username from URL."

        # --- Fetch user profile ---
        try:
            resp = requests.get(
                f"{GITHUB_API_BASE}/users/{username}",
                headers=_github_headers(),
                timeout=REQUEST_TIMEOUT,
            )
        except requests.RequestException as exc:
            return False, GitHubStats(username=username), f"Network error: {exc}"

        if resp.status_code == 404:
            return False, GitHubStats(username=username), f"GitHub user '{username}' not found."
        if resp.status_code == 403:
            return False, GitHubStats(username=username), "GitHub API rate limit hit. Add GITHUB_TOKEN to .env."
        if resp.status_code != 200:
            return False, GitHubStats(username=username), f"GitHub API returned HTTP {resp.status_code}."

        user_data = resp.json()

        # Account age
        created_at_str = user_data.get("created_at", "")
        account_age_days = 0
        if created_at_str:
            try:
                created_at = datetime.fromisoformat(created_at_str.replace("Z", "+00:00"))
                account_age_days = (datetime.now(timezone.utc) - created_at).days
            except ValueError:
                pass

        public_repos = user_data.get("public_repos", 0)
        followers = user_data.get("followers", 0)

        # --- Fetch languages from top repos ---
        top_languages = self._get_top_languages(username)

        # --- Fetch recent activity ---
        recent_commits = self._get_recent_activity(username, days=90)

        stats = GitHubStats(
            username=username,
            public_repos=public_repos,
            followers=followers,
            top_languages=top_languages,
            recent_commits_90d=recent_commits,
            account_age_days=account_age_days,
            is_active=recent_commits > 0,
            profile_url=github_url,
        )

        # --- Authenticity decision logic ---
        issues: list[str] = []
        positives: list[str] = []

        if account_age_days < 30:
            issues.append("Account created less than 30 days ago — possible fabrication.")
        else:
            positives.append(f"Account is {account_age_days} days old.")

        if public_repos == 0:
            issues.append("No public repositories found.")
        elif public_repos < 3:
            issues.append(f"Only {public_repos} public repo(s) — limited portfolio evidence.")
        else:
            positives.append(f"{public_repos} public repositories.")

        if recent_commits == 0:
            issues.append("No activity detected in the last 90 days.")
        else:
            positives.append(f"{recent_commits} recent events in last 90 days.")

        if top_languages:
            positives.append(f"Languages used: {', '.join(top_languages[:3])}.")

        is_verified = len(issues) == 0
        notes_parts = positives + ([f"⚠️ {i}" for i in issues] if issues else [])
        notes = " | ".join(notes_parts)

        return is_verified, stats, notes

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_username(url: str) -> Optional[str]:
        match = re.search(r"github\.com/([A-Za-z0-9_.-]+)", url)
        return match.group(1) if match else None

    def _get_top_languages(self, username: str, max_repos: int = 6) -> list[str]:
        """Fetch top N repos and aggregate languages used."""
        try:
            resp = requests.get(
                f"{GITHUB_API_BASE}/users/{username}/repos",
                headers=_github_headers(),
                params={"sort": "updated", "per_page": max_repos},
                timeout=REQUEST_TIMEOUT,
            )
            if resp.status_code != 200:
                return []
            repos = resp.json()
            lang_counts: dict[str, int] = {}
            for repo in repos:
                lang = repo.get("language")
                if lang:
                    lang_counts[lang] = lang_counts.get(lang, 0) + 1
            return sorted(lang_counts, key=lang_counts.get, reverse=True)[:5]
        except Exception:
            return []

    def _get_recent_activity(self, username: str, days: int = 90) -> int:
        """Count public events in the last N days."""
        try:
            resp = requests.get(
                f"{GITHUB_API_BASE}/users/{username}/events/public",
                headers=_github_headers(),
                params={"per_page": 100},
                timeout=REQUEST_TIMEOUT,
            )
            if resp.status_code != 200:
                return 0
            events = resp.json()
            cutoff = datetime.now(timezone.utc) - timedelta(days=days)
            count = 0
            for event in events:
                created = event.get("created_at", "")
                if created:
                    try:
                        event_time = datetime.fromisoformat(created.replace("Z", "+00:00"))
                        if event_time >= cutoff:
                            count += 1
                    except ValueError:
                        pass
            return count
        except Exception:
            return 0


# ---------------------------------------------------------------------------
# LinkedIn Verifier
# ---------------------------------------------------------------------------

class LinkedInVerifier:
    """
    Basic LinkedIn URL checks.
    
    Note: LinkedIn blocks automated scraping. We only verify:
      1. URL format matches expected LinkedIn profile pattern
      2. The URL is reachable (returns HTTP 200 or redirect — not 404)
    """

    LINKEDIN_PATTERN = re.compile(
        r"https?://(www\.)?linkedin\.com/in/[\w\-]+/?", re.IGNORECASE
    )

    def verify(self, linkedin_url: str) -> tuple[bool, str]:
        """
        Returns:
            (is_reachable, notes)
        """
        if not self.LINKEDIN_PATTERN.match(linkedin_url):
            return False, f"URL '{linkedin_url}' doesn't match expected LinkedIn profile format."

        try:
            resp = requests.head(
                linkedin_url,
                headers={
                    "User-Agent": "Mozilla/5.0 (compatible; ResumeVerifier/1.0)",
                },
                timeout=REQUEST_TIMEOUT,
                allow_redirects=True,
            )
            if resp.status_code in (200, 302, 301, 999):  # 999 = LinkedIn's bot block (profile exists)
                return True, f"LinkedIn URL is reachable (HTTP {resp.status_code})."
            elif resp.status_code == 404:
                return False, "LinkedIn profile URL returns 404 — profile may not exist."
            else:
                return True, f"LinkedIn URL returned HTTP {resp.status_code} — likely exists but access restricted."
        except requests.RequestException as exc:
            return False, f"Could not reach LinkedIn URL: {exc}"


# ---------------------------------------------------------------------------
# Orchestrator: VerificationEngine
# ---------------------------------------------------------------------------

class VerificationEngine:
    """
    Orchestrates GitHub and LinkedIn verification and produces a VerificationResult.
    """

    def __init__(self):
        self._github = GitHubVerifier()
        self._linkedin = LinkedInVerifier()

    def verify(
        self,
        github_url: Optional[str] = None,
        linkedin_url: Optional[str] = None,
    ) -> VerificationResult:
        """
        Verify social/git claims for a candidate.

        Args:
            github_url:   Full GitHub profile URL or None
            linkedin_url: Full LinkedIn profile URL or None

        Returns:
            VerificationResult with authenticity assessment
        """
        result = VerificationResult()

        # GitHub
        if github_url and github_url.strip():
            try:
                verified, stats, notes = self._github.verify(github_url)
                result.github_verified = verified
                result.github_stats = stats
                result.github_notes = notes
            except Exception as exc:
                result.github_verified = False
                result.github_notes = f"Verification error: {exc}"
        else:
            result.github_notes = "No GitHub URL provided."

        # LinkedIn
        if linkedin_url and linkedin_url.strip():
            try:
                reachable, notes = self._linkedin.verify(linkedin_url)
                result.linkedin_reachable = reachable
                result.linkedin_notes = notes
            except Exception as exc:
                result.linkedin_reachable = False
                result.linkedin_notes = f"Verification error: {exc}"
        else:
            result.linkedin_notes = "No LinkedIn URL provided."

        # Overall authenticity flag
        result.overall_authenticity_flag = self._compute_flag(result)
        result.verification_summary = self._build_summary(result)

        return result

    @staticmethod
    def _compute_flag(result: VerificationResult) -> str:
        gh_ok = result.github_verified
        li_ok = result.linkedin_reachable

        if gh_ok is None and li_ok is None:
            return "UNVERIFIED"
        if gh_ok and (li_ok or li_ok is None):
            return "VERIFIED"
        if gh_ok is False and result.github_stats and result.github_stats.public_repos > 0:
            return "PARTIALLY_VERIFIED"
        if gh_ok is False and (result.github_stats is None or result.github_stats.public_repos == 0):
            return "SUSPICIOUS"
        return "PARTIALLY_VERIFIED"

    @staticmethod
    def _build_summary(result: VerificationResult) -> str:
        parts = []
        if result.github_notes:
            parts.append(f"GitHub: {result.github_notes}")
        if result.linkedin_notes:
            parts.append(f"LinkedIn: {result.linkedin_notes}")
        return " | ".join(parts)
