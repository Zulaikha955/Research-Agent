"""Save research reports to the reports/ directory."""

import re
from datetime import datetime, timezone
from pathlib import Path

REPORTS_DIR = Path(__file__).resolve().parents[2] / "reports"


def _slugify(text: str) -> str:
    slug = re.sub(r"[^\w\s-]", "", text.lower())
    slug = re.sub(r"[\s_-]+", "-", slug).strip("-")
    return slug[:60] or "report"


def save_report(title: str, content: str) -> str:
    """Write a markdown report and return the saved file path."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    filename = f"{timestamp}-{_slugify(title)}.md"
    path = REPORTS_DIR / filename

    body = f"# {title}\n\n_Generated: {datetime.now(timezone.utc).isoformat()}_\n\n{content.strip()}\n"
    path.write_text(body, encoding="utf-8")
    return str(path)
