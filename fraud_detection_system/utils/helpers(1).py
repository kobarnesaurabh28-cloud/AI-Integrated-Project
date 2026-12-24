"""Shared helper utilities for risk classification, formatting, and UI styling."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import uuid

import pandas as pd

from utils.config import (
    DEFAULT_HIGH_THRESHOLD,
    DEFAULT_LOW_THRESHOLD,
    LOW_CONFIDENCE_THRESHOLD,
    OPTIONAL_DATE_COLUMNS,
)


def classify_risk(
    probability: float,
    low_threshold: float = DEFAULT_LOW_THRESHOLD,
    high_threshold: float = DEFAULT_HIGH_THRESHOLD,
) -> tuple[str, str, float, bool]:
    """Map a fraud probability score to prediction label, risk level, confidence, and low-confidence flag.

    Thresholds:
        - probability < low_threshold -> ("Legitimate", "Low Risk")
        - low_threshold <= probability < high_threshold -> ("Suspicious", "Medium Risk")
        - probability >= high_threshold -> ("Potentially Fraudulent", "High Risk")
    """
    prob = float(max(0.0, min(1.0, probability)))
    if not (0.0 < low_threshold < high_threshold < 1.0):
        raise ValueError(
            f"Invalid thresholds: require 0 < low_threshold ({low_threshold}) < high_threshold ({high_threshold}) < 1."
        )

    if prob < low_threshold:
        predicted_class = "Legitimate"
        risk_level = "Low Risk"
    elif prob < high_threshold:
        predicted_class = "Suspicious"
        risk_level = "Medium Risk"
    else:
        predicted_class = "Potentially Fraudulent"
        risk_level = "High Risk"

    confidence_score = abs(prob - 0.5) * 2.0
    near_low_boundary = abs(prob - low_threshold) <= 0.05
    near_high_boundary = abs(prob - high_threshold) <= 0.05
    is_low_confidence = (
        risk_level == "Medium Risk"
        or confidence_score < LOW_CONFIDENCE_THRESHOLD
        or near_low_boundary
        or near_high_boundary
    )
    return predicted_class, risk_level, round(confidence_score, 4), bool(is_low_confidence)


def generate_transaction_id(prefix: str = "TXN") -> str:
    """Create a non-sensitive unique identifier for a scored transaction."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    suffix = uuid.uuid4().hex[:6].upper()
    return f"{prefix}-{stamp}-{suffix}"


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def format_currency(value: float) -> str:
    """Format numeric monetary values cleanly."""
    return f"${value:,.2f}"


def format_percentage(value: float) -> str:
    """Format ratio in [0, 1] as a percentage string."""
    return f"{value * 100:.2f}%"


def extract_optional_timestamp(df: pd.DataFrame) -> Optional[pd.Series]:
    """Extract and parse an optional date/timestamp column if present and valid."""
    for col in OPTIONAL_DATE_COLUMNS:
        if col in df.columns:
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().sum() > 0:
                return parsed
    return None


def get_risk_badge_html(risk_level: str) -> str:
    """Return an HTML pill badge styled for the fintech dark-navy theme."""
    badge_map = {
        "Low Risk": ("badge-low", "Low Risk"),
        "Medium Risk": ("badge-medium", "Medium Risk"),
        "High Risk": ("badge-high", "High Risk"),
        "Legitimate": ("badge-low", "Legitimate"),
        "Suspicious": ("badge-medium", "Suspicious"),
        "Potentially Fraudulent": ("badge-high", "Potentially Fraudulent"),
    }
    css_class, text = badge_map.get(risk_level, ("badge-neutral", risk_level))
    return f'<span class="risk-badge {css_class}">{text}</span>'


def load_css(css_path: Path) -> str:
    """Read custom CSS file safely."""
    if css_path.exists():
        return css_path.read_text(encoding="utf-8")
    return ""
