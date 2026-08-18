"""Small deterministic helpers, kept separate from the rules engine for clarity."""
from datetime import datetime
from typing import Optional


def compute_employment_years(joining_date: Optional[str], as_of: Optional[datetime] = None) -> Optional[float]:
    """
    Parses a dd/mm/yyyy joining_date (as produced by the OCR/RAG-1 pipeline)
    and returns years of service. Returns None (never guesses) on any
    parse failure or missing input.
    """
    if not joining_date:
        return None
    as_of = as_of or datetime.utcnow()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            dt = datetime.strptime(joining_date, fmt)
            days = (as_of - dt).days
            if days < 0:
                return None
            return round(days / 365.25, 2)
        except ValueError:
            continue
    return None
