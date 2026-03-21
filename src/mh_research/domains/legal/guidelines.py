"""Legal contract review guidelines and standard clause library."""

# Risk classification thresholds
RISK_THRESHOLDS = {
    "liability_cap": {
        "high_risk": "< 1x contract value",
        "medium_risk": "1-3x contract value",
        "low_risk": "> 3x contract value",
    },
    "indemnification": {
        "high_risk": "unlimited indemnification",
        "medium_risk": "indemnification without carve-outs",
        "low_risk": "indemnification with mutual carve-outs",
    },
}

# Market-standard clause library (what "normal" looks like)
MARKET_STANDARD_CLAUSES = {
    "payment_terms": "Net 30 from invoice date",
    "ip_ownership": "Work-for-hire with license-back for contractor IP",
    "confidentiality_term": "During agreement + 3 years post-termination",
    "limitation_of_liability": "Mutual cap at 12 months of fees",
    "termination_for_convenience": "30-90 days written notice",
    "governing_law": "State of incorporation of customer or vendor",
    "dispute_resolution": "Binding arbitration (AAA rules) or litigation",
}

# Red flag clause patterns
RED_FLAGS = [
    "unlimited liability",
    "perpetual license to all IP",
    "unilateral termination without notice",
    "automatic renewal without notice",
    "broad IP assignment covering pre-existing IP",
    "no limitation of liability",
    "personal guarantee",
    "cross-default provisions",
]


def classify_risk_level(clause_text: str) -> str:
    """Classify a clause as low/medium/high/critical based on pattern matching."""
    clause_lower = clause_text.lower()
    if any(flag in clause_lower for flag in RED_FLAGS):
        return "critical"
    if any(
        keyword in clause_lower
        for keyword in ["indemnif", "unlimited", "perpetual", "irrevocable"]
    ):
        return "high"
    if any(
        keyword in clause_lower
        for keyword in ["penalty", "liquidated damages", "non-compete"]
    ):
        return "medium"
    return "low"


def is_market_standard(clause_type: str, clause_text: str) -> bool:
    """Check if a clause matches market standard language."""
    standard = MARKET_STANDARD_CLAUSES.get(clause_type, "")
    # Simple keyword presence check; production would use semantic similarity
    return bool(standard) and any(
        kw in clause_text.lower() for kw in standard.lower().split()
    )
