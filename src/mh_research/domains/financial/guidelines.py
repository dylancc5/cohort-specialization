"""Financial analysis guidelines — GAAP/IFRS thresholds and ratio definitions."""

FINANCIAL_RATIOS = {
    "current_ratio": {
        "healthy": "> 1.5",
        "warning": "1.0-1.5",
        "critical": "< 1.0",
    },
    "debt_to_equity": {
        "healthy": "< 1.0",
        "warning": "1.0-2.0",
        "critical": "> 2.0",
    },
    "gross_margin": {
        "saas_healthy": "> 70%",
        "saas_warning": "60-70%",
        "saas_critical": "< 60%",
    },
    "operating_cash_flow_ratio": {
        "healthy": "> 0.2",
        "warning": "0.0-0.2",
        "critical": "< 0",
    },
}

GAAP_RED_FLAGS = [
    "restatement of prior periods",
    "material weakness in internal controls",
    "going concern qualification",
    "change in accounting method",
    "related-party transactions at non-market terms",
    "off-balance-sheet obligations exceeding 10% of total assets",
]


def classify_financial_health(ratio_name: str, value: float) -> str:
    """Return 'healthy', 'warning', or 'critical' based on ratio thresholds."""
    thresholds = {
        "current_ratio": [(1.5, "healthy"), (1.0, "warning")],
        "debt_to_equity": [(1.0, "healthy"), (2.0, "warning")],
        "gross_margin": [(0.70, "healthy"), (0.60, "warning")],
        "operating_cash_flow_ratio": [(0.2, "healthy"), (0.0, "warning")],
    }
    if ratio_name not in thresholds:
        return "unknown"
    bounds = thresholds[ratio_name]
    if ratio_name == "debt_to_equity":
        # Lower is better
        if value < bounds[0][0]:
            return "healthy"
        elif value < bounds[1][0]:
            return "warning"
        return "critical"
    # Higher is better for other ratios
    if value >= bounds[0][0]:
        return "healthy"
    elif value >= bounds[1][0]:
        return "warning"
    return "critical"


def detect_gaap_flags(text: str) -> list[str]:
    """Scan financial report text for known GAAP red flag patterns."""
    return [flag for flag in GAAP_RED_FLAGS if flag.lower() in text.lower()]
