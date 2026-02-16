"""
Clinical reference constants for neuropsychological evaluation.
Pure data module — no classes, no Pydantic.
"""

# DSM-5-TR Neurocognitive Disorders  # noqa: E501
DSM5_NEUROCOGNITIVE = {  # noqa: E501
    "major_neurocognitive_disorder": {
        "code": "331.83 / F02",
        "criteria_A": "Evidence of significant cognitive decline from a previous level of performance in one or more cognitive domains (complex attention, executive function, learning and memory, language, perceptual-motor, or social cognition) based on: (1) Concern of the individual, a knowledgeable informant, or the clinician that there has been a significant decline in cognitive function; and (2) A substantial impairment in cognitive performance, preferably documented by standardized neuropsychological testing.",
        "criteria_B": "The cognitive deficits interfere with independence in everyday activities (i.e., at a minimum, requiring assistance with complex instrumental activities of daily living such as paying bills or managing medications).",
        "criteria_C": "The cognitive deficits do not occur exclusively in the context of a delirium.",
        "criteria_D": "The cognitive deficits are not better explained by another mental disorder.",
    },
    "mild_neurocognitive_disorder": {
        "code": "331.83 / G31.84",
        "criteria_A": "Evidence of modest cognitive decline from a previous level of performance in one or more cognitive domains (complex attention, executive function, learning and memory, language, perceptual-motor, or social cognition) based on: (1) Concern of the individual, a knowledgeable informant, or the clinician that there has been a mild decline in cognitive function; and (2) A modest impairment in cognitive performance, preferably documented by standardized neuropsychological testing.",
        "criteria_B": "The cognitive deficits do not interfere with independence in everyday activities (i.e., complex instrumental activities of daily living such as paying bills or managing medications are preserved, but greater effort, compensatory strategies, or accommodation may be required).",
        "criteria_C": "The cognitive deficits do not occur exclusively in the context of a delirium.",
        "criteria_D": "The cognitive deficits are not better explained by another mental disorder.",
    },
    "tbi_specifier": {
        "code": ".02",
        "criteria": "The disturbance is the direct pathophysiological consequence of a traumatic brain injury, i.e., an impact to the head or other mechanisms of rapid movement or displacement of the brain within the skull, with one or more of the following: loss of consciousness, posttraumatic amnesia, disorientation and confusion, neurological signs (e.g., neuroimaging demonstrating injury; a new onset of seizures; a marked worsening of a preexisting seizure disorder; visual field cuts; anosmia; hemiplegia).",
    },
}

# WAIS-IV Index Score Interpretation
WAIS_IV_INTERPRETATION = {  # noqa: E501
    "percentile_ranges": {
        "extremely_low": (None, 2),
        "borderline": (2, 9),
        "low_average": (9, 25),
        "average": (25, 75),
        "high_average": (75, 91),
        "superior": (91, 98),
        "very_superior": (98, None),
    },
    "index_abbreviations": {
        "FSIQ": "Full Scale IQ",
        "VCI": "Verbal Comprehension Index",
        "PRI": "Perceptual Reasoning Index",
        "WMI": "Working Memory Index",
        "PSI": "Processing Speed Index",
    },
    "tbi_sensitive_indices": ["WMI", "PSI"],  # Most commonly impaired in TBI
}

# WMS-IV Memory Index Interpretation
WMS_IV_INTERPRETATION = {  # noqa: E501
    "index_abbreviations": {
        "AMI": "Auditory Memory Index",
        "VMI": "Visual Memory Index",
        "IMI": "Immediate Memory Index",
        "DMI": "Delayed Memory Index",
    },
}

# Standard score classification (applies to WAIS, WMS, and other standardized tests)
STANDARD_SCORE_CLASSIFICATIONS = {  # noqa: E501
    range(130, 200): "Extremely High",
    range(120, 130): "Very High",
    range(110, 120): "High Average",
    range(90, 110): "Average",
    range(80, 90): "Low Average",
    range(70, 80): "Borderline",
    range(0, 70): "Extremely Low",
}

# Recommended report sections per APA neuropsychology reporting guidelines
APA_REQUIRED_REPORT_SECTIONS = [
    "referral_reason",
    "background_history",
    "behavioral_observations",
    "tests_administered",
    "cognitive_functioning",
    "memory_functioning",
    "language_functioning",
    "attention_executive",
    "emotional_behavioral",
    "diagnostic_impressions",
    "recommendations",
]

# Post-concussion syndrome / mild TBI typical deficit pattern
MILD_TBI_TYPICAL_PROFILE = {  # noqa: E501
    "commonly_impaired": ["WMI", "PSI", "TMT_B", "verbal_fluency"],
    "typically_preserved": ["VCI", "crystallized_knowledge", "remote_memory"],
    "variable": ["PRI", "AMI", "VMI"],
    "confounds_to_consider": ["depression", "anxiety", "sleep_disruption", "pain", "effort"],
    "expected_recovery": "Most deficits resolve within 3–12 months; persistent deficits >12mo warrant further workup",
}

# Trail Making Test normative ranges (age-corrected, approximate)
TMT_NORMS = {
    "Part_A_avg_seconds": 29,
    "Part_B_avg_seconds": 75,
    "B_over_A_ratio_normal_max": 3.0,  # B/A ratio >3 suggests executive dysfunction
}


def classify_standard_score(score: int) -> str:
    """Return classification label for a standard score (mean=100, SD=15)."""
    for range_, label in STANDARD_SCORE_CLASSIFICATIONS.items():
        if score in range_:
            return label
    return "Unknown"


def interpret_percentile(percentile: float) -> str:
    """Return descriptive label for a percentile rank."""
    for (low, high), label in WAIS_IV_INTERPRETATION["percentile_ranges"].items():
        low_ok = low is None or percentile >= low
        high_ok = high is None or percentile < high
        if low_ok and high_ok:
            return label
    return "Unknown"
