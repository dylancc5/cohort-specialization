"""Single-turn query expansion using LiteLLM."""

from __future__ import annotations

import structlog

logger = structlog.get_logger(__name__)

# Clinical abbreviation expansions used in mock mode
_ABBREVIATIONS: dict[str, str] = {
    "TBI": "traumatic brain injury",
    "mTBI": "mild traumatic brain injury",
    "NCD": "neurocognitive disorder",
    "WMI": "working memory index",
    "PSI": "processing speed index",
    "WAIS": "Wechsler Adult Intelligence Scale",
    "WMS": "Wechsler Memory Scale",
    "PTSD": "post-traumatic stress disorder",
    "MDD": "major depressive disorder",
    "PCS": "post-concussion syndrome",
}

_CLINICAL_SYNONYMS: dict[str, list[str]] = {
    "working memory": ["short-term memory", "verbal working memory", "WMI"],
    "processing speed": ["cognitive speed", "psychomotor speed", "PSI"],
    "traumatic brain injury": ["concussion", "head trauma", "TBI"],
    "depression": ["major depressive disorder", "MDD", "depressive symptoms"],
    "cognitive deficit": ["neurocognitive impairment", "cognitive decline", "neuropsychological deficit"],
}


class QueryRefiner:
    """
    Expand a clinical query into multiple refined sub-queries for better recall.
    Uses a single LLM call (not multi-turn) — multi-turn is a future enhancement.
    """

    def __init__(self, model_id: str = "gpt-4o-mini", mock_mode: bool = True):
        self._model_id = model_id
        self._mock_mode = mock_mode

    async def refine(self, query: str, domain: str, n_variants: int = 3) -> list[str]:
        """
        Return n_variants refined versions of the query.
        In mock_mode, return simple rule-based expansions without LLM call.
        """
        if self._mock_mode:
            return self._mock_expand(query, n_variants)

        import litellm

        prompt = (
            f"You are a clinical {domain} expert. Generate {n_variants} refined search queries "
            f"for the following clinical question. Each query should use different terminology or "
            f"perspective to improve recall. Return one query per line, no numbering.\n\n"
            f"Original query: {query}"
        )
        response = await litellm.acompletion(
            model=self._model_id,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0.5,
        )
        lines = [
            line.strip()
            for line in response.choices[0].message.content.strip().splitlines()
            if line.strip()
        ]
        variants = lines[:n_variants]
        if len(variants) < n_variants:
            variants += self._mock_expand(query, n_variants - len(variants))
        logger.debug("refined query", original=query, variants=len(variants))
        return variants

    def _mock_expand(self, query: str, n: int) -> list[str]:
        """Rule-based expansion: add clinical synonyms, expand abbreviations."""
        expanded = query
        for abbrev, full in _ABBREVIATIONS.items():
            if abbrev in expanded:
                expanded = expanded.replace(abbrev, full)

        variants = [query]  # always include original

        # Synonym-based expansion
        for term, synonyms in _CLINICAL_SYNONYMS.items():
            if term.lower() in query.lower():
                for syn in synonyms[:2]:
                    candidate = query.lower().replace(term.lower(), syn)
                    if candidate not in variants:
                        variants.append(candidate)
                    if len(variants) >= n:
                        break
            if len(variants) >= n:
                break

        # Abbreviation-expanded variant
        if expanded != query and len(variants) < n:
            variants.append(expanded)

        # Domain-prefixed variant
        if len(variants) < n:
            variants.append(f"clinical neuropsychology {query}")

        return variants[:n]
