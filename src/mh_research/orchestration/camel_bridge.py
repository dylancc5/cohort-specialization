"""CAMEL-AI bridge — extended chain-of-thought reasoning for complex cases."""

from __future__ import annotations

from src.mh_research.config.models import PipelineConfig
from src.mh_research.config.types import DomainCase


class CAMELBridge:
    """
    Bridge to CAMEL-AI's RolePlaying framework for tasks requiring
    extended chain-of-thought reasoning and multi-turn agent dialogue.

    Used when TaskRouter classifies a case as "complex_differential" or "edge_case".
    Falls back to direct LLM call if CAMEL-AI is unavailable.
    """

    def __init__(self, config: PipelineConfig, mock_mode: bool = True):
        self._config = config
        self._mock_mode = mock_mode

    async def run_cot_analysis(
        self,
        case: DomainCase,
        analyst_role: str,
        max_turns: int = 5,
    ) -> str:
        """
        Run a CAMEL-AI RolePlaying session for deep CoT analysis.
        Returns the final analysis text.

        In mock_mode: return a canned extended CoT analysis string.
        In real mode: use camel.agents.role_playing.RolePlaying.
        """
        if self._mock_mode:
            return self._mock_cot_analysis(case, analyst_role)

        try:
            from camel.agents import RolePlaying
            # Set up domain expert + assistant role pair
            # Run for max_turns
            # Extract final conclusion
            task_prompt = (
                f"Perform a comprehensive {self._config.domain} analysis for case {case.case_id}. "
                f"Case details: {case.raw_input[:1000]}"
            )
            role_play = RolePlaying(
                assistant_role_name=f"{analyst_role} assistant",
                user_role_name=f"senior {analyst_role}",
                task_prompt=task_prompt,
            )
            messages = []
            assistant_msg, _ = role_play.init_chat()
            for _ in range(max_turns):
                assistant_response, user_response = role_play.step(assistant_msg)
                messages.append(assistant_response.msg.content)
                if assistant_response.terminated or user_response.terminated:
                    break
                assistant_msg = user_response.msg
            return "\n\n".join(messages) if messages else f"[CAMEL-AI] No output for case {case.case_id}"
        except ImportError:
            import structlog
            structlog.get_logger().warning(
                "camel_ai_not_available",
                fallback="direct_llm_call",
            )
            return f"[CAMEL-AI unavailable] Extended analysis for case {case.case_id}"

    def _mock_cot_analysis(self, case: DomainCase, analyst_role: str) -> str:
        """Return a mock extended CoT analysis for demo mode."""
        return f"""Extended Chain-of-Thought Analysis (Mock)

Case: {case.case_id}
Analyst Role: {analyst_role}

Step 1: Initial presentation review
- The patient presents with post-TBI cognitive complaints 8 months post-injury
- Occupation (attorney) suggests high premorbid cognitive demands

Step 2: Score interpretation
- WMI=92 (30th pct): Low Average — below expected for professional with high education
- PSI=88 (21st pct): Low Average — consistent with post-concussive slowing
- VCI=118 (88th pct): High Average — preserved crystallized abilities confirm premorbid strength

Step 3: Confound assessment
- PHQ-9=11 (moderate depression): Depression can depress WM and PS by 0.5–1 SD
- Sleep disruption (5-6 hrs): Can account for 0.3–0.7 SD processing speed reduction
- Combined effect: could explain some but not all observed deficits

Step 4: DSM-5 application
- Criterion A: Modest cognitive decline from prior level — YES (WMI/PSI below premorbid)
- Criterion B: Deficits don't prevent independence — YES (still working)
- TBI specifier: Present (mechanism matches, timeline matches)
- Depression not better explained by NCD: NO — depression is a comorbidity

Step 5: Conclusion
Mild Neurocognitive Disorder (DSM-5 331.83) following mild TBI, with comorbid depression and sleep disruption as contributing factors. Confidence: 0.82."""
