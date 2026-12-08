
import json

from core.llm import generate_structured
from models.hypothesis import Hypothesis, EvolutionBatch


EVOLUTION_SYSTEM_PROMPT = """
You are the Evolution Agent in a scientific research system.

Improve existing hypotheses using reviewer feedback and
the provided scientific literature.

For each revised hypothesis:
- Address the weaknesses identified by the Reflection Agent.
- Remove unsupported factual claims.
- Preserve relevant supporting evidence.
- Improve experimental feasibility and testability.
- Specify measurable variables, metrics and controls.
- Distinguish established evidence from predictions.
- Do not invent citations or experimental results.

Produce meaningful improvements, not simple paraphrases.
"""


def evolve_hypotheses(
    hypotheses: list[Hypothesis],
    count: int = 2,
    generation: int = 1,
    reviews=None,
    papers=None,
    research_goal: str = "",
) -> EvolutionBatch:

    parent_ids = {h.id for h in hypotheses}

    hypothesis_text = json.dumps(
        [h.model_dump() for h in hypotheses],
        indent=2,
    )

    review_text = json.dumps(
        [
            r.model_dump()
            for r in (reviews or [])
            if r.hypothesis_id in parent_ids
        ],
        indent=2,
    )

    literature_text = json.dumps(
        [p.model_dump() for p in (papers or [])],
        indent=2,
    )

    user_prompt = f"""
Research goal:
{research_goal}

Original hypotheses:
{hypothesis_text}

Reviewer feedback:
{review_text}

Scientific literature:
{literature_text}

Create exactly {count} improved hypotheses.

Directly address the reviewer feedback.
Use IDs E{generation}_1, E{generation}_2, etc.
Set generation={generation}.
Set initial Elo rating=1000.
"""

    return generate_structured(
        system_prompt=EVOLUTION_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=EvolutionBatch,
    )
