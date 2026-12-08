
import json

from core.llm import generate_structured
from core.usage import get_usage
from experiments.baseline import run_baseline
from models.hypothesis import HypothesisBatch


def run_iterative_baseline(
    research_goal,
    papers,
    count=2,
    token_budget=16000,
):
    batch = run_baseline(research_goal, papers, count)

    literature = json.dumps(
        [p.model_dump() for p in papers]
    )

    for iteration in range(6):
        usage = get_usage()

        used = usage["input_tokens"] + usage["output_tokens"]

        if used >= token_budget * 0.8:
            break

        batch = generate_structured(
            system_prompt="""
You are a scientific research assistant.
Critically review and improve your previous hypotheses.
Improve grounding, testability, feasibility and reasoning.
Do not invent evidence or citations.
""",
            user_prompt=f"""
Research goal: {research_goal}

Literature:
{literature}

Previous hypotheses:
{batch.model_dump_json()}

Identify weaknesses and revise the hypotheses.
Return exactly {count} improved hypotheses.
""",
            response_model=HypothesisBatch,
        )

    return batch
