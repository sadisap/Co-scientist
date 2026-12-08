
from core.llm import generate_structured
from models.hypothesis import HypothesisBatch

result = generate_structured(
    system_prompt=(
        "You are a scientific research assistant. "
        "Generate exactly one scientific hypothesis. "
        "Do not invent citations or results. "
        "Use ID H1, generation 0, and Elo rating 1000."
    ),
    user_prompt=(
        "How can AI systems reduce hallucinations "
        "when generating scientific hypotheses?"
    ),
    response_model=HypothesisBatch,
)

print("\nMODEL PROVIDER TEST")

for hypothesis in result.hypotheses:
    print("ID:", hypothesis.id)
    print("Title:", hypothesis.title)
    print("Reasoning:", hypothesis.reasoning)
    print("Prediction:", hypothesis.testable_prediction)
