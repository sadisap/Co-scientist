
import os

from dotenv import load_dotenv
from openai import OpenAI

from models.hypothesis import HypothesisBatch

load_dotenv()

client = OpenAI()

MODEL = os.getenv("OPENAI_MODEL")

if not MODEL:
    raise ValueError("Set OPENAI_MODEL in your .env file")

research_goal = (
    "How can AI systems reduce hallucinations "
    "when generating scientific hypotheses?"
)

response = client.responses.parse(
    model=MODEL,
    input=[
        {
            "role": "system",
            "content": (
                "You are a scientific research assistant. "
                "Generate exactly two distinct, testable hypotheses. "
                "Do not invent evidence or citations. "
                "Use IDs H1 and H2, generation 0, "
                "and initial Elo rating 1000."
            ),
        },
        {
            "role": "user",
            "content": research_goal,
        },
    ],
    text_format=HypothesisBatch,
)

result = response.output_parsed

if result is None:
    raise RuntimeError("No structured output was returned")

print("\nRESEARCH GOAL:")
print(research_goal)

print("\nGENERATED HYPOTHESES:")

for hypothesis in result.hypotheses:
    print(f"\nID: {hypothesis.id}")
    print(f"Title: {hypothesis.title}")
    print(f"Reasoning: {hypothesis.reasoning}")
    print(f"Prediction: {hypothesis.testable_prediction}")

print("\nTOKEN USAGE:")
print("Input:", response.usage.input_tokens)
print("Output:", response.usage.output_tokens)
