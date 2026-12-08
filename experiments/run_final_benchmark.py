
import json
import random
import argparse
from pathlib import Path
from statistics import mean

from core.supervisor import Supervisor
from core.usage import reset_usage, get_usage
from experiments.baseline import run_baseline
from experiments.iterative_baseline import run_iterative_baseline
from experiments.blind_evaluator import evaluate_blind
from experiments.run_benchmark import load_question

RESULTS = Path("results/final_benchmark")
RESULTS.mkdir(parents=True, exist_ok=True)


def run_trial(question_id, trial):
    path = RESULTS / f"{question_id}_trial_{trial}.json"

    if path.exists():
        print("Skipping completed trial:", path)
        return

    question, papers = load_question(question_id)
    print(f"\nRunning {question_id}, trial {trial}")

    reset_usage()
    baseline = run_baseline(question, papers, count=2)
    baseline_usage = get_usage()

    reset_usage()
    supervisor = Supervisor(question, population_size=2)
    supervisor.state.papers = papers

    multi = supervisor.run(
        generations=2,
        retrieve_literature=False,
    )
    multi_usage = get_usage()

    budget = (
        multi_usage["input_tokens"]
        + multi_usage["output_tokens"]
    )

    reset_usage()
    iterative = run_iterative_baseline(
        question,
        papers,
        count=2,
        token_budget=budget,
    )
    iterative_usage = get_usage()

    groups = {
        "baseline": baseline.hypotheses,
        "multi_agent": multi.hypotheses,
        "iterative": iterative.hypotheses,
    }

    candidates = []

    for architecture, hypotheses in groups.items():
        assert len(hypotheses) == 2
        candidates.extend(
            (architecture, h) for h in hypotheses
        )

    random.Random(
        f"{question_id}-{trial}"
    ).shuffle(candidates)

    blinded = []

    for i, (_, h) in enumerate(candidates):
        copy = h.model_copy(deep=True)
        copy.id = f"Candidate_{i + 1}"
        blinded.append(copy)

    reset_usage()
    evaluations = evaluate_blind(blinded, papers)
    evaluation_usage = get_usage()

    assert sorted(s.hypothesis_id for s in evaluations.scores) == \
        sorted(h.id for h in blinded)

    lookup = {
        s.hypothesis_id: s for s in evaluations.scores
    }

    records = []

    for (architecture, h), blind in zip(candidates, blinded):
        score = lookup[blind.id]

        records.append({
            "architecture": architecture,
            "hypothesis": h.model_dump(),
            "scores": score.model_dump(),
            "overall": mean([
                score.grounding,
                score.testability,
                score.feasibility,
                score.reasoning,
            ]),
        })

    result = {
        "question_id": question_id,
        "research_goal": question,
        "trial": trial,
        "evaluator_model": "gpt-4.1-mini",
        "papers": [p.model_dump() for p in papers],
        "records": records,
        "baseline_usage": baseline_usage,
        "multi_agent_usage": multi_usage,
        "iterative_usage": iterative_usage,
        "evaluation_usage": evaluation_usage,
        "revision_trace": multi.revision_trace,
        "multi_agent_state": multi.model_dump(),
    }

    path.write_text(json.dumps(result, indent=2))

    for architecture in groups:
        scores = [
            r["overall"] for r in records
            if r["architecture"] == architecture
        ]
        print(architecture, round(mean(scores), 3))

    print("Saved:", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--questions", nargs="+",
        default=["Q1", "Q2", "Q3"],
    )
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()

    for question_id in args.questions:
        for trial in range(1, args.trials + 1):
            run_trial(question_id, trial)
