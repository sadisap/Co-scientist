
import json
from pathlib import Path
from statistics import mean, stdev
from collections import defaultdict
from itertools import product

files = sorted(Path("results/final_benchmark").glob("*.json"))
data = [json.loads(f.read_text()) for f in files]

architectures = ["baseline", "iterative", "multi_agent"]
criteria = ["grounding", "testability", "feasibility", "reasoning"]

print(f"Completed trials: {len(data)}")
print(f"Final hypotheses: {sum(len(d['records']) for d in data)}")

for arch in architectures:
    records = [
        r for d in data for r in d["records"]
        if r["architecture"] == arch
    ]

    usage = [d[f"{arch}_usage"] for d in data]

    print(f"\n=== {arch.upper()} ===")

    for criterion in criteria:
        print(criterion, round(mean(
            r["scores"][criterion] for r in records
        ), 4))

    print("Overall:", round(mean(r["overall"] for r in records), 4))
    print("Hypothesis-level SD:", round(stdev(
        r["overall"] for r in records
    ), 4))

    print("Average calls:", round(mean(u["calls"] for u in usage), 2))
    print("Average input tokens:", round(mean(
        u["input_tokens"] for u in usage
    ), 2))
    print("Average output tokens:", round(mean(
        u["output_tokens"] for u in usage
    ), 2))
    print("Average total tokens:", round(mean(
        u["input_tokens"] + u["output_tokens"] for u in usage
    ), 2))
    print("Usage example:", usage[0])


def paired_test(other):
    by_question = defaultdict(list)

    for d in data:
        multi = mean(
            r["overall"] for r in d["records"]
            if r["architecture"] == "multi_agent"
        )
        comparison = mean(
            r["overall"] for r in d["records"]
            if r["architecture"] == other
        )
        by_question[d["question_id"]].append(multi - comparison)

    differences = [mean(v) for v in by_question.values()]
    observed = mean(differences)

    permutations = [
        abs(mean(s * d for s, d in zip(signs, differences)))
        for signs in product([-1, 1], repeat=len(differences))
    ]

    p = mean(v >= abs(observed) - 1e-10 for v in permutations)

    print(f"\n=== MULTI-AGENT VS {other.upper()} ===")
    print("Paired questions:", len(differences))
    print("Mean difference:", round(observed, 4))
    print("Wins:", sum(d > 0 for d in differences))
    print("Ties:", sum(d == 0 for d in differences))
    print("Losses:", sum(d < 0 for d in differences))
    print("Permutation p-value:", round(p, 4))
    print("Significant at 0.05:", p < 0.05)


paired_test("baseline")
paired_test("iterative")
