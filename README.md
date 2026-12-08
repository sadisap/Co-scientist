
# Mini AI Co-Scientist

A literature-grounded multi-agent AI system for scientific hypothesis generation, evaluation, and iterative refinement, inspired by Google's AI Co-Scientist.

This project investigates whether collaboration among specialized LLM agents produces higher-quality scientific hypotheses than single-agent approaches, and whether the improvements justify the additional computational cost.

## System Architecture

The system retrieves scientific literature from OpenAlex and coordinates six specialized agents through a centralized Supervisor.

```mermaid
flowchart TD
    A[Research Question] --> B[OpenAlex Literature Retrieval]
    B --> C[Generation Agent]
    C --> D[Reflection Agent]
    D --> E[Proximity Agent]
    E --> F[Ranking Agent]
    F --> G[Diverse Parent Selection]
    G --> H[Evolution Agent]
    H -->|Iterative refinement| D
    F -->|Final generation| I[Meta-Review Agent]
    I --> J[Research Roadmap]
```

| Agent | Responsibility |
|---|---|
| Generation | Produces literature-grounded hypotheses |
| Reflection | Identifies weaknesses and scientific concerns |
| Proximity | Estimates conceptual similarity |
| Ranking | Compares hypotheses through Elo-based tournaments |
| Evolution | Refines hypotheses using critiques and literature |
| Meta-Review | Synthesizes findings into a research roadmap |

### Technical Features

- Supervisor-orchestrated multi-agent workflow with shared state.
- Structured LLM outputs validated using Pydantic.
- Reflection-driven, evidence-aware hypothesis refinement.
- Diversity-aware candidate selection.
- Traceable hypothesis revision history.
- OpenAI and local Ollama inference support.
- Automated benchmarking, token tracking, and statistical analysis.

## Experimental Design

Three architectures are compared:

1. **Single-Agent:** One-pass hypothesis generation.
2. **Iterative Single-Agent:** Repeated self-critique and revision under an approximately matched token budget.
3. **Multi-Agent:** Collaborative generation, reflection, ranking, selection, and evolution.

The final benchmark includes:

- 10 research questions in LLM reliability and scientific discovery.
- 5 retrieved papers per question.
- 1 trial per question and 2 final hypotheses per architecture.
- 60 evaluated hypotheses.
- Blinded evaluation using GPT-4.1-mini, separate from the generation model.
- Four evaluation criteria scored on a 1–5 rubric.

## Results

| Metric | Single-Agent | Iterative | Multi-Agent |
|---|---:|---:|---:|
| Scientific Grounding | **3.60** | 3.40 | 3.50 |
| Testability | 4.20 | 4.35 | **4.50** |
| Feasibility | 4.05 | 4.20 | **4.30** |
| Reasoning | 4.10 | 4.10 | 4.10 |
| **Overall Quality** | 3.9875 | 4.0125 | **4.1000** |
| Average Model Calls | 1 | 5.3 | 11 |
| Average Total Tokens | 2,712 | 20,280 | 23,626 |

### Statistical Analysis

Question-level paired permutation tests:

| Comparison | Mean Improvement | p-value |
|---|---:|---:|
| Multi-Agent vs. Single-Agent | +0.1125 | 0.3750 |
| Multi-Agent vs. Iterative | +0.0875 | 0.3438 |

The multi-agent architecture achieved the highest average quality, particularly in testability and feasibility. However, neither improvement was statistically significant at the 0.05 level.

The multi-agent system consumed approximately 8.7x more tokens than the one-pass baseline. The iterative baseline consumed approximately 86% of the multi-agent token budget.

These findings highlight the trade-off between hypothesis quality and computational efficiency rather than establishing multi-agent superiority.

## Development Progress

The initial benchmark showed that the multi-agent system underperformed the single-agent baseline despite higher computational costs.

The final implementation addressed several architectural and methodological weaknesses:

- Connected reflection feedback directly to hypothesis evolution.
- Integrated literature and reviewer critiques into revision prompts.
- Incorporated proximity scores into parent selection.
- Expanded the benchmark from 3 to 10 research questions.
- Introduced a separate evaluation model and iterative baseline.
- Added statistical significance testing and revision traces.

The original implementation and results are preserved under the `v0.7-a7` Git tag and `results/benchmark/`.

## Example: Hypothesis Refinement

**Research question:** Can evidence verification improve the reliability of LLM-generated scientific hypotheses?

| Stage | Output |
|---|---|
| Original | Verify factual premises against scientific sources. |
| Reflection | Identifies retrieval bias, subjective evaluation, unequal computational budgets, and ambiguous reliability metrics. |
| Evolution | Introduces matched budgets, blinded expert assessment, predefined metrics, and an independent evaluation corpus. |

The revised hypothesis proposes a more controlled and measurable experimental design while distinguishing factual support from scientific truth and novelty.

Complete revision traces are available in `results/final_benchmark/`.

## Repository Structure

```text
agents/          # Six specialized scientific agents
core/            # Supervisor, shared state, inference, selection
models/          # Pydantic schemas
tools/           # OpenAlex literature retrieval
experiments/     # Baselines, evaluation, statistical analysis
benchmark/       # Frozen research questions and literature
results/         # Original and final experimental outputs
```

## Getting Started

### 1. Installation

```bash
git clone https://github.com/sadisap/Co-scientist.git
cd Co-scientist
git checkout a8-final

python3 -m venv .venv
source .venv/bin/activate

pip install openai ollama pydantic python-dotenv requests
```

### 2. Configuration

Create a `.env` file:

```env
MODEL_PROVIDER=openai
OPENAI_MODEL=gpt-6-luna
OPENAI_API_KEY=your_api_key
```

Use an available OpenAI model if the specified generation model is unavailable.

Local inference is also supported through Ollama with `MODEL_PROVIDER=ollama` and `OLLAMA_MODEL=qwen3:4b`. The final benchmark requires OpenAI for its separate evaluator and token tracking.

### 3. Run the Benchmark

The repository includes frozen literature datasets and saved experimental results.

```bash
python -m experiments.run_final_benchmark \
  --questions Q1 Q2 Q3 Q4 Q5 Q6 Q7 Q8 Q9 Q10 \
  --trials 1
```

Completed trials are automatically skipped. To collect additional runs, increase `--trials`.

### 4. Analyze Results

```bash
python -m experiments.analyze_final_results
```

Analysis of saved results requires no API calls.

## Limitations and Future Work

- Limited benchmark size and one trial per research question.
- Abstract-level grounding rather than full-paper verification.
- Approximate computational budget matching.
- Different generation and evaluation models from the same provider.
- No redundancy-based rejection occurred in the final benchmark.
- Generated hypotheses have not been experimentally validated.

Future work includes larger repeated benchmarks, human expert evaluation, cross-provider evaluation, full-text evidence verification, and agent-level ablation studies.

## Tech Stack

Python · OpenAI API · Ollama · Pydantic · OpenAlex · Elo Ranking

## Inspiration

[Google's AI Co-Scientist](https://arxiv.org/abs/2502.18864)

## Author

**Sadikshya Sapkota**  
Computer Science, Fisk University  
Senior Research Project — 2026
