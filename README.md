# Process-Outcome Divergence in LLM Reasoning Systems

Code and data for the paper: **"Process-Outcome Divergence in LLM Reasoning Systems: When Ungrounded Meta-Reasoning Fails to Improve Results"**

## Overview

This repository contains the evaluation framework and datasets used to investigate the relationship between reasoning process complexity and task performance in large language models. Our experiments demonstrate that ungrounded meta-reasoning approaches (self-critique, iterative refinement, verification reasoning) can fail to improve—or actively degrade—task performance.

## Repository Structure

```
.
├── README.md
├── data/
│   └── spatial_reasoning_tasks.json    # 40 curated spatial reasoning tasks
├── reasoning_eval/
│   ├── __init__.py
│   ├── data_loader.py                  # Data loading utilities
│   ├── data_structures.py              # Core data structures
│   ├── metrics.py                      # Process quality metrics
│   ├── solvers.py                      # Vanilla, SimpleMeta, AdvancedMeta solvers
│   ├── poetiq_solver.py                # Poetiq-style code generation solver
│   ├── interventions.py                # Causal intervention experiments
│   └── parallel_runner.py              # Parallel experiment execution
├── run_experiment.py                   # Main experiment runner
└── run_improved_arc.py                 # ARC-specific experiments with Best-of-N
```

## Installation

```bash
pip install openai pandas numpy
```

## Usage

### Running Experiments

Set your OpenAI API key:
```bash
export OPENAI_API_KEY="your-api-key"
```

Run the main experiment:
```bash
# Run with 10 ARC tasks and spatial reasoning tasks
python run_experiment.py --tasks 10 --workers 5

# Run ARC-only with specific model
python run_experiment.py --tasks 50 --no-spatial --model gpt-4.1-mini
```

Run improved ARC experiments with temperature control:
```bash
# Temperature 0 with Best-of-3 sampling
python run_improved_arc.py --temperature 0.0 --num-samples 3 --num-tasks 20 --workers 8
```

### Key Arguments

- `--tasks`: Number of ARC-AGI-2 tasks to evaluate
- `--workers`: Number of parallel workers for API calls
- `--model`: OpenAI model to use (default: gpt-4.1-mini)
- `--no-spatial`: Skip spatial reasoning tasks
- `--mock`: Run in mock mode without API calls (for testing)

## Datasets

### ARC-AGI-2
Tasks are fetched directly from the [official ARC-AGI-2 repository](https://github.com/arcprize/ARC-AGI-2). The evaluation uses up to 120 tasks from the official evaluation set.

### Spatial Reasoning
40 curated spatial reasoning tasks across three categories:
- **3D Spatial Relationships** (15 tasks): Object positioning, stacking, relative locations
- **Directional Reasoning** (15 tasks): Compass directions, turns, rotations
- **Coordinate Manipulation** (10 tasks): Grid movements, position tracking

## Solvers

1. **VanillaSolver**: Direct single-call baseline
2. **SimpleMetaSolver**: Propose → Critique → Refine → Verify
3. **AdvancedMetaSolver**: Multi-iteration refinement with branching strategies
4. **PoetiqStyleSolver**: Code generation with executable verification

## Results

Our experiments show:
- All meta-reasoning approaches achieve 0% on ARC-AGI-2 (same as baseline)
- On spatial reasoning: accuracy decreases from 90% (Vanilla) to 52.5% (AdvancedMeta)
- The most elaborate system uses 11x more tokens with no improvement

