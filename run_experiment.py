#!/usr/bin/env python3
"""
Fast experiment runner with real ARC-AGI-2 data and parallel execution.

Usage:
    export OPENAI_API_KEY="your-key"
    python run_experiment.py --tasks 10 --workers 5
"""

import os
import sys
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from openai import OpenAI


def main():
    parser = argparse.ArgumentParser(description="Run Process-Outcome Divergence experiments")
    parser.add_argument("--tasks", type=int, default=10, help="Number of ARC tasks to run (default: 10)")
    parser.add_argument("--workers", type=int, default=5, help="Parallel workers (default: 5)")
    parser.add_argument("--model", type=str, default="gpt-4.1-mini", help="Model to use")
    parser.add_argument("--no-spatial", action="store_true", help="Skip spatial reasoning tasks")
    parser.add_argument("--interventions", action="store_true", help="Run causal interventions")
    parser.add_argument("--mock", action="store_true", help="Run in mock mode (no API calls)")
    parser.add_argument("--run-name", type=str, default=None, help="Custom name for this run")
    args = parser.parse_args()

    print("=" * 70)
    print("PROCESS-OUTCOME DIVERGENCE EXPERIMENT")
    print("=" * 70)

    # Check API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key and not args.mock:
        print("ERROR: OPENAI_API_KEY not set!")
        print("  Set it with: export OPENAI_API_KEY='your-key'")
        print("  Or run with --mock for testing")
        sys.exit(1)

    client = OpenAI(api_key=api_key) if api_key else None

    # Import after path setup
    from reasoning_eval.data_loader import DataLoader
    from reasoning_eval.parallel_runner import run_fast_experiment
    from reasoning_eval.interventions import InterventionEngine
    from reasoning_eval.metrics import MetricsCalculator
    import pandas as pd

    # Create timestamped output directories
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"experiment_{args.tasks}arc"
    run_dir = Path(f"runs/{timestamp}_{run_name}")
    traces_dir = run_dir / "traces"
    results_dir = run_dir / "results"

    traces_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    Path("data/arc_cache").mkdir(parents=True, exist_ok=True)

    # Create symlink to latest run
    latest_link = Path("runs/latest")
    if latest_link.is_symlink():
        latest_link.unlink()
    elif latest_link.exists():
        pass  # Don't overwrite if it's a real directory
    else:
        latest_link.symlink_to(run_dir.name)

    print(f"Run directory: {run_dir}")

    # Load tasks
    print(f"\n1. Loading tasks (ARC: {args.tasks}, Spatial: {not args.no_spatial})...")
    tasks = DataLoader.load_all_tasks(
        num_arc_tasks=args.tasks,
        include_spatial=not args.no_spatial
    )

    # Run experiments
    print(f"\n2. Running experiments ({args.workers} parallel workers)...")
    start_time = time.time()

    traces, metrics = run_fast_experiment(
        tasks=tasks,
        client=client,
        model=args.model,
        max_workers=args.workers,
        mock_mode=args.mock
    )

    elapsed = time.time() - start_time
    print(f"\n✓ Completed {len(traces)} experiments in {elapsed:.1f}s")

    # Save traces
    print(f"\n3. Saving traces...")
    task_map = {t["id"]: t for t in tasks}
    for trace in traces:
        trace.save(str(traces_dir / f"{trace.task_id}_{trace.system_name}.json"))

    # Save metrics
    print(f"\n4. Saving metrics...")
    metrics_df = pd.DataFrame([m.to_dict() for m in metrics])
    metrics_df.to_csv(results_dir / "process_metrics.csv", index=False)

    # Print summary
    print(f"\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)

    accuracy = metrics_df.groupby("system_name")["is_correct"].mean()
    print("\nAccuracy by System:")
    for system, acc in accuracy.items():
        print(f"  {system}: {acc:.1%}")

    print(f"\nMetrics saved to: {results_dir}/process_metrics.csv")
    print(f"Traces saved to: {traces_dir}/")

    # Run interventions if requested
    if args.interventions:
        print(f"\n5. Running causal interventions...")

        # Find successful AdvancedMeta traces
        successful = [t for t in traces if t.is_correct and t.system_name == "AdvancedMeta" and len(t.steps) >= 3]
        print(f"   Found {len(successful)} successful AdvancedMeta traces")

        if successful:
            engine = InterventionEngine(client, args.model, args.mock)
            intervention_results = []

            for trace in successful[:5]:  # Limit to 5 for speed
                task = task_map.get(trace.task_id)
                if not task:
                    continue

                print(f"   Interventions on {trace.task_id}...")
                results = engine.run_all_interventions(trace, task)

                for name, modified_trace, is_correct, response in results:
                    intervention_results.append({
                        "task_id": trace.task_id,
                        "intervention": name,
                        "original_correct": True,
                        "after_correct": is_correct,
                        "performance_drop": 0 if is_correct else 1
                    })

            if intervention_results:
                intervention_df = pd.DataFrame(intervention_results)
                intervention_df.to_csv(results_dir / "intervention_results.csv", index=False)

                print("\nIntervention Results (Performance Drop Rate):")
                drop_rates = intervention_df.groupby("intervention")["performance_drop"].mean()
                for intervention, rate in drop_rates.items():
                    print(f"  {intervention}: {rate:.1%}")

    print(f"\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
