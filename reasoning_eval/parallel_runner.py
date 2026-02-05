"""Parallel experiment runner for faster API calls."""

import asyncio
import time
from typing import List, Dict, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

from reasoning_eval.data_structures import ReasoningTrace, ProcessMetrics
from reasoning_eval.solvers import VanillaSolver, SimpleMetaSolver, AdvancedMetaSolver
from reasoning_eval.metrics import MetricsCalculator


class ParallelExperimentRunner:
    """Run experiments in parallel for faster execution."""

    def __init__(
        self,
        client: OpenAI,
        model: str = "gpt-4.1-mini",
        max_workers: int = 5,
        mock_mode: bool = False
    ):
        self.client = client
        self.model = model
        self.max_workers = max_workers
        self.mock_mode = mock_mode

        # Initialize solvers
        self.solvers = [
            VanillaSolver(client, model, mock_mode),
            SimpleMetaSolver(client, model, mock_mode),
            AdvancedMetaSolver(client, model, max_iterations=2, mock_mode=mock_mode)
        ]

    def run_single_experiment(self, task: Dict, solver) -> Tuple[Optional[ReasoningTrace], Optional[ProcessMetrics]]:
        """Run a single task with a single solver."""
        try:
            trace = solver.solve(task)
            metrics = MetricsCalculator.calculate_all(trace)
            return trace, metrics
        except Exception as e:
            print(f"  Error on {task['id']} with {solver.name}: {e}")
            return None, None

    def run_all_experiments_parallel(
        self,
        tasks: List[Dict],
        progress_callback=None
    ) -> Tuple[List[ReasoningTrace], List[ProcessMetrics]]:
        """
        Run all experiments in parallel using ThreadPoolExecutor.

        Args:
            tasks: List of task dictionaries
            progress_callback: Optional callback(completed, total) for progress updates

        Returns:
            Tuple of (all_traces, all_metrics)
        """
        all_traces = []
        all_metrics = []
        total_experiments = len(tasks) * len(self.solvers)
        completed = 0

        print(f"Running {total_experiments} experiments with {self.max_workers} parallel workers...")
        start_time = time.time()

        # Create all (task, solver) pairs
        experiments = [(task, solver) for task in tasks for solver in self.solvers]

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all experiments
            futures = {
                executor.submit(self.run_single_experiment, task, solver): (task, solver)
                for task, solver in experiments
            }

            # Collect results as they complete
            for future in futures:
                task, solver = futures[future]
                try:
                    trace, metrics = future.result()
                    if trace:
                        all_traces.append(trace)
                    if metrics:
                        all_metrics.append(metrics)
                except Exception as e:
                    print(f"  Exception: {e}")

                completed += 1
                if progress_callback:
                    progress_callback(completed, total_experiments)
                elif completed % 10 == 0:
                    elapsed = time.time() - start_time
                    rate = completed / elapsed
                    eta = (total_experiments - completed) / rate if rate > 0 else 0
                    print(f"  Progress: {completed}/{total_experiments} ({rate:.1f}/s, ETA: {eta:.0f}s)")

        elapsed = time.time() - start_time
        print(f"✓ Completed {len(all_traces)} experiments in {elapsed:.1f}s ({len(all_traces)/elapsed:.1f}/s)")

        return all_traces, all_metrics

    def run_experiments_batched(
        self,
        tasks: List[Dict],
        batch_size: int = 10
    ) -> Tuple[List[ReasoningTrace], List[ProcessMetrics]]:
        """
        Run experiments in batches to balance speed and API rate limits.

        Args:
            tasks: List of task dictionaries
            batch_size: Number of tasks to run in parallel per batch

        Returns:
            Tuple of (all_traces, all_metrics)
        """
        all_traces = []
        all_metrics = []

        # Process in batches
        for i in range(0, len(tasks), batch_size):
            batch = tasks[i:i + batch_size]
            print(f"\nBatch {i//batch_size + 1}/{(len(tasks) + batch_size - 1)//batch_size}: {len(batch)} tasks")

            traces, metrics = self.run_all_experiments_parallel(batch)
            all_traces.extend(traces)
            all_metrics.extend(metrics)

            # Small delay between batches to respect rate limits
            if i + batch_size < len(tasks):
                time.sleep(1)

        return all_traces, all_metrics


def run_fast_experiment(
    tasks: List[Dict],
    client: OpenAI,
    model: str = "gpt-4.1-mini",
    max_workers: int = 5,
    mock_mode: bool = False
) -> Tuple[List[ReasoningTrace], List[ProcessMetrics]]:
    """
    Convenience function to run experiments quickly.

    Args:
        tasks: List of task dictionaries
        client: OpenAI client
        model: Model to use
        max_workers: Number of parallel workers (default 5)
        mock_mode: If True, use mock responses

    Returns:
        Tuple of (all_traces, all_metrics)
    """
    runner = ParallelExperimentRunner(client, model, max_workers, mock_mode)
    return runner.run_all_experiments_parallel(tasks)
