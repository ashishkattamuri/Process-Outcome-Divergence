"""
Reasoning Evaluation Framework

A complete pipeline for evaluating reasoning systems on spatial reasoning tasks.
"""

from reasoning_eval.data_structures import ReasoningStep, ReasoningTrace, ProcessMetrics
from reasoning_eval.solvers import VanillaSolver, SimpleMetaSolver, AdvancedMetaSolver
from reasoning_eval.metrics import MetricsCalculator
from reasoning_eval.interventions import InterventionEngine, TraceModifier
from reasoning_eval.data_loader import DataLoader
from reasoning_eval.parallel_runner import ParallelExperimentRunner, run_fast_experiment

__version__ = "1.0.0"
__all__ = [
    "ReasoningStep",
    "ReasoningTrace",
    "ProcessMetrics",
    "VanillaSolver",
    "SimpleMetaSolver",
    "AdvancedMetaSolver",
    "MetricsCalculator",
    "InterventionEngine",
    "TraceModifier",
    "DataLoader"
]
