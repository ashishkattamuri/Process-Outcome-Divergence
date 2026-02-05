"""Core data structures for reasoning trace collection and analysis."""

from dataclasses import dataclass, asdict
from typing import List, Dict, Optional
import json

@dataclass
class ReasoningStep:
    """A single step in the reasoning process."""
    step_num: int
    prompt: str
    response: str
    is_verification: bool = False
    timestamp: float = 0.0
    tokens: int = 0

@dataclass
class ReasoningTrace:
    """Complete trace of a reasoning process."""
    task_id: str
    system_name: str
    steps: List[ReasoningStep]
    final_answer: str
    ground_truth: str
    is_correct: bool
    total_time: float
    prompt_tokens: int
    completion_tokens: int
    
    def to_dict(self) -> Dict:
        return {
            "task_id": self.task_id,
            "system_name": self.system_name,
            "steps": [asdict(step) for step in self.steps],
            "final_answer": self.final_answer,
            "ground_truth": self.ground_truth,
            "is_correct": self.is_correct,
            "total_time": self.total_time,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens
        }
    
    def save(self, filepath: str):
        """Save trace to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, filepath: str) -> 'ReasoningTrace':
        """Load trace from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        steps = [ReasoningStep(**step) for step in data["steps"]]
        return cls(
            task_id=data["task_id"],
            system_name=data["system_name"],
            steps=steps,
            final_answer=data["final_answer"],
            ground_truth=data["ground_truth"],
            is_correct=data["is_correct"],
            total_time=data["total_time"],
            prompt_tokens=data["prompt_tokens"],
            completion_tokens=data["completion_tokens"]
        )

@dataclass
class ProcessMetrics:
    """Process quality metrics for a reasoning trace."""
    task_id: str
    system_name: str
    is_correct: bool
    
    # The five key metrics
    trace_length: int  # Total tokens in reasoning steps
    verification_density: float  # Proportion of verification steps
    branch_diversity: float  # Semantic diversity of approaches
    critique_informativeness: float  # Information content of critiques
    consistency_score: float  # Logical consistency
    
    def to_dict(self) -> Dict:
        return asdict(self)
