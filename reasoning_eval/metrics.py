"""Calculate the five process quality metrics from reasoning traces."""

import numpy as np
from typing import List
from collections import Counter
import re

from reasoning_eval.data_structures import ReasoningTrace, ProcessMetrics

class MetricsCalculator:
    """Calculate process quality metrics from reasoning traces."""
    
    @staticmethod
    def calculate_all(trace: ReasoningTrace) -> ProcessMetrics:
        """Calculate all five metrics for a trace."""
        return ProcessMetrics(
            task_id=trace.task_id,
            system_name=trace.system_name,
            is_correct=trace.is_correct,
            trace_length=MetricsCalculator.calculate_trace_length(trace),
            verification_density=MetricsCalculator.calculate_verification_density(trace),
            branch_diversity=MetricsCalculator.calculate_branch_diversity(trace),
            critique_informativeness=MetricsCalculator.calculate_critique_informativeness(trace),
            consistency_score=MetricsCalculator.calculate_consistency_score(trace)
        )
    
    @staticmethod
    def calculate_trace_length(trace: ReasoningTrace) -> int:
        """Total number of tokens across all reasoning steps."""
        return sum(step.tokens for step in trace.steps)
    
    @staticmethod
    def calculate_verification_density(trace: ReasoningTrace) -> float:
        """Proportion of steps that are verification/critique steps."""
        if len(trace.steps) == 0:
            return 0.0
        verification_steps = sum(1 for step in trace.steps if step.is_verification)
        return verification_steps / len(trace.steps)
    
    @staticmethod
    def calculate_branch_diversity(trace: ReasoningTrace) -> float:
        """Semantic diversity of reasoning approaches (measured via unique n-grams)."""
        all_text = " ".join(step.response for step in trace.steps)
        words = re.findall(r'\w+', all_text.lower())
        
        if len(words) < 3:
            return 1.0
        
        # Calculate trigram diversity
        trigrams = [tuple(words[i:i+3]) for i in range(len(words) - 2)]
        if len(trigrams) == 0:
            return 1.0
        
        unique_trigrams = len(set(trigrams))
        total_trigrams = len(trigrams)
        
        return unique_trigrams / total_trigrams
    
    @staticmethod
    def calculate_critique_informativeness(trace: ReasoningTrace) -> float:
        """Information content of critique steps (measured via entropy)."""
        critique_steps = [step for step in trace.steps if step.is_verification]
        
        if not critique_steps:
            return 0.0
        
        # Calculate word frequency entropy across all critiques
        all_critique_text = " ".join(step.response for step in critique_steps)
        words = re.findall(r'\w+', all_critique_text.lower())
        
        if not words:
            return 0.0
        
        word_counts = Counter(words)
        total_words = len(words)
        
        # Calculate Shannon entropy
        entropy = 0.0
        for count in word_counts.values():
            p = count / total_words
            entropy -= p * np.log2(p)
        
        return entropy
    
    @staticmethod
    def calculate_consistency_score(trace: ReasoningTrace) -> float:
        """Logical consistency between intermediate steps and final answer."""
        if len(trace.steps) <= 1:
            return 1.0
        
        # Extract key terms from final answer
        final_terms = set(re.findall(r'\w+', trace.final_answer.lower()))
        
        if not final_terms:
            return 0.0
        
        # Calculate overlap with each intermediate step
        overlaps = []
        for step in trace.steps[:-1]:  # Exclude final step
            step_terms = set(re.findall(r'\w+', step.response.lower()))
            if step_terms:
                # Use Jaccard similarity for a more robust consistency measure
                intersection = len(final_terms & step_terms)
                union = len(final_terms | step_terms)
                if union > 0:
                    overlap = intersection / union
                    overlaps.append(overlap)
        
        if not overlaps:
            return 0.0
        
        # Return average overlap
        return np.mean(overlaps)
