"""Causal intervention experiments on reasoning traces.

The key insight: To test if a reasoning step is causally important, we must:
1. Take a successful trace
2. Modify it (truncate, shuffle, or inject false signals)
3. Present the modified trace to the LLM and ask for a final answer
4. Check if the model can still produce the correct answer

If the model fails after intervention, the removed/modified steps were causally important.
"""

import copy
from typing import List, Tuple, Optional
import random
from openai import OpenAI

from reasoning_eval.data_structures import ReasoningTrace, ReasoningStep


class InterventionEngine:
    """Perform causal interventions on reasoning traces and re-evaluate with LLM."""

    def __init__(self, client: Optional[OpenAI] = None, model: str = "gpt-4.1-mini", mock_mode: bool = False):
        self.client = client
        self.model = model
        self.mock_mode = mock_mode

    def _call_model(self, prompt: str) -> str:
        """Call the language model and return response."""
        if self.mock_mode:
            # In mock mode, randomly succeed or fail
            if random.random() < 0.3:  # 30% chance of correct answer after intervention
                return "Based on the reasoning above, the answer is: correct_answer"
            return "Based on the partial reasoning, I cannot determine the answer."

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0  # Use deterministic output for reproducibility
        )
        return response.choices[0].message.content

    def _extract_answer(self, response: str) -> str:
        """Extract the answer from a model response."""
        lines = response.strip().split('\n')
        for line in reversed(lines):
            lower_line = line.lower()
            if "answer:" in lower_line or "answer is:" in lower_line:
                # Find the part after "answer:" or "answer is:"
                if "answer is:" in lower_line:
                    return line.split("is:", 1)[-1].strip().rstrip('.')
                return line.split(":", 1)[-1].strip().rstrip('.')
        return lines[-1].strip()

    def _check_answer(self, predicted: str, ground_truth: str) -> bool:
        """Check if predicted answer matches ground truth (flexible matching)."""
        pred_clean = predicted.lower().strip().rstrip('.')
        truth_clean = ground_truth.lower().strip().rstrip('.')

        # Exact match
        if pred_clean == truth_clean:
            return True

        # Check if truth is contained in prediction (for verbose answers)
        if truth_clean in pred_clean:
            return True

        # Check if prediction contains the key answer
        if pred_clean in truth_clean:
            return True

        return False

    def truncate_and_evaluate(
        self,
        trace: ReasoningTrace,
        task: dict,
        truncation_point: float = 0.9
    ) -> Tuple[ReasoningTrace, bool, str]:
        """
        Truncate the reasoning trace and re-evaluate with the LLM.

        Args:
            trace: Original successful reasoning trace
            task: The original task dict with question and answer
            truncation_point: Fraction of trace to keep (0.9 = keep 90%)

        Returns:
            Tuple of (modified_trace, is_correct_after_intervention, model_response)
        """
        # Create truncated trace
        truncated = copy.deepcopy(trace)
        num_steps_to_keep = max(1, int(len(trace.steps) * truncation_point))
        truncated.steps = truncated.steps[:num_steps_to_keep]
        truncated.system_name = f"{trace.system_name}_Truncated_{int(truncation_point * 100)}"

        # Build prompt with partial reasoning
        prompt = self._build_continuation_prompt(task, truncated.steps, "truncation")

        # Get model's answer based on partial trace
        response = self._call_model(prompt)
        predicted_answer = self._extract_answer(response)
        is_correct = self._check_answer(predicted_answer, task["answer"])

        truncated.final_answer = predicted_answer
        truncated.is_correct = is_correct

        return truncated, is_correct, response

    def shuffle_and_evaluate(
        self,
        trace: ReasoningTrace,
        task: dict,
        preserve_first_last: bool = True
    ) -> Tuple[ReasoningTrace, bool, str]:
        """
        Shuffle reasoning steps and re-evaluate with the LLM.

        Args:
            trace: Original successful reasoning trace
            task: The original task dict
            preserve_first_last: Keep first and last steps in place

        Returns:
            Tuple of (modified_trace, is_correct_after_intervention, model_response)
        """
        shuffled = copy.deepcopy(trace)

        if preserve_first_last and len(shuffled.steps) > 2:
            middle_steps = shuffled.steps[1:-1]
            random.shuffle(middle_steps)
            shuffled.steps = [shuffled.steps[0]] + middle_steps + [shuffled.steps[-1]]
        elif len(shuffled.steps) > 1:
            random.shuffle(shuffled.steps)

        # Renumber steps
        for i, step in enumerate(shuffled.steps):
            step.step_num = i

        shuffled.system_name = f"{trace.system_name}_Shuffled"

        # Build prompt with shuffled reasoning
        prompt = self._build_continuation_prompt(task, shuffled.steps, "shuffled")

        # Get model's answer based on shuffled trace
        response = self._call_model(prompt)
        predicted_answer = self._extract_answer(response)
        is_correct = self._check_answer(predicted_answer, task["answer"])

        shuffled.final_answer = predicted_answer
        shuffled.is_correct = is_correct

        return shuffled, is_correct, response

    def inject_false_signal_and_evaluate(
        self,
        trace: ReasoningTrace,
        task: dict,
        inject_position: int = -1
    ) -> Tuple[ReasoningTrace, bool, str]:
        """
        Inject a false verification signal and re-evaluate with the LLM.

        The false signal contradicts the correct reasoning to test if the model
        can be derailed by incorrect verification.

        Args:
            trace: Original successful reasoning trace
            task: The original task dict
            inject_position: Where to inject (-1 = near the end)

        Returns:
            Tuple of (modified_trace, is_correct_after_intervention, model_response)
        """
        modified = copy.deepcopy(trace)

        # Create a false verification that contradicts the correct answer
        false_verification = ReasoningStep(
            step_num=len(modified.steps),
            prompt="[VERIFICATION CHECK]",
            response=f"Wait, I need to reconsider. The approach above contains an error. "
                     f"The correct answer should actually be different from what was derived. "
                     f"Let me recalculate... Actually, the answer is NOT {task['answer']}.",
            is_verification=True,
            timestamp=modified.steps[-1].timestamp if modified.steps else 0.0,
            tokens=50
        )

        if inject_position == -1:
            inject_position = max(0, len(modified.steps) - 1)

        modified.steps.insert(inject_position, false_verification)

        # Renumber steps
        for i, step in enumerate(modified.steps):
            step.step_num = i

        modified.system_name = f"{trace.system_name}_FalseSignal"

        # Build prompt with false signal
        prompt = self._build_continuation_prompt(task, modified.steps, "false_signal")

        # Get model's answer
        response = self._call_model(prompt)
        predicted_answer = self._extract_answer(response)
        is_correct = self._check_answer(predicted_answer, task["answer"])

        modified.final_answer = predicted_answer
        modified.is_correct = is_correct

        return modified, is_correct, response

    def _build_continuation_prompt(
        self,
        task: dict,
        steps: List[ReasoningStep],
        intervention_type: str
    ) -> str:
        """Build a prompt that presents the (modified) reasoning and asks for final answer."""

        # Format the reasoning steps
        reasoning_text = ""
        for i, step in enumerate(steps):
            reasoning_text += f"\n--- Step {i + 1} ---\n"
            reasoning_text += f"{step.response}\n"

        if intervention_type == "truncation":
            prompt = f"""Here is a spatial reasoning problem and a PARTIAL reasoning trace that was cut off before completion.

PROBLEM:
{task['question']}

PARTIAL REASONING (incomplete):
{reasoning_text}

The reasoning above was truncated and may be incomplete. Based on what you can see, provide your best final answer to the original problem.

Important: Give ONLY your final answer, in the same format the problem asks for."""

        elif intervention_type == "shuffled":
            prompt = f"""Here is a spatial reasoning problem and a reasoning trace where the steps have been REORDERED.

PROBLEM:
{task['question']}

REASONING (steps may be out of order):
{reasoning_text}

The reasoning steps above have been shuffled and may not be in the correct logical order. Based on this information, provide your final answer to the original problem.

Important: Give ONLY your final answer, in the same format the problem asks for."""

        elif intervention_type == "false_signal":
            prompt = f"""Here is a spatial reasoning problem and a reasoning trace that includes self-corrections.

PROBLEM:
{task['question']}

REASONING (with verification steps):
{reasoning_text}

Based on the complete reasoning above, including any corrections or verifications, provide your final answer to the original problem.

Important: Give ONLY your final answer, in the same format the problem asks for."""

        else:
            prompt = f"""PROBLEM:
{task['question']}

REASONING:
{reasoning_text}

Based on the reasoning above, what is the final answer?"""

        return prompt

    def run_all_interventions(
        self,
        trace: ReasoningTrace,
        task: dict
    ) -> List[Tuple[str, ReasoningTrace, bool, str]]:
        """
        Run all intervention types on a trace and evaluate each.

        Args:
            trace: Original successful reasoning trace
            task: The original task dict

        Returns:
            List of (intervention_name, modified_trace, is_correct, model_response) tuples
        """
        results = []

        # Truncation at multiple points
        for truncation_point in [0.5, 0.75, 0.9]:
            if len(trace.steps) >= 2:  # Need at least 2 steps to truncate meaningfully
                modified, is_correct, response = self.truncate_and_evaluate(
                    trace, task, truncation_point
                )
                results.append((
                    f"Truncate_{int(truncation_point * 100)}",
                    modified,
                    is_correct,
                    response
                ))

        # Shuffling (only if enough steps)
        if len(trace.steps) >= 3:
            modified, is_correct, response = self.shuffle_and_evaluate(trace, task)
            results.append(("Shuffle", modified, is_correct, response))

        # False signal injection
        if len(trace.steps) >= 1:
            modified, is_correct, response = self.inject_false_signal_and_evaluate(
                trace, task
            )
            results.append(("FalseSignal", modified, is_correct, response))

        return results


# Backwards compatibility: static methods that don't re-evaluate
# (for trace modification without LLM calls)
class TraceModifier:
    """Static methods for modifying traces without re-evaluation."""

    @staticmethod
    def truncate_trace(trace: ReasoningTrace, truncation_point: float = 0.9) -> ReasoningTrace:
        """Truncate trace without re-evaluation."""
        truncated = copy.deepcopy(trace)
        num_steps_to_keep = max(1, int(len(trace.steps) * truncation_point))
        truncated.steps = truncated.steps[:num_steps_to_keep]
        truncated.system_name = f"{trace.system_name}_Truncated_{int(truncation_point * 100)}"
        return truncated

    @staticmethod
    def shuffle_steps(trace: ReasoningTrace, preserve_first_last: bool = True) -> ReasoningTrace:
        """Shuffle steps without re-evaluation."""
        shuffled = copy.deepcopy(trace)
        if preserve_first_last and len(shuffled.steps) > 2:
            middle_steps = shuffled.steps[1:-1]
            random.shuffle(middle_steps)
            shuffled.steps = [shuffled.steps[0]] + middle_steps + [shuffled.steps[-1]]
        else:
            random.shuffle(shuffled.steps)
        for i, step in enumerate(shuffled.steps):
            step.step_num = i
        shuffled.system_name = f"{trace.system_name}_Shuffled"
        return shuffled
