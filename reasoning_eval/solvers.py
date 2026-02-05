"""Three solver implementations: Vanilla, Simple Meta-System, Advanced Meta-System."""

import time
import random
import re
from typing import List, Dict, Tuple
from abc import ABC, abstractmethod
from openai import OpenAI

from reasoning_eval.data_structures import ReasoningTrace, ReasoningStep

class BaseSolver(ABC):
    """Base class for all reasoning solvers."""
    
    def __init__(self, client: OpenAI, model: str = "gpt-4.1-mini", mock_mode: bool = False):
        self.client = client
        self.model = model
        self.name = self.__class__.__name__
        self.mock_mode = mock_mode
    
    @abstractmethod
    def solve(self, task: Dict) -> ReasoningTrace:
        """Solve a task and return the complete reasoning trace."""
        pass
    
    def _call_model(self, prompt: str) -> Tuple[str, int, int]:
        """Call the language model and return (response, prompt_tokens, completion_tokens)."""
        if self.mock_mode:
            return self._mock_call(prompt)
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )
        content = response.choices[0].message.content
        prompt_tokens = response.usage.prompt_tokens
        completion_tokens = response.usage.completion_tokens
        return content, prompt_tokens, completion_tokens

    def _mock_call(self, prompt: str) -> Tuple[str, int, int]:
        """Mock model call for testing pipeline without API key."""
        time.sleep(0.01) # Simulate network latency
        
        # Simple mock logic to simulate different responses
        if "critique" in prompt.lower():
            response = "Critique: The previous step missed the rotation invariant property. Suggesting a new approach."
            tokens = 30
        elif "verify" in prompt.lower():
            response = "Verification: The final answer is consistent with the initial premise. Verified."
            tokens = 25
        else:
            # Simulate a mix of correct and incorrect answers
            if random.random() < 0.6: # 60% chance of a "correct" mock answer
                response = f"Final Answer: {self._extract_mock_answer(prompt)}"
            else:
                response = "Final Answer: incorrect_mock_answer"
            tokens = 50
            
        return response, 100, tokens

    def _extract_mock_answer(self, prompt: str) -> str:
        """Extract a mock answer based on the task ID for deterministic testing."""
        match = re.search(r'task (\d+)', prompt)
        if match:
            return f"solution_{int(match.group(1)) % 2}" # Deterministic mock answer
        return "solution_0"

    def _check_answer(self, predicted: str, ground_truth: str) -> bool:
        """Check if predicted answer matches ground truth with flexible matching."""
        pred = predicted.lower().strip().rstrip('.')
        truth = ground_truth.lower().strip().rstrip('.')

        # Exact match
        if pred == truth:
            return True

        # Check if truth is contained in prediction
        if truth in pred:
            return True

        # Check if prediction contains the key answer
        if pred in truth:
            return True

        # For grid-based answers, try to extract and compare grids
        pred_grid = self._extract_grid_from_text(predicted)
        truth_grid = self._extract_grid_from_text(ground_truth)

        if pred_grid and truth_grid:
            return pred_grid == truth_grid

        return False

    def _extract_grid_from_text(self, text: str) -> list:
        """Extract a 2D grid of numbers from text."""
        lines = text.strip().split('\n')
        grid = []

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Check if line looks like grid row (mostly digits and spaces)
            cleaned = line.replace(' ', '').replace('\t', '')
            if cleaned and all(c.isdigit() for c in cleaned):
                try:
                    row = [int(x) for x in line.split()]
                    if row:
                        grid.append(row)
                except ValueError:
                    continue

        return grid if grid else None

    def _extract_answer_for_task(self, response: str, task: Dict) -> str:
        """Extract final answer based on task type."""
        # For ARC/grid tasks, extract the grid from the response
        if task.get("task_type") == "abstract_reasoning" or "arc" in task.get("id", "").lower():
            grid = self._extract_grid_from_text(response)
            if grid:
                # Convert back to text format for storage
                return '\n'.join(' '.join(str(c) for c in row) for row in grid)

        # For other tasks, use standard extraction
        return self._extract_answer_simple(response)

    def _extract_answer_simple(self, response: str) -> str:
        """Simple answer extraction for non-grid tasks."""
        lines = response.strip().split('\n')

        # Look for "Final Answer:" or "Answer:"
        for line in reversed(lines):
            lower = line.lower()
            if "final answer:" in lower:
                return line.split(":", 1)[-1].strip()
            if "answer:" in lower and "answer is" not in lower:
                return line.split(":", 1)[-1].strip()

        # Return last non-empty line
        for line in reversed(lines):
            if line.strip():
                return line.strip()

        return response.strip()


class VanillaSolver(BaseSolver):
    """Baseline: Single direct call to the model."""

    def solve(self, task: Dict) -> ReasoningTrace:
        start_time = time.time()

        # Create prompt
        prompt = self._create_prompt(task)

        # Single model call
        response, prompt_tokens, completion_tokens = self._call_model(prompt)

        # Extract answer based on task type
        final_answer = self._extract_answer_for_task(response, task)
        
        # Create trace
        step = ReasoningStep(
            step_num=0,
            prompt=prompt,
            response=response,
            is_verification=False,
            timestamp=time.time(),
            tokens=completion_tokens
        )
        
        is_correct = self._check_answer(final_answer, task["answer"])
        
        return ReasoningTrace(
            task_id=task["id"],
            system_name="Vanilla",
            steps=[step],
            final_answer=final_answer,
            ground_truth=task["answer"],
            is_correct=is_correct,
            total_time=time.time() - start_time,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens
        )
    
    def _create_prompt(self, task: Dict) -> str:
        return f"""Solve this spatial reasoning task:

{task['question']}

Provide your final answer clearly."""
    
    def _extract_answer(self, response: str) -> str:
        # Simple extraction - look for last line or "answer:" pattern
        lines = response.strip().split('\n')
        
        # Look for "Final Answer:"
        for line in reversed(lines):
            if "final answer:" in line.lower():
                return line.split(":", 1)[-1].strip()
        
        return lines[-1].strip()


class SimpleMetaSolver(BaseSolver):
    """Simple meta-system: Propose → Critique → Refine → Verify."""
    
    def solve(self, task: Dict) -> ReasoningTrace:
        start_time = time.time()
        steps = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        
        # Step 1: Initial proposal
        proposal_prompt = self._create_proposal_prompt(task)
        proposal, pt, ct = self._call_model(proposal_prompt)
        steps.append(ReasoningStep(0, proposal_prompt, proposal, False, time.time(), ct))
        total_prompt_tokens += pt
        total_completion_tokens += ct
        
        # Step 2: Critique
        critique_prompt = self._create_critique_prompt(task, proposal)
        critique, pt, ct = self._call_model(critique_prompt)
        steps.append(ReasoningStep(1, critique_prompt, critique, True, time.time(), ct))
        total_prompt_tokens += pt
        total_completion_tokens += ct
        
        # Step 3: Refine
        refine_prompt = self._create_refine_prompt(task, proposal, critique)
        refined, pt, ct = self._call_model(refine_prompt)
        steps.append(ReasoningStep(2, refine_prompt, refined, False, time.time(), ct))
        total_prompt_tokens += pt
        total_completion_tokens += ct
        
        # Step 4: Final verification
        verify_prompt = self._create_verify_prompt(task, refined)
        verification, pt, ct = self._call_model(verify_prompt)
        steps.append(ReasoningStep(3, verify_prompt, verification, True, time.time(), ct))
        total_prompt_tokens += pt
        total_completion_tokens += ct
        
        final_answer = self._extract_answer_for_task(refined, task)
        is_correct = self._check_answer(final_answer, task["answer"])

        return ReasoningTrace(
            task_id=task["id"],
            system_name="SimpleMeta",
            steps=steps,
            final_answer=final_answer,
            ground_truth=task["answer"],
            is_correct=is_correct,
            total_time=time.time() - start_time,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens
        )
    
    def _create_proposal_prompt(self, task: Dict) -> str:
        return f"""Solve this spatial reasoning task. Think step-by-step:

{task['question']}

Provide your reasoning and proposed answer."""
    
    def _create_critique_prompt(self, task: Dict, proposal: str) -> str:
        return f"""Review this proposed solution for potential errors:

Task: {task['question']}

Proposed solution:
{proposal}

Identify any flaws, gaps, or alternative approaches."""
    
    def _create_refine_prompt(self, task: Dict, proposal: str, critique: str) -> str:
        return f"""Given the critique, refine your solution:

Task: {task['question']}

Original proposal:
{proposal}

Critique:
{critique}

Provide your refined final answer."""
    
    def _create_verify_prompt(self, task: Dict, solution: str) -> str:
        return f"""Verify this solution is correct:

Task: {task['question']}

Solution:
{solution}

Is this correct? Explain why or why not."""
    
    def _extract_answer(self, response: str) -> str:
        lines = response.strip().split('\n')
        for line in reversed(lines):
            if "final answer:" in line.lower():
                return line.split(":", 1)[-1].strip()
        return lines[-1].strip()


class AdvancedMetaSolver(BaseSolver):
    """Advanced meta-system: Multiple iterations with branching and verification."""
    
    def __init__(self, client: OpenAI, model: str = "gpt-4.1-mini", max_iterations: int = 5, mock_mode: bool = False):
        super().__init__(client, model, mock_mode)
        self.max_iterations = max_iterations
    
    def solve(self, task: Dict) -> ReasoningTrace:
        start_time = time.time()
        steps = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        
        # Generate multiple initial approaches
        approaches = []
        for i in range(3):
            prompt = self._create_approach_prompt(task, i)
            response, pt, ct = self._call_model(prompt)
            steps.append(ReasoningStep(len(steps), prompt, response, False, time.time(), ct))
            approaches.append(response)
            total_prompt_tokens += pt
            total_completion_tokens += ct
        
        # Iterative refinement
        current_solution = approaches[0]
        for iteration in range(self.max_iterations):
            # Critique
            critique_prompt = self._create_critique_prompt(task, current_solution, approaches)
            critique, pt, ct = self._call_model(critique_prompt)
            steps.append(ReasoningStep(len(steps), critique_prompt, critique, True, time.time(), ct))
            total_prompt_tokens += pt
            total_completion_tokens += ct
            
            # Refine
            refine_prompt = self._create_refine_prompt(task, current_solution, critique)
            refined, pt, ct = self._call_model(refine_prompt)
            steps.append(ReasoningStep(len(steps), refine_prompt, refined, False, time.time(), ct))
            total_prompt_tokens += pt
            total_completion_tokens += ct
            
            # Check convergence
            if self._has_converged(current_solution, refined):
                current_solution = refined
                break
            
            current_solution = refined
        
        # Final verification
        verify_prompt = self._create_final_verification_prompt(task, current_solution)
        verification, pt, ct = self._call_model(verify_prompt)
        steps.append(ReasoningStep(len(steps), verify_prompt, verification, True, time.time(), ct))
        total_prompt_tokens += pt
        total_completion_tokens += ct
        
        # Try to extract from the last step (verification) first, then current_solution
        final_answer = self._extract_answer_for_task(verification, task)
        if not final_answer or not self._extract_grid_from_text(final_answer):
            final_answer = self._extract_answer_for_task(current_solution, task)
        is_correct = self._check_answer(final_answer, task["answer"])

        return ReasoningTrace(
            task_id=task["id"],
            system_name="AdvancedMeta",
            steps=steps,
            final_answer=final_answer,
            ground_truth=task["answer"],
            is_correct=is_correct,
            total_time=time.time() - start_time,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens
        )
    
    def _create_approach_prompt(self, task: Dict, approach_num: int) -> str:
        strategies = [
            "Break down the problem into smaller sub-problems",
            "Work backwards from the desired outcome",
            "Consider analogous simpler cases first"
        ]
        return f"""Solve this spatial reasoning task using this strategy: {strategies[approach_num]}

{task['question']}

Provide your reasoning and answer."""
    
    def _create_critique_prompt(self, task: Dict, solution: str, alternatives: List[str]) -> str:
        return f"""Critically evaluate this solution:

Task: {task['question']}

Current solution:
{solution}

Identify specific errors, gaps in reasoning, or better approaches."""
    
    def _create_refine_prompt(self, task: Dict, solution: str, critique: str) -> str:
        return f"""Refine the solution based on the critique:

Task: {task['question']}

Current solution:
{solution}

Critique:
{critique}

Provide an improved solution."""
    
    def _create_final_verification_prompt(self, task: Dict, solution: str) -> str:
        return f"""Perform final verification:

Task: {task['question']}

Proposed solution:
{solution}

Verify each step and confirm the answer is correct."""
    
    def _has_converged(self, old: str, new: str) -> bool:
        # Simple convergence check
        return old.strip() == new.strip()
    
    def _extract_answer(self, response: str) -> str:
        lines = response.strip().split('\n')
        for line in reversed(lines):
            if "final answer:" in line.lower():
                return line.split(":", 1)[-1].strip()
        return lines[-1].strip()
