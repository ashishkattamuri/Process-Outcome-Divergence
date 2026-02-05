"""
Poetiq-style solver with code generation and verification.

Key difference from naive meta-systems:
- Generates Python code to transform grids
- Actually TESTS code against training examples
- Uses concrete pass/fail feedback for refinement
- Iterates until code works on ALL training examples
"""

import time
import re
import traceback
from typing import List, Dict, Tuple, Optional
from openai import OpenAI

from reasoning_eval.data_structures import ReasoningTrace, ReasoningStep


class PoetiqStyleSolver:
    """
    Implements Poetiq's core insight: generate code, test it, refine based on concrete feedback.
    """

    def __init__(self, client: OpenAI, model: str = "gpt-4.1-mini", max_iterations: int = 5, mock_mode: bool = False):
        self.client = client
        self.model = model
        self.max_iterations = max_iterations
        self.mock_mode = mock_mode
        self.name = "PoetiqStyle"

    def _call_model(self, prompt: str) -> Tuple[str, int, int]:
        """Call the language model."""
        if self.mock_mode:
            return "def transform(grid): return grid", 100, 50

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )
        content = response.choices[0].message.content
        return content, response.usage.prompt_tokens, response.usage.completion_tokens

    def _format_grid(self, grid: List[List[int]]) -> str:
        """Format grid for display."""
        return '\n'.join(' '.join(str(c) for c in row) for row in grid)

    def _extract_code(self, response: str) -> Optional[str]:
        """Extract Python code from model response."""
        # Try to find code block with ```python
        match = re.search(r'```python\n(.*?)```', response, re.DOTALL)
        if match:
            code = match.group(1).strip()
            # Remove any trailing backticks
            code = code.replace('```', '').strip()
            return code

        # Try generic code block
        match = re.search(r'```\n(.*?)```', response, re.DOTALL)
        if match:
            code = match.group(1).strip()
            code = code.replace('```', '').strip()
            return code

        # If no code block, try to find function definition directly
        if 'def transform' in response:
            lines = response.split('\n')
            code_lines = []
            in_function = False
            indent_level = 0

            for line in lines:
                if 'def transform' in line:
                    in_function = True
                    code_lines.append(line)
                    indent_level = len(line) - len(line.lstrip())
                elif in_function:
                    if line.strip() == '':
                        code_lines.append(line)
                    elif line.startswith(' ' * (indent_level + 1)) or line.startswith('\t'):
                        code_lines.append(line)
                    elif line.strip().startswith('#'):
                        code_lines.append(line)
                    else:
                        break

            if code_lines:
                return '\n'.join(code_lines)

        return None

    def _test_code(self, code: str, train_examples: List[Dict]) -> Tuple[bool, str, List[Dict]]:
        """
        Test generated code against training examples.
        Returns: (all_passed, feedback_message, detailed_results)
        """
        results = []

        try:
            # Create a safe execution environment
            exec_globals = {'__builtins__': __builtins__}
            exec(code, exec_globals)

            if 'transform' not in exec_globals:
                return False, "Code does not define a 'transform' function", []

            transform_func = exec_globals['transform']

            all_passed = True
            for i, example in enumerate(train_examples):
                input_grid = example['input']
                expected_output = example['output']

                try:
                    actual_output = transform_func(input_grid)

                    # Convert to list if numpy array
                    if hasattr(actual_output, 'tolist'):
                        actual_output = actual_output.tolist()

                    passed = actual_output == expected_output

                    results.append({
                        'example': i + 1,
                        'passed': passed,
                        'input': input_grid,
                        'expected': expected_output,
                        'actual': actual_output
                    })

                    if not passed:
                        all_passed = False

                except Exception as e:
                    results.append({
                        'example': i + 1,
                        'passed': False,
                        'error': str(e),
                        'input': input_grid,
                        'expected': expected_output
                    })
                    all_passed = False

            # Generate feedback message
            if all_passed:
                feedback = f"All {len(train_examples)} training examples passed!"
            else:
                failed = [r for r in results if not r['passed']]
                feedback = f"Failed on {len(failed)}/{len(train_examples)} examples:\n"
                for r in failed[:2]:  # Show first 2 failures
                    if 'error' in r:
                        feedback += f"  Example {r['example']}: Error - {r['error']}\n"
                    else:
                        feedback += f"  Example {r['example']}: Expected output shape {len(r['expected'])}x{len(r['expected'][0]) if r['expected'] else 0}, got {len(r['actual']) if r['actual'] else 0}x{len(r['actual'][0]) if r['actual'] and r['actual'] else 0}\n"

            return all_passed, feedback, results

        except SyntaxError as e:
            return False, f"Syntax error in code: {e}", []
        except Exception as e:
            return False, f"Error executing code: {e}", []

    def _create_initial_prompt(self, task_data: Dict) -> str:
        """Create prompt for initial code generation."""
        train_examples = task_data['train']

        examples_str = ""
        for i, ex in enumerate(train_examples):
            examples_str += f"\n=== Training Example {i+1} ===\n"
            examples_str += f"Input ({len(ex['input'])}x{len(ex['input'][0])}):\n{self._format_grid(ex['input'])}\n"
            examples_str += f"Output ({len(ex['output'])}x{len(ex['output'][0])}):\n{self._format_grid(ex['output'])}\n"

        return f"""You are solving an ARC-AGI puzzle. Analyze the training examples to find the transformation rule.

{examples_str}

Write a Python function called `transform(grid)` that takes a 2D list of integers and returns the transformed 2D list.

Requirements:
1. The function must work for ALL training examples above
2. Find the SINGLE rule that explains all input→output transformations
3. Return only the Python code, no explanation

```python
def transform(grid):
    # Your implementation here
    pass
```"""

    def _create_refinement_prompt(self, task_data: Dict, previous_code: str, feedback: str, failed_results: List[Dict]) -> str:
        """Create prompt for code refinement based on test feedback."""

        # Show specific failures
        failure_details = ""
        for r in failed_results[:2]:
            if not r['passed']:
                failure_details += f"\nExample {r['example']} FAILED:\n"
                failure_details += f"Input:\n{self._format_grid(r['input'])}\n"
                failure_details += f"Expected:\n{self._format_grid(r['expected'])}\n"
                if 'actual' in r and r['actual']:
                    failure_details += f"Your output:\n{self._format_grid(r['actual'])}\n"
                if 'error' in r:
                    failure_details += f"Error: {r['error']}\n"

        return f"""Your previous code failed testing. Fix it based on this feedback:

FEEDBACK: {feedback}

FAILURE DETAILS:{failure_details}

YOUR PREVIOUS CODE:
```python
{previous_code}
```

Analyze what went wrong and write a corrected `transform(grid)` function.
Focus on what pattern you missed or got wrong.

```python
def transform(grid):
    # Corrected implementation
    pass
```"""

    def solve(self, task: Dict) -> ReasoningTrace:
        """
        Solve an ARC task using code generation and verification.
        """
        start_time = time.time()
        steps = []
        total_prompt_tokens = 0
        total_completion_tokens = 0

        # Get task data (need raw format with train/test examples)
        task_data = task.get('raw_data', None)

        if not task_data:
            # If no raw data, we can't do code verification
            # Fall back to direct answer
            return self._fallback_solve(task, start_time)

        train_examples = task_data['train']
        test_input = task_data['test'][0]['input']
        test_output = task_data['test'][0]['output']

        # Initial code generation
        prompt = self._create_initial_prompt(task_data)
        response, pt, ct = self._call_model(prompt)
        steps.append(ReasoningStep(0, prompt, response, False, time.time(), ct))
        total_prompt_tokens += pt
        total_completion_tokens += ct

        code = self._extract_code(response)
        best_code = code
        best_score = 0

        # Iterative refinement loop
        for iteration in range(self.max_iterations):
            if not code:
                # Failed to extract code, try again
                prompt = self._create_initial_prompt(task_data) + "\n\nIMPORTANT: Return ONLY valid Python code for the transform function."
                response, pt, ct = self._call_model(prompt)
                steps.append(ReasoningStep(len(steps), prompt, response, False, time.time(), ct))
                total_prompt_tokens += pt
                total_completion_tokens += ct
                code = self._extract_code(response)
                continue

            # Test the code
            all_passed, feedback, results = self._test_code(code, train_examples)

            # Record verification step
            verification_response = f"Testing code against {len(train_examples)} examples...\n{feedback}"
            steps.append(ReasoningStep(len(steps), "[VERIFICATION]", verification_response, True, time.time(), 0))

            # Track best code
            passed_count = sum(1 for r in results if r['passed'])
            if passed_count > best_score:
                best_score = passed_count
                best_code = code

            if all_passed:
                # Success! Apply to test input
                break

            # Refine based on feedback
            failed_results = [r for r in results if not r['passed']]
            prompt = self._create_refinement_prompt(task_data, code, feedback, failed_results)
            response, pt, ct = self._call_model(prompt)
            steps.append(ReasoningStep(len(steps), prompt, response, False, time.time(), ct))
            total_prompt_tokens += pt
            total_completion_tokens += ct

            code = self._extract_code(response)

        # Apply best code to test input
        final_answer = ""
        is_correct = False

        if best_code:
            try:
                exec_globals = {'__builtins__': __builtins__}
                exec(best_code, exec_globals)
                if 'transform' in exec_globals:
                    result = exec_globals['transform'](test_input)
                    if hasattr(result, 'tolist'):
                        result = result.tolist()
                    final_answer = self._format_grid(result)
                    is_correct = (result == test_output)
            except Exception as e:
                final_answer = f"Error applying transform: {e}"

        return ReasoningTrace(
            task_id=task["id"],
            system_name="PoetiqStyle",
            steps=steps,
            final_answer=final_answer,
            ground_truth=self._format_grid(test_output),
            is_correct=is_correct,
            total_time=time.time() - start_time,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens
        )

    def _fallback_solve(self, task: Dict, start_time: float) -> ReasoningTrace:
        """Fallback for tasks without raw data."""
        prompt = f"Solve this task:\n{task['question']}\n\nProvide only the final answer."
        response, pt, ct = self._call_model(prompt)

        step = ReasoningStep(0, prompt, response, False, time.time(), ct)

        return ReasoningTrace(
            task_id=task["id"],
            system_name="PoetiqStyle",
            steps=[step],
            final_answer=response,
            ground_truth=task.get("answer", ""),
            is_correct=False,
            total_time=time.time() - start_time,
            prompt_tokens=pt,
            completion_tokens=ct
        )
