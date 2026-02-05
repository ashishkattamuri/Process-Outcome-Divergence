#!/usr/bin/env python3
"""
Improved ARC-AGI-2 experiment with temperature=0 and Best-of-N sampling.

Goal: Get at least SOME correct ARC answers to anchor our negative results.

Approaches:
1. Temperature=0 (deterministic) - standard for ARC solutions
2. Best-of-N with training verification - generate N independent code attempts,
   pick the one that passes the most training examples
"""

import os
import sys
import json
import time
import argparse
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from openai import OpenAI
from reasoning_eval.data_loader import DataLoader


class ImprovedPoetiqSolver:
    """
    Improved Poetiq-style solver with:
    - Configurable temperature (default 0 for deterministic)
    - Best-of-N sampling
    - More iterations
    """

    def __init__(self, client: OpenAI, model: str = "gpt-4.1-mini",
                 temperature: float = 0.0, max_iterations: int = 8,
                 num_samples: int = 1):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_iterations = max_iterations
        self.num_samples = num_samples  # Best-of-N
        self.name = f"ImprovedPoetiq_t{temperature}_n{num_samples}"

    def _call_model(self, prompt: str) -> str:
        """Call the language model."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature
        )
        return response.choices[0].message.content

    def _format_grid(self, grid):
        """Format grid for display."""
        return '\n'.join(' '.join(str(c) for c in row) for row in grid)

    def _extract_code(self, response: str):
        """Extract Python code from model response."""
        import re

        # Try to find code block with ```python
        match = re.search(r'```python\n(.*?)```', response, re.DOTALL)
        if match:
            return match.group(1).strip()

        # Try generic code block
        match = re.search(r'```\n(.*?)```', response, re.DOTALL)
        if match:
            return match.group(1).strip()

        # If no code block, try to find function definition
        if 'def transform' in response:
            lines = response.split('\n')
            code_lines = []
            in_function = False

            for line in lines:
                if 'def transform' in line:
                    in_function = True
                    code_lines.append(line)
                elif in_function:
                    if line.strip() == '' or line.startswith(' ') or line.startswith('\t'):
                        code_lines.append(line)
                    elif line.strip().startswith('#'):
                        code_lines.append(line)
                    elif not line.strip():
                        code_lines.append(line)
                    else:
                        if code_lines:
                            break

            if code_lines:
                return '\n'.join(code_lines)

        return None

    def _test_code(self, code: str, train_examples: list):
        """
        Test generated code against training examples.
        Returns: (num_passed, total, error_msg)
        """
        try:
            exec_globals = {'__builtins__': __builtins__}
            exec(code, exec_globals)

            if 'transform' not in exec_globals:
                return 0, len(train_examples), "No transform function"

            transform_func = exec_globals['transform']
            passed = 0

            for example in train_examples:
                try:
                    result = transform_func(example['input'])
                    if hasattr(result, 'tolist'):
                        result = result.tolist()
                    if result == example['output']:
                        passed += 1
                except Exception:
                    pass

            return passed, len(train_examples), None

        except SyntaxError as e:
            return 0, len(train_examples), f"Syntax error: {e}"
        except Exception as e:
            return 0, len(train_examples), f"Execution error: {e}"

    def _create_prompt(self, task_data: dict) -> str:
        """Create prompt for code generation."""
        train_examples = task_data['train']

        examples_str = ""
        for i, ex in enumerate(train_examples):
            examples_str += f"\n=== Training Example {i+1} ===\n"
            examples_str += f"Input ({len(ex['input'])}x{len(ex['input'][0])}):\n{self._format_grid(ex['input'])}\n"
            examples_str += f"Output ({len(ex['output'])}x{len(ex['output'][0])}):\n{self._format_grid(ex['output'])}\n"

        return f"""You are solving an ARC-AGI puzzle. Study the training examples carefully to find the EXACT transformation rule.

{examples_str}

Write a Python function called `transform(grid)` that takes a 2D list of integers and returns the transformed 2D list.

CRITICAL REQUIREMENTS:
1. Your function MUST produce the EXACT output for ALL training examples
2. Look for patterns in: colors, shapes, positions, symmetry, repetition, scaling
3. The transformation rule must be precise and deterministic
4. Test your logic mentally against each example before writing code

```python
def transform(grid):
    # Your implementation
    pass
```"""

    def _create_refinement_prompt(self, task_data: dict, previous_code: str,
                                   passed: int, total: int, error_msg: str) -> str:
        """Create prompt for code refinement."""
        train_examples = task_data['train']

        feedback = f"Your code passed {passed}/{total} training examples."
        if error_msg:
            feedback += f"\nError: {error_msg}"

        # Show a failing example
        failing_detail = ""
        if passed < total and not error_msg:
            try:
                exec_globals = {'__builtins__': __builtins__}
                exec(previous_code, exec_globals)
                transform_func = exec_globals['transform']

                for i, ex in enumerate(train_examples):
                    try:
                        result = transform_func(ex['input'])
                        if hasattr(result, 'tolist'):
                            result = result.tolist()
                        if result != ex['output']:
                            failing_detail = f"""
Failing on Example {i+1}:
Input:
{self._format_grid(ex['input'])}
Expected:
{self._format_grid(ex['output'])}
Your output:
{self._format_grid(result) if result else 'None'}
"""
                            break
                    except:
                        pass
            except:
                pass

        return f"""Your previous code failed. Fix it.

FEEDBACK: {feedback}
{failing_detail}

PREVIOUS CODE:
```python
{previous_code}
```

Analyze what went wrong. Look more carefully at the pattern.
Write a corrected `transform(grid)` function.

```python
def transform(grid):
    # Corrected implementation
    pass
```"""

    def _single_attempt(self, task_data: dict) -> tuple:
        """
        Single attempt to solve the task.
        Returns: (best_code, best_passed, total)
        """
        train_examples = task_data['train']
        total = len(train_examples)

        # Initial generation
        prompt = self._create_prompt(task_data)
        response = self._call_model(prompt)
        code = self._extract_code(response)

        if not code:
            return None, 0, total

        best_code = code
        best_passed = 0

        # Test and iterate
        for iteration in range(self.max_iterations):
            passed, total, error = self._test_code(code, train_examples)

            if passed > best_passed:
                best_passed = passed
                best_code = code

            if passed == total:
                # Success!
                return code, passed, total

            # Refine
            prompt = self._create_refinement_prompt(task_data, code, passed, total, error)
            response = self._call_model(prompt)
            new_code = self._extract_code(response)

            if new_code:
                code = new_code
            else:
                break

        return best_code, best_passed, total

    def solve(self, task: dict) -> dict:
        """
        Solve an ARC task using Best-of-N sampling.
        """
        task_data = task.get('raw_data')
        if not task_data:
            return {'is_correct': False, 'error': 'No raw data'}

        test_input = task_data['test'][0]['input']
        test_output = task_data['test'][0]['output']

        best_code = None
        best_passed = 0
        total = len(task_data['train'])

        # Best-of-N sampling
        for sample in range(self.num_samples):
            code, passed, _ = self._single_attempt(task_data)
            if passed > best_passed:
                best_passed = passed
                best_code = code
            if passed == total:
                break  # Found perfect solution

        # Apply best code to test
        is_correct = False
        final_answer = ""

        if best_code and best_passed > 0:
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
                final_answer = f"Error: {e}"

        return {
            'task_id': task['id'],
            'is_correct': is_correct,
            'training_passed': best_passed,
            'training_total': total,
            'final_answer': final_answer,
            'ground_truth': self._format_grid(test_output),
        }


def run_experiment(args):
    """Run the improved ARC experiment."""

    # Initialize client
    client = OpenAI()

    # Load tasks
    print(f"Loading {args.num_tasks} ARC-AGI-2 tasks...")
    tasks = DataLoader.load_arc_agi_tasks(args.num_tasks)
    print(f"Loaded {len(tasks)} tasks")

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(f"runs/{timestamp}_improved_arc_t{args.temperature}_n{args.num_samples}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize solver
    solver = ImprovedPoetiqSolver(
        client=client,
        model=args.model,
        temperature=args.temperature,
        max_iterations=args.max_iterations,
        num_samples=args.num_samples
    )

    print(f"\nRunning experiment:")
    print(f"  Model: {args.model}")
    print(f"  Temperature: {args.temperature}")
    print(f"  Max iterations: {args.max_iterations}")
    print(f"  Num samples (Best-of-N): {args.num_samples}")
    print(f"  Tasks: {len(tasks)}")
    print(f"  Workers: {args.workers}")
    print()

    results = []
    correct_count = 0
    training_passed_count = 0
    print_lock = threading.Lock()
    completed_count = [0]  # Use list for mutable reference

    def solve_task(task_tuple):
        """Solve a single task - for parallel execution."""
        idx, task = task_tuple
        # Each thread needs its own client instance
        thread_client = OpenAI()
        thread_solver = ImprovedPoetiqSolver(
            client=thread_client,
            model=args.model,
            temperature=args.temperature,
            max_iterations=args.max_iterations,
            num_samples=args.num_samples
        )
        try:
            result = thread_solver.solve(task)
            return idx, task['id'], result, None
        except Exception as e:
            return idx, task['id'], None, str(e)

    if args.workers > 1:
        # Parallel execution
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(solve_task, (i, task)): i for i, task in enumerate(tasks)}

            for future in as_completed(futures):
                idx, task_id, result, error = future.result()
                completed_count[0] += 1

                with print_lock:
                    if error:
                        print(f"[{completed_count[0]}/{len(tasks)}] {task_id}... ERROR: {error}")
                        results.append({
                            'task_id': task_id,
                            'is_correct': False,
                            'error': error
                        })
                    else:
                        status = "CORRECT" if result['is_correct'] else f"wrong (train: {result['training_passed']}/{result['training_total']})"
                        print(f"[{completed_count[0]}/{len(tasks)}] {task_id}... {status}")
                        results.append(result)

                        if result['is_correct']:
                            correct_count += 1
                        if result['training_passed'] == result['training_total']:
                            training_passed_count += 1
    else:
        # Sequential execution (original behavior)
        for i, task in enumerate(tasks):
            print(f"[{i+1}/{len(tasks)}] {task['id']}...", end=" ", flush=True)

            try:
                result = solver.solve(task)
                results.append(result)

                status = "CORRECT" if result['is_correct'] else f"wrong (train: {result['training_passed']}/{result['training_total']})"
                print(status)

                if result['is_correct']:
                    correct_count += 1
                if result['training_passed'] == result['training_total']:
                    training_passed_count += 1

            except Exception as e:
                print(f"ERROR: {e}")
                results.append({
                    'task_id': task['id'],
                    'is_correct': False,
                    'error': str(e)
                })

    # Summary
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    print(f"Total tasks: {len(tasks)}")
    print(f"Test correct: {correct_count}/{len(tasks)} ({100*correct_count/len(tasks):.1f}%)")
    print(f"Passed all training: {training_passed_count}/{len(tasks)} ({100*training_passed_count/len(tasks):.1f}%)")

    # Save results
    results_file = output_dir / "results.json"
    with open(results_file, 'w') as f:
        json.dump({
            'config': {
                'model': args.model,
                'temperature': args.temperature,
                'max_iterations': args.max_iterations,
                'num_samples': args.num_samples,
                'num_tasks': len(tasks)
            },
            'summary': {
                'test_correct': correct_count,
                'training_passed': training_passed_count,
                'total': len(tasks)
            },
            'results': results
        }, f, indent=2)

    print(f"\nResults saved to: {results_file}")

    # Return for programmatic use
    return correct_count, training_passed_count, len(tasks)


def main():
    parser = argparse.ArgumentParser(description="Improved ARC-AGI-2 experiment")
    parser.add_argument("--model", default="gpt-4.1-mini", help="Model to use")
    parser.add_argument("--temperature", type=float, default=0.0, help="Temperature (0 for deterministic)")
    parser.add_argument("--max-iterations", type=int, default=8, help="Max refinement iterations")
    parser.add_argument("--num-samples", type=int, default=3, help="Best-of-N samples")
    parser.add_argument("--num-tasks", type=int, default=20, help="Number of ARC tasks")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel workers (default: 1 = sequential)")

    args = parser.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
