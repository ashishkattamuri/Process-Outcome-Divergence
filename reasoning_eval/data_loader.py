"""Load and prepare benchmark datasets - Real ARC-AGI-2 + Spatial Reasoning."""

import json
import random
import requests
from typing import List, Dict, Optional
from pathlib import Path
import os


class DataLoader:
    """Load spatial reasoning benchmarks with real ARC-AGI-2 data."""

    # ARC-AGI-2 GitHub raw URLs
    ARC_BASE_URL = "https://raw.githubusercontent.com/arcprize/ARC-AGI-2/main/data"

    # ARC-AGI-2 EVALUATION task IDs - ALL 120 tasks from official evaluation set
    # Source: https://github.com/arcprize/ARC-AGI-2/blob/main/data/evaluation.txt
    ARC_TASK_IDS = [
        "da515329", "e12f9a14", "88e364bc", "a251c730", "9385bd28",
        "409aa875", "abc82100", "a6f40cea", "d59b0160", "62593bfd",
        "9aaea919", "b9e38dc0", "64efde09", "2b83f449", "eee78d87",
        "195c6913", "db695cfb", "67e490f4", "6e4f6532", "e87109e9",
        "581f7754", "a25697e4", "97d7923e", "58f5dbd5", "1ae2feb7",
        "16de56c4", "b5ca7ac4", "291dc1e1", "446ef5d2", "dd6b8c4b",
        "38007db0", "28a6681f", "8b7bacbf", "edb79dae", "31f7f899",
        "4c3d4a41", "de809cff", "898e7135", "fc7cae8d", "6e453dd6",
        "c4d067a0", "8698868d", "8b9c3697", "89565ca0", "53fb4810",
        "e3721c99", "e8686506", "35ab12c3", "20270e3b", "88bcf3b4",
        "7491f3cf", "7b80bb43", "dfadab01", "a47bf94d", "3dc255db",
        "2c181942", "6ffbe589", "faa9f03d", "332f06d7", "2ba387bc",
        "800d221b", "5dbc8537", "b99e7126", "71e489b6", "3a25b0d8",
        "5545f144", "7c66cb00", "cb2d8a2c", "135a2760", "78332cb0",
        "221dfab4", "271d71e2", "4c416de3", "4e34c42c", "20a9e565",
        "f560132c", "3e6067c3", "7666fa5d", "dbff022c", "db0c5428",
        "45a5af55", "7b0280bc", "0934a4d8", "80a900e0", "4a21e3da",
        "f931b4a8", "142ca369", "7ed72f31", "aa4ec2a5", "21897d95",
        "2d0172a1", "7b3084d4", "b10624e5", "58490d8a", "269e22fb",
        "1818057f", "b6f77b65", "16b78196", "136b0064", "65b59efc",
        "8e5c0c38", "981571dc", "4c7dc4dd", "8f3a5a89", "36a08778",
        "b0039139", "cbebaa4b", "247ef758", "a395ee82", "c7f57c3e",
        "13e47133", "8f215267", "7b5033c1", "e376de54", "a32d8b75",
        "bf45cf4b", "5961cc34", "d8e07eb2", "d35bdbdc", "9bbf930d",
    ]

    @staticmethod
    def fetch_arc_task(task_id: str, cache_dir: Optional[str] = "data/arc_cache") -> Optional[Dict]:
        """Fetch a single ARC-AGI-2 task from GitHub or cache."""
        if cache_dir:
            cache_path = Path(cache_dir) / f"{task_id}.json"
            if cache_path.exists():
                with open(cache_path, 'r') as f:
                    return json.load(f)

        # Try evaluation first (the real benchmark), then training as fallback
        for split in ["evaluation", "training"]:
            url = f"{DataLoader.ARC_BASE_URL}/{split}/{task_id}.json"
            try:
                response = requests.get(url, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    # Cache it
                    if cache_dir:
                        Path(cache_dir).mkdir(parents=True, exist_ok=True)
                        with open(cache_path, 'w') as f:
                            json.dump(data, f)
                    return data
            except Exception:
                continue
        return None

    @staticmethod
    def grid_to_text(grid: List[List[int]]) -> str:
        """Convert a 2D grid to readable text format."""
        return '\n'.join([' '.join(str(cell) for cell in row) for row in grid])

    @staticmethod
    def format_arc_task_for_llm(task_id: str, task_data: Dict) -> Dict:
        """Format an ARC task for LLM consumption."""
        # Build the question with training examples
        question_parts = ["You are given a pattern recognition task. Study the training examples to find the rule, then apply it to the test input.\n"]

        # Add training examples
        for i, example in enumerate(task_data["train"]):
            question_parts.append(f"=== Training Example {i+1} ===")
            question_parts.append(f"Input:\n{DataLoader.grid_to_text(example['input'])}")
            question_parts.append(f"Output:\n{DataLoader.grid_to_text(example['output'])}\n")

        # Add test input
        test_input = task_data["test"][0]["input"]
        test_output = task_data["test"][0]["output"]

        question_parts.append("=== Test ===")
        question_parts.append(f"Input:\n{DataLoader.grid_to_text(test_input)}")
        question_parts.append("\nWhat is the output grid? Provide ONLY the grid with numbers separated by spaces, one row per line.")

        return {
            "id": f"arc_{task_id}",
            "benchmark": "ARC-AGI-2",
            "question": '\n'.join(question_parts),
            "answer": DataLoader.grid_to_text(test_output),
            "task_type": "abstract_reasoning",
            "raw_answer": test_output,  # Keep raw format for flexible matching
            "input_grid": test_input,
            "output_grid": test_output,
            "raw_data": task_data  # Full task data for Poetiq-style verification
        }

    @staticmethod
    def load_arc_agi_tasks(num_tasks: int = 50, cache_dir: str = "data/arc_cache") -> List[Dict]:
        """Load real ARC-AGI-2 tasks from GitHub."""
        tasks = []
        task_ids = DataLoader.ARC_TASK_IDS[:num_tasks]

        print(f"Fetching {len(task_ids)} ARC-AGI-2 tasks...")
        for task_id in task_ids:
            task_data = DataLoader.fetch_arc_task(task_id, cache_dir)
            if task_data:
                formatted = DataLoader.format_arc_task_for_llm(task_id, task_data)
                tasks.append(formatted)

        print(f"Loaded {len(tasks)} ARC-AGI-2 tasks")
        return tasks

    @staticmethod
    def load_spatial_reasoning_tasks(data_file: Optional[str] = None) -> List[Dict]:
        """
        Load curated spatial reasoning tasks from JSON file.

        Args:
            data_file: Path to JSON file. If None, uses default location.

        Returns:
            List of task dictionaries.
        """
        # Find the data file
        if data_file is None:
            # Try multiple locations
            possible_paths = [
                Path(__file__).parent.parent / "data" / "spatial_reasoning_tasks.json",
                Path("data/spatial_reasoning_tasks.json"),
                Path(__file__).parent.parent.parent / "data" / "spatial_reasoning_tasks.json",
            ]
            for path in possible_paths:
                if path.exists():
                    data_file = str(path)
                    break

            if data_file is None:
                raise FileNotFoundError(
                    "Could not find spatial_reasoning_tasks.json. "
                    "Please ensure the data file exists in the data/ directory."
                )

        with open(data_file, 'r') as f:
            tasks = json.load(f)

        print(f"Loaded {len(tasks)} spatial reasoning tasks from {data_file}")
        return tasks

    @staticmethod
    def load_all_tasks(num_arc_tasks: int = 30, include_spatial: bool = True,
                       spatial_data_file: Optional[str] = None) -> List[Dict]:
        """Load all benchmark tasks."""
        tasks = []

        # Load real ARC-AGI-2 tasks
        arc_tasks = DataLoader.load_arc_agi_tasks(num_arc_tasks)
        tasks.extend(arc_tasks)

        # Add spatial reasoning tasks
        if include_spatial:
            spatial_tasks = DataLoader.load_spatial_reasoning_tasks(spatial_data_file)
            tasks.extend(spatial_tasks)
            print(f"Loaded {len(spatial_tasks)} spatial reasoning tasks")

        print(f"Total: {len(tasks)} tasks")
        return tasks

    @staticmethod
    def save_tasks(tasks: List[Dict], filepath: str):
        """Save tasks to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(tasks, f, indent=2)

    @staticmethod
    def load_tasks(filepath: str) -> List[Dict]:
        """Load tasks from JSON file."""
        with open(filepath, 'r') as f:
            return json.load(f)
