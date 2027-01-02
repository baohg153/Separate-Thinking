"""Benchmark loading, prompts and deterministic final-answer parsing."""

import re
from fractions import Fraction

BENCHMARKS = {
    "gsm8k": ("openai/gsm8k", "main", "test"),
    "aime24": ("HuggingFaceH4/aime_2024", "default", "train"),
    "aime25": ("MathArena/aime_2025", "default", "train"),
    "math500": ("HuggingFaceH4/MATH-500", "default", "test"),
    "gpqa": ("fingertap/GPQA-Diamond", "default", "test"),
    "gpqa_diamond": ("fingertap/GPQA-Diamond", "default", "test"),
}


class Benchmark:
    """Load numeric benchmark questions and parse their final answers."""

    def __init__(self, name, seed=42, revision="main", gpqa_subset="gpqa_diamond"):
        """Store the benchmark source and run settings."""
        if name not in BENCHMARKS:
            raise ValueError(f"Choose benchmark from {tuple(BENCHMARKS)}")
        self.name, self.seed, self.revision = name, seed, revision
        self.gpqa_subset = "gpqa_diamond" if name == "gpqa_diamond" else gpqa_subset
        self.source = BENCHMARKS[name]

    @classmethod
    def create(cls, name, **kwargs):
        """Create the parser for the selected benchmark."""
        parsers = {
            "gpqa": GPQA_Benchmark,
            "gpqa_diamond": GPQA_Benchmark,
            "math500": MATH500_Benchmark,
        }
        return parsers.get(name, cls)(name, **kwargs)

    @staticmethod
    def _last_box(text):
        """Extract the last boxed answer from text."""
        starts = list(re.finditer(r"\\boxed\s*\{", text))
        if not starts:
            return None
        start = starts[-1].end()
        depth = 1
        for index in range(start, len(text)):
            depth += (text[index] == "{") - (text[index] == "}")
            if depth == 0:
                return text[start:index]
        return None

    def _answer_text(self, text):
        """Read the last answer marker, boxed value or standalone final line."""
        text = str(text).strip()
        if not text:
            return None
        markers = list(
            re.finditer(r"####\s*|(?:final\s+answer|answer)\s*(?:is\s*|[:=]\s*)", text, re.I)
        )
        candidate = text[markers[-1].end() :].strip() if markers else text
        if not candidate:
            return None  # Model có thể dừng ngay sau marker, chưa sinh đáp án.
        boxed = self._last_box(candidate)
        candidate = boxed if boxed is not None else candidate.splitlines()[-1].strip()
        candidate = candidate.replace("\\(", "").replace("\\)", "")
        candidate = candidate.strip().rstrip(".").strip("$* ")
        return candidate

    def extract_answer(self, text):
        """Return an exact canonical number, or None for an unclear answer."""
        candidate = self._answer_text(text)
        if candidate is None:
            return None
        candidate = re.sub(
            r"\\(?:dfrac|tfrac|frac)\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1/\2", candidate
        )
        candidate = candidate.replace("\\,", "").replace("−", "-").replace(" ", "")
        # Only remove properly grouped thousands separators, never a decimal comma.
        candidate = re.sub(r"(?<=\d),(?=\d{3}(?:,|\.|$))", "", candidate)
        number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
        if not re.fullmatch(rf"{number}(?:/{number})?", candidate):
            return None
        try:
            parts = candidate.split("/")
            value = (
                Fraction(parts[0]) / Fraction(parts[1]) if len(parts) == 2 else Fraction(candidate)
            )
            return str(value)
        except (ValueError, ZeroDivisionError):
            return None

    def is_correct(self, predicted, gold):
        """Compare a parsed answer with the reference answer."""
        return predicted is not None and predicted == gold

    def normalize_row(self, row, index):
        """Prepare one numeric question and its reference answer."""
        benchmark = self.name
        question = row["question" if benchmark == "gsm8k" else "problem"].strip()
        gold = self.extract_answer(row["answer"])
        if gold is None:
            raise ValueError(f"Cannot parse gold answer at dataset index {index}")
        choices = None
        prompt = (
            question
            + "\n\nEnd your final response with 'Final answer:' followed by only your numeric answer."
        )
        if benchmark.startswith("aime"):
            prompt += " The answer is an integer from 0 to 999."
        return {
            "index": index,
            "question": question,
            "prompt": prompt,
            "choices": choices,
            "gold_answer": gold,
        }

    def _load_dataset(self):
        """Load the configured Hugging Face split."""
        from datasets import load_dataset

        dataset_id, subset, split = self.source
        return load_dataset(dataset_id, subset, split=split, revision=self.revision)

    def load(self, start=0, end=None, subset_option="start_end", indices=None):
        """Load selected benchmark questions and their metadata."""
        benchmark = self.name
        dataset_id, subset, split = self.source
        revision = self.revision
        dataset = self._load_dataset()
        # Select by original dataset index, retaining the user's explicit ordering.
        if subset_option == "list":
            if (
                not isinstance(indices, list)
                or not indices
                or any(type(i) is not int or not 0 <= i < len(dataset) for i in indices)
                or len(set(indices)) != len(indices)
            ):
                raise ValueError(f"indices must be nonempty, unique integers in [0,{len(dataset)})")
            selected = indices
            start, end = None, None  # Range fields are unused in list mode.
        elif subset_option == "start_end":
            end = len(dataset) if end is None else end
            if (
                not isinstance(start, int)
                or not isinstance(end, int)
                or not 0 <= start < end <= len(dataset)
            ):
                raise ValueError(f"Require 0 <= start < end <= {len(dataset)}; got [{start},{end})")
            selected = range(start, end)
        else:
            raise ValueError("subset_option must be start_end or list")
        # Normalize prompts/gold answers and capture reproducibility metadata.
        rows = [self.normalize_row(dataset[i], i) for i in selected]
        metadata = {
            "dataset_id": dataset_id,
            "subset": subset,
            "split": split,
            "revision": revision,
            "fingerprint": dataset._fingerprint,
            "dataset_size": len(dataset),
            "start": start,
            "end": end,
            "prompt_version": "zero_shot_final_answer_v1",
        }
        if benchmark in {"gpqa", "gpqa_diamond"}:
            metadata["prompt_version"] = "gpqa_diamond_public_fixed_choices_v1"
        if benchmark == "math500":
            metadata.update(
                prompt_version="zero_shot_math500_boxed_v1",
                answer_grader=f"math-verify=={self.grader_version}",
            )
        metadata["subset_option"] = subset_option
        if subset_option == "list":
            metadata["indices"] = list(selected)
        return rows, metadata


class MATH500_Benchmark(Benchmark):
    """Load MATH500 and compare mathematical answers by equivalence."""

    def __init__(self, *args, **kwargs):
        """Prepare the math grader before loading model weights."""
        super().__init__(*args, **kwargs)
        from importlib.metadata import version
        from math_verify import LatexExtractionConfig, parse, verify

        self.parse, self.verify = parse, verify
        self.extraction = [LatexExtractionConfig()]
        self.grader_version = version("math-verify")

    def extract_answer(self, text):
        """Keep the final number or mathematical expression as JSON text."""
        return super().extract_answer(text) or self._answer_text(text)

    def normalize_row(self, row, index):
        """Ask for a boxed mathematical answer, including nonnumeric answers."""
        example = super().normalize_row(row, index)
        example["prompt"] = example["question"] + (
            "\n\nEnd your final response with 'Final answer:' followed by "
            r"only your answer in \boxed{...}."
        )
        return example

    def is_correct(self, predicted, gold):
        """Check exact matches or equivalent mathematical expressions."""
        if not predicted:
            return False
        if predicted == gold:
            return True
        # Parse only the extracted final answers, never the reasoning trace.
        options = dict(extraction_config=self.extraction, fallback_mode="no_fallback")
        reference = self.parse(f"${gold}$", **options)
        answer = self.parse(f"${predicted}$", **options)
        return bool(reference and answer and self.verify(reference, answer))


class GPQA_Benchmark(Benchmark):
    """Load GPQA questions and parse multiple-choice answers."""

    def extract_answer(self, text):
        """Return one letter A/B/C/D, or None for an unclear answer."""
        candidate = self._answer_text(text)
        match = re.fullmatch(r"\(?([A-D])\)?[.)]?", candidate, re.I) if candidate else None
        return match[1].upper() if match else None

    def normalize_row(self, row, index):
        """Keep the public dataset's question, choices and answer order."""
        question = row["question"].strip()  # Answer choices are already in the question.
        gold = self.extract_answer(row["answer"])
        if not question or gold is None:
            raise ValueError(f"Invalid GPQA-Diamond row at dataset index {index}")
        prompt = question + (
            "\n\nEnd your final response with 'Final answer:' followed by "
            "exactly one letter: A, B, C or D."
        )
        return {
            "index": index,
            "question": question,
            "prompt": prompt,
            "choices": None,
            "gold_answer": gold,
        }

    def _load_dataset(self):
        """Load public GPQA-Diamond without a Hugging Face token."""
        from datasets import load_dataset

        if self.gpqa_subset != "gpqa_diamond":
            raise ValueError("The public source supports only gpqa_diamond")
        dataset_id, subset, split = self.source
        return load_dataset(dataset_id, subset, split=split, revision=self.revision, token=False)
