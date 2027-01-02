"""Notebook settings and the single-GPU benchmark loop."""

import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import torch

from . import models
from . import thinking as inference
from .batching import run_batch
from .benchmarks import BENCHMARKS as SOURCES
from .benchmarks import Benchmark
from .checkpoint import Checkpoint
from .metrics import environment

make_record = Checkpoint.make_record


@dataclass
class ExperimentConfig:
    """Hold notebook settings for a benchmark run."""

    model: str = "Qwen/Qwen3-0.6B"
    benchmark: str = "aime25"
    mode: str = "normal"
    start: int = 0
    end: int | None = 10
    subset_option: str = "start_end"
    indices: list[int] = field(default_factory=list)
    batch_size: int = 1  # Questions sharing one batched forward at each decode step.
    num_gpus: int = 1  # Positive integer; independent dataset shard per GPU.
    log_interval: float | None = None # Seconds between progress updates; None disables them.
    max_reasoning_tokens: int = 512
    max_answer_tokens: int = 256
    top_k: int | None = 2
    fusion: bool = True
    output_probs: bool = False
    save_candidates: bool = False
    separate_prob_threshold: float = 1.0
    separate_decision: str = "prob"
    entropy_threshold: float = 1.0  # Normalized entropy of separate top-k candidates, in [0,1].
    temperature: float = 1.0
    top_p: float = 1.0  # Nucleus cutoff after top-k normalization.
    answer_decode: str = "greedy"  # sampling / greedy, independent of the CoT mode.
    sharp_t: float = 1.0  # Intra-group separate attention; independent of decoding temperature.
    max_physical_slots: int = 32768
    prefill_chunk_size: int = 8
    device: str = "auto"
    dtype: str = "auto"
    seed: int = 42
    model_revision: str = "main"
    dataset_revision: str = "main"
    gpqa_subset: str = "gpqa_diamond"
    local_files_only: bool = False

    def decode_config(self):
        """Build decoding settings from the notebook configuration."""
        return inference.DecodeConfig(
            top_k=self.top_k,
            fusion=self.fusion,
            output_probs=self.output_probs,
            separate_prob_threshold=self.separate_prob_threshold,
            separate_decision=self.separate_decision,
            entropy_threshold=self.entropy_threshold,
            temperature=self.temperature,
            top_p=self.top_p,
            answer_decode=self.answer_decode,
            seed=self.seed,
            sharp_t=self.sharp_t,
            max_reasoning_steps=self.max_reasoning_tokens,
            max_answer_steps=self.max_answer_tokens,
            max_physical_slots=self.max_physical_slots,
        )

    def validate(self):
        """Reject invalid settings before loading data or model weights."""
        if self.log_interval is not None and (
            type(self.log_interval) not in (int, float)
            or not math.isfinite(self.log_interval)
            or self.log_interval <= 0
        ):
            raise ValueError("log_interval must be None or finite and positive")
        if type(self.num_gpus) is not int or self.num_gpus < 1:
            raise ValueError("num_gpus must be a positive integer")
        if self.num_gpus > 1 and self.device == "cpu":
            raise ValueError("num_gpus>1 requires device=cuda or auto")
        if not isinstance(self.save_candidates, bool):
            raise ValueError("save_candidates must be True or False")
        if self.model not in models.SUPPORTED_MODELS or self.benchmark not in SOURCES:
            raise ValueError("Unknown model or benchmark")
        if self.mode not in {"normal", "greedy", "soft", "separate"}:
            raise ValueError("mode must be normal, greedy, soft or separate")
        if (
            type(self.batch_size) is not int
            or self.batch_size < 1
            or type(self.prefill_chunk_size) is not int
            or self.prefill_chunk_size < 1
        ):
            raise ValueError("batch_size and prefill_chunk_size must be positive integers")
        if self.subset_option not in {"start_end", "list"}:
            raise ValueError("subset_option must be start_end or list")
        if self.subset_option == "list":
            if (
                not isinstance(self.indices, list)
                or not self.indices
                or any(type(i) is not int or i < 0 for i in self.indices)
                or len(set(self.indices)) != len(self.indices)
            ):
                raise ValueError("indices must be a nonempty list of unique nonnegative integers")
        elif (
            type(self.start) is not int
            or self.start < 0
            or (self.end is not None and (type(self.end) is not int or self.end <= self.start))
        ):
            raise ValueError("Require 0 <= start < end")
        if self.device not in {"auto", "cpu", "cuda"} or self.dtype not in {
            "auto",
            "float16",
            "float32",
            "bfloat16",
        }:
            raise ValueError("Invalid device or dtype")
        self.decode_config().validate()


def _infer_batch(model, tokenizer, samples, config, on_result, *, benchmark, stats=None):
    """Run one batch and report each finished question."""
    # Keep caller-owned outputs so interrupted/failed requests can be checkpointed.
    results = [inference.GenerationResult() for _ in samples]
    recorded = set()
    stats = stats if stats is not None else {}
    stats.update(
        flops=0,
        unpadded_flops=0,
        padding_flops=0,
        forward_calls=0,
        flops_complete=False,
        flops_by_phase={},
        status="running",
    )
    cuda = str(model.device).startswith("cuda")
    if cuda:
        torch.cuda.synchronize(model.device)
        torch.cuda.reset_peak_memory_stats(model.device)
    started = time.perf_counter()
    last_progress = started
    callback_seconds = 0.0

    def finish(i, error=None, *, completed=True):
        """Save the result and score for one question."""
        nonlocal callback_seconds
        if i in recorded:
            return
        if str(model.device).startswith("cuda") and error is None:
            torch.cuda.synchronize(model.device)

        result, example = results[i], samples[i]
        row = make_record(
            example["question"],
            config.mode,
            result,
            tokenizer,
            time.perf_counter() - started - callback_seconds,
            [error] if error else [],
            output_probs=config.output_probs,
            save_candidates=config.save_candidates,
        )

        predicted = benchmark.extract_answer(row["answer"])
        row.update(
            index=example["index"],
            prompt=example["prompt"],
            choices=example["choices"],
            predicted_answer=predicted,
            gold_answer=example["gold_answer"],
            completed=completed,
            reasoning_tokens=len(result.reasoning_ids),
            answer_tokens=len(result.answer_ids),
            sample_seed=(config.seed + example["index"]) % 2**63,
            answer_parsed=predicted is not None,
            correct=completed
            and not error
            and predicted is not None
            and benchmark.is_correct(predicted, example["gold_answer"]),
        )
        recorded.add(i)
        callback_started = time.perf_counter()
        on_result(row)
        progress("decode", results, force=True)
        callback_seconds += time.perf_counter() - callback_started

    def progress(phase, outputs, force=False):
        """Print the current batch generation counts."""
        nonlocal last_progress
        if config.log_interval is None:
            return
        now = time.perf_counter()
        if force or now - last_progress >= config.log_interval:
            print(
                f"  Batch {phase}: {now - started:.0f}s | finished {len(recorded)}/{len(samples)} | "
                f"CoT steps max={max(len(r.reasoning_ids) for r in outputs)} | "
                f"answer tokens max={max(len(r.answer_ids) for r in outputs)}",
                flush=True,
            )
            last_progress = now

    try:
        run_batch(
            model,
            tokenizer,
            [e["prompt"] for e in samples],
            config.mode,
            config.decode_config(),
            prefill_chunk_size=config.prefill_chunk_size,
            results=results,
            on_complete=finish,
            on_progress=progress,
            sample_seeds=[(config.seed + e["index"]) % 2**63 for e in samples],
            stats=stats,
        )
        stats.update(flops_complete=True, status="completed")
    except KeyboardInterrupt:
        stats.update(flops_complete=False, status="interrupted")
        for i in range(len(samples)):
            finish(i, "interrupted", completed=False)
        raise
    except (RuntimeError, ValueError) as error:
        stats.update(flops_complete=False, status="failed")
        # A failed shared forward fails the unfinished rows, preserving earlier rows.
        for i in range(len(samples)):
            finish(i, f"{type(error).__name__}: {error}")
    finally:
        seconds = time.perf_counter() - started - callback_seconds
        tokens = sum(len(r.reasoning_ids) + len(r.answer_ids) for r in results)
        stats.update(
            inference_seconds=seconds,
            generated_tokens=tokens,
            generated_tokens_per_second=tokens / seconds if seconds else None,
            peak_memory_allocated_bytes=torch.cuda.max_memory_allocated(model.device)
            if cuda
            else None,
            peak_memory_reserved_bytes=torch.cuda.max_memory_reserved(model.device)
            if cuda
            else None,
        )


def run_benchmark(config, output_path=None, *, resume=False):
    """Run a benchmark and save results as questions finish."""
    config.validate()
    output_path = (
        Path(output_path)
        if output_path
        else Path("results")
        / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_{config.benchmark}_{config.mode}.json")
    )
    if config.num_gpus > 1:
        from .multi_gpu import MultiGPU

        return MultiGPU(config, output_path, resume=resume).run()

    started = time.perf_counter()
    benchmark = Benchmark.create(
        config.benchmark,
        seed=config.seed,
        revision=config.dataset_revision,
        gpqa_subset=config.gpqa_subset,
    )
    examples, metadata = benchmark.load(
        start=config.start,
        end=config.end,
        subset_option=config.subset_option,
        indices=config.indices,
    )
    dataset_seconds = time.perf_counter() - started
    checkpoint = Checkpoint(config, examples, metadata, output_path, resume)
    report = checkpoint.report
    report["timing"]["dataset_load_seconds"] += dataset_seconds
    pending = checkpoint.pending(examples)
    if not pending:
        report["status"] = "completed"
        checkpoint.save()
        return report

    # Load one shared copy of weights before starting the inference timer.
    torch.manual_seed(config.seed)
    started = time.perf_counter()
    model, tokenizer = models.load_model(
        model_id=config.model,
        device=config.device,
        dtype=config.dtype,
        revision=config.model_revision,
        local_files_only=config.local_files_only,
    )
    report["timing"]["model_load_seconds"] += time.perf_counter() - started
    report["environment"].update(environment(model, tokenizer))
    report["model_config"] = model.config.to_dict()
    report["status"] = "running"
    checkpoint.start()
    checkpoint.save()

    try:
        for offset in range(0, len(pending), config.batch_size):
            batch = pending[offset : offset + config.batch_size]
            print(f"Starting tensor batch: indices {[e['index'] for e in batch]}", flush=True)
            batch_started = time.perf_counter()
            stats = dict(
                indices=[e["index"] for e in batch],
                wall_seconds=0.0,
                status="running",
                flops_complete=False,
            )
            report["batches"].append(stats)
            checkpoint.save()

            def record(row):
                """Save a completed sample and print its prediction."""
                stats["wall_seconds"] = time.perf_counter() - batch_started
                checkpoint.add_result(row)
                print(
                    f"[{report['summary']['total']}/{len(examples)}] index={row['index']} "
                    f"pred={row['predicted_answer']} gold={row['gold_answer']} "
                    f"correct={row['correct']} latency={row['time']:.2f}s completed={row['completed']}",
                    flush=True,
                )

            try:
                _infer_batch(
                    model, tokenizer, batch, config, record, benchmark=benchmark, stats=stats
                )
            finally:
                stats["wall_seconds"] = time.perf_counter() - batch_started
        report["status"] = "completed"
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        print("Interrupted; completed questions are saved. Use resume=True to continue.")
    finally:
        checkpoint.save()
    summary = report["summary"]
    print(
        f"{report['status']}: {summary['correct']}/{summary['total']} | "
        f"accuracy={summary['accuracy_percent']}% | "
        f"benchmark wall={report['timing']['benchmark_wall_seconds']:.2f}s\nSaved: {output_path}"
    )
    return report
