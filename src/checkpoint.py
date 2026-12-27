"""Save readable results, validate resume and track experiment progress."""

import hashlib
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .metrics import FLOP_CONVENTION, environment, source_signature

SCHEMA_VERSION = 2


class Checkpoint:
    """Save experiment results and support resuming a run."""

    def __init__(self, config, examples, metadata, path, resume=False, *, multi=False):
        """Create or resume a report for this experiment."""
        self.path = Path(path)
        if self.path.exists() and not resume:
            raise ValueError("Output file exists; use resume=True or a new path")
        self.report = self._create(config, examples, metadata, self.path, resume, multi=multi)
        self.report["output_path"] = str(self.path)
        self.order = {example["index"]: i for i, example in enumerate(examples)}
        self.requested = len(examples)
        self.multi = multi
        self.started = None

    def pending(self, examples):
        """Return questions without a completed result."""
        done = {row["index"] for row in self.report["results"] if row.get("completed", True)}
        return [example for example in examples if example["index"] not in done]

    def start(self):
        """Start timing this run, including earlier attempts."""
        self.wall_key = "parallel_wall_seconds" if self.multi else "benchmark_wall_seconds"
        self.previous_wall = self.report["timing"][self.wall_key]
        self.started = time.perf_counter()

    def add_result(self, row):
        """Save a completed or partial result for one question."""
        self.report["results"] = [r for r in self.report["results"] if r["index"] != row["index"]]
        self.report["results"].append(row)
        self.save()

    def save(self):
        """Update and save the experiment report."""
        report = self.report
        report["results"].sort(key=lambda row: self.order[row["index"]])
        report["summary"] = self.summary(report["results"], self.requested)
        timing = report["timing"]
        wall_key = "parallel_wall_seconds" if self.multi else "benchmark_wall_seconds"
        if self.started is not None:
            timing[wall_key] = self.previous_wall + time.perf_counter() - self.started
        timing["total_seconds"] = sum(
            timing.get(key, 0) for key in ("dataset_load_seconds", "model_load_seconds", wall_key)
        )
        wall = timing["total_seconds"] if self.multi else timing[wall_key]
        report["summary"]["questions_per_second"] = (
            report["summary"]["total"] / wall if wall else None
        )
        self._compute(report)
        self._write(report, self.path)

    @staticmethod
    def make_record(
        question,
        mode,
        result,
        tokenizer,
        elapsed,
        errors,
        *,
        output_probs=False,
        save_candidates=False,
    ):
        """Build a readable result from generated tokens and metrics."""

        def token_text(token_id):
            """Decode one token without losing incomplete UTF-8 bytes."""
            text = tokenizer.decode(
                [token_id], skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            # Một token byte có thể chỉ là một phần ký tự UTF-8. Giữ biểu diễn
            # tokenizer nếu decode riêng nó tạo ký tự lỗi, thay vì lưu mất thông tin.
            return tokenizer.convert_ids_to_tokens(token_id) if "\ufffd" in text else text

        # Separate readable text from generation limits/errors.
        limits = []
        if result.forced_close:
            limits.append(result.forced_close)
        if result.stop_reason == "answer_limit" and not errors:
            limits.append("answer_limit")

        record = {
            "question": question,
            "thinking_mode": mode,
            "CoT": tokenizer.decode(result.reasoning_ids, skip_special_tokens=False),
            "answer": tokenizer.decode(result.answer_ids, skip_special_tokens=False),
            "time": elapsed,  # Giây, chỉ tính inference; không tính load model/ghi file.
            "errors/limits": {"errors": list(errors), "limits": limits},
        }
        groups = [g for g in result.groups if g["kind"].startswith("reasoning_")]
        counts = [len(g["token_ids"]) for g in groups]
        steps = len(result.reasoning_ids)
        flops = sum(result.flops_by_phase.values())

        record.update(
            prompt_tokens=result.prompt_tokens,
            reasoning_steps=steps,
            reasoning_total_candidates=sum(counts),
            answer_steps=len(result.answer_ids),
            expanded_reasoning_steps=sum(n > 1 for n in counts),
            reasoning_expansion_rate=sum(n > 1 for n in counts) / steps if steps else 0.0,
            reasoning_mean_candidates=sum(counts) / steps if steps else 0.0,
            reasoning_max_candidates=max(counts, default=0),
            stop_reason="error" if errors else result.stop_reason,
            forced_close=result.forced_close,
            flops=flops,
            tflops=flops / 1e12,
            flops_by_phase=dict(result.flops_by_phase),
            flops_scope="unpadded_dense_matmuls",
            flops_complete=not bool(errors),
        )

        # Candidate traces and attention diagnostics are independent opt-in outputs.
        if save_candidates or output_probs:
            record["CoT_retained_mass"] = [group["retained_mass"] for group in groups]
        if save_candidates:
            record["CoT_candidates"] = [
                [token_text(token_id) for token_id in group["token_ids"]] for group in groups
            ]

        if mode == "separate" and output_probs:
            # Cùng thứ tự step/ứng viên với CoT_candidates; p_decode là prior trong nhóm.
            record["CoT_probs"] = []
            record["attention_group_mass"] = []
            for group in groups:
                candidates = []
                for i, token_id in enumerate(group["token_ids"]):
                    decoding_p = group.get("priors", [None] * len(group["token_ids"]))[i]
                    attention_p = (
                        group["attention_p"][i] if group.get("attention_p") is not None else None
                    )
                    candidates.append(
                        {
                            "token": token_text(token_id),
                            "decoding_p": decoding_p,
                            "attention_p": attention_p,
                            "delta": attention_p - decoding_p
                            if attention_p is not None and decoding_p is not None
                            else None,
                        }
                    )
                record["CoT_probs"].append(candidates)
                record["attention_group_mass"].append(group.get("attention_group_mass"))
        return record

    @staticmethod
    def _write(report, path):
        """Write the report safely to a JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        temporary.replace(path)

    @staticmethod
    def summary(results, requested):
        """Summarize completed questions and their scores."""
        partial = sum(not row.get("completed", True) for row in results)
        results = [row for row in results if row.get("completed", True)]
        correct = sum(row["correct"] for row in results)
        total = len(results)
        summary = {
            "correct": correct,
            "total": total,
            "requested": requested,
            "partial": partial,
            "accuracy_percent": 100 * correct / total if total else None,
            "errors": sum(bool(row["errors/limits"]["errors"]) for row in results),
            "unparsed": sum(row["predicted_answer"] is None for row in results),
            "limited": sum(bool(row["errors/limits"]["limits"]) for row in results),
            "summed_question_latency_seconds": sum(row["time"] for row in results),
        }
        for key in (
            "reasoning_steps",
            "reasoning_total_candidates",
            "answer_steps",
            "expanded_reasoning_steps",
            "flops",
        ):
            summary[key] = sum(row.get(key, 0) for row in results)
        summary["tflops"] = summary["flops"] / 1e12
        return summary

    @staticmethod
    def _create(config, examples, dataset_info, output_path, resume, *, multi=False):
        """Create a new report or resume an existing one."""
        signature = hashlib.sha256(json.dumps(examples, sort_keys=True).encode()).hexdigest()
        if resume:
            report = json.loads(output_path.read_text(encoding="utf-8"))
            if report["config"] != asdict(config) or report["selection_sha256"] != signature:
                raise ValueError("Resume config or dataset selection differs from saved run")
            if (
                report.get("schema_version") != SCHEMA_VERSION
                or report["environment"].get("source_sha256") != source_signature()
            ):
                raise ValueError("Resume schema/source differs; use a new output file")
            return report
        env = environment()
        if multi:
            env.update(execution="one_process_per_gpu", num_gpus=config.num_gpus)
        timing = (
            ("dataset_load_seconds", "parallel_wall_seconds", "total_seconds")
            if multi
            else ("dataset_load_seconds", "model_load_seconds", "benchmark_wall_seconds")
        )
        return {
            "schema_version": SCHEMA_VERSION,
            "config": asdict(config),
            "dataset": dataset_info,
            "selection_sha256": signature,
            "status": "running",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "environment": env,
            "seed_scheme": "(seed + original_dataset_index) mod 2**63; independent torch.Generator per sample",
            "timing": dict.fromkeys(timing, 0.0),
            "results": [],
            "batches": [],
        }

    @staticmethod
    def _compute(report):
        """Summarize compute across all attempted batches."""
        batches = report["batches"]
        compute = {"convention": FLOP_CONVENTION}
        for key in ("flops", "unpadded_flops", "padding_flops", "forward_calls"):
            compute[key] = sum(b.get(key, 0) for b in batches)
        compute["tflops"] = compute["flops"] / 1e12
        compute["flops_complete"] = report["status"] == "completed" and all(
            b.get("flops_complete", False) for b in batches
        )
        phases = {phase for b in batches for phase in b.get("flops_by_phase", {})}
        compute["flops_by_phase"] = {
            phase: sum(b.get("flops_by_phase", {}).get(phase, 0) for b in batches)
            for phase in sorted(phases)
        }
        for key in ("peak_memory_allocated_bytes", "peak_memory_reserved_bytes"):
            compute[key] = max((b[key] for b in batches if b.get(key) is not None), default=None)
        seconds = sum(b.get("inference_seconds", 0) for b in batches)
        tokens = sum(b.get("generated_tokens", 0) for b in batches)
        compute["aggregate_batch_tokens_per_second"] = tokens / seconds if seconds else None
        wall = report["timing"].get(
            "parallel_wall_seconds", report["timing"].get("benchmark_wall_seconds", 0)
        )
        compute["generated_tokens_per_second"] = tokens / wall if wall else None
        compute["throughput_scope"] = (
            "includes retried/partial tokens; wall includes checkpointing and, for multi-GPU, child model loading"
        )
        report["compute"] = compute
