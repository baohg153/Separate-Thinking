"""Run independent dataset shards in one process per GPU."""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import torch

from .benchmarks import Benchmark
from .checkpoint import Checkpoint


class MultiGPU:
    """Run benchmark shards in separate GPU processes."""

    def __init__(self, config, output_path=None, *, resume=False):
        """Store the settings for a multi-GPU run."""
        self.config, self.resume = config, resume
        self.output_path = (
            Path(output_path)
            if output_path
            else Path("results")
            / (
                datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                + f"_{config.benchmark}_{config.mode}.json"
            )
        )
        self.output_path = self.output_path.resolve()
        self.workers = []

    def _prepare(self):
        """Validate GPUs and prepare questions and results."""
        config = self.config
        config.validate()
        available = torch.cuda.device_count()
        if available < config.num_gpus:
            raise ValueError(
                f"num_gpus={config.num_gpus} requires at least {config.num_gpus} GPUs visible to PyTorch; found {available}"
            )
        started = time.perf_counter()
        self.benchmark = Benchmark.create(
            config.benchmark,
            seed=config.seed,
            revision=config.dataset_revision,
            gpqa_subset=config.gpqa_subset,
        )
        self.examples, metadata = self.benchmark.load(
            start=config.start,
            end=config.end,
            subset_option=config.subset_option,
            indices=config.indices,
        )
        self.checkpoint = Checkpoint(
            config, self.examples, metadata, self.output_path, self.resume, multi=True
        )
        self.report = self.checkpoint.report
        self.report["timing"]["dataset_load_seconds"] += time.perf_counter() - started
        self.report.update(status="running", worker_errors=[])
        self.directory = self.output_path.parent / (self.output_path.stem + "_workers")
        if self.directory.exists() and any(self.directory.iterdir()) and not self.resume:
            raise ValueError("Worker files already exist; use a new output path or resume=True")
        self.directory.mkdir(parents=True, exist_ok=True)
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        self.devices = (
            [d.strip() for d in visible.split(",")] if visible else list(map(str, range(available)))
        )
        if len(self.devices) < config.num_gpus:
            raise ValueError(f"CUDA_VISIBLE_DEVICES must expose {config.num_gpus} GPUs")

    def _create_workers(self):
        """Assign selected questions to GPU workers."""
        for rank, (start, end) in enumerate(
            self.split_range(0, len(self.examples), self.config.num_gpus)
        ):
            indices = [e["index"] for e in self.examples[start:end]]
            child = replace(self.config, num_gpus=1, device="cuda")
            if self.config.subset_option == "list":
                child.indices = indices
            else:
                child.start, child.end = indices[0], indices[-1] + 1
            log_path = self.directory / f"gpu{rank}.log"
            self.workers.append(
                dict(
                    rank=rank,
                    config=child,
                    indices=indices,
                    output=self.directory / f"gpu{rank}.json",
                    config_path=self.directory / f"gpu{rank}_config.json",
                    log_path=log_path,
                    log_offset=log_path.stat().st_size if self.resume and log_path.exists() else 0,
                )
            )

    def _start_workers(self):
        """Start one process per GPU."""
        project_root = Path(__file__).resolve().parents[1]
        import_root = Path(__file__).resolve().parents[len(__package__.split("."))]
        for worker in self.workers:
            child, rank = worker["config"], worker["rank"]
            worker["config_path"].write_text(json.dumps(asdict(child), indent=2), encoding="utf-8")
            worker["log"] = worker["log_path"].open("a" if self.resume else "w", encoding="utf-8")
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=self.devices[rank], PYTHONUNBUFFERED="1")
            env.setdefault("OMP_NUM_THREADS", "1")
            env["PYTHONPATH"] = str(import_root) + os.pathsep + env.get("PYTHONPATH", "")
            command = [
                sys.executable,
                "-u",
                "-m",
                f"{__package__}.multi_gpu",
                "--config",
                str(worker["config_path"]),
                "--output",
                str(worker["output"]),
            ]
            if self.resume and worker["output"].exists():
                command.append("--resume")
            worker["process"] = subprocess.Popen(
                command,
                env=env,
                cwd=str(project_root),
                stdout=worker["log"],
                stderr=subprocess.STDOUT,
            )
            subset = (
                str(child.indices)
                if child.subset_option == "list"
                else f"[{child.start},{child.end})"
            )
            print(
                f"GPU {rank}: {subset} | batch_size={self.config.batch_size} | log={worker['log_path']}",
                flush=True,
            )

    def _read_snapshot(self, worker):
        """Read and validate a worker's saved results."""
        if not worker["output"].exists():
            return None
        snapshot = json.loads(worker["output"].read_text(encoding="utf-8"))
        if snapshot["config"] != asdict(worker["config"]):
            raise ValueError("Worker checkpoint config differs from requested shard")
        if any(row["index"] not in worker["indices"] for row in snapshot["results"]):
            raise ValueError("Worker returned an index outside its assigned shard")
        return snapshot

    def _worker_status(self, worker, snapshot):
        """Summarize one worker's progress."""
        snapshot = snapshot or {}
        rank, config = worker["rank"], worker["config"]
        return dict(
            gpu=rank,
            visible_device=self.devices[rank],
            start=config.start,
            end=config.end,
            indices=worker["indices"],
            requested=len(worker["indices"]),
            output_path=str(worker["output"]),
            log_path=str(worker["log_path"]),
            status=snapshot.get("status", "starting"),
            completed=sum(row.get("completed", True) for row in snapshot.get("results", [])),
            max_reasoning=worker.get("max_reasoning", 0),
            max_answer=worker.get("max_answer", 0),
            timing=snapshot.get("timing", {}),
            environment=snapshot.get("environment", {}),
        )

    def _collect_results(self):
        """Combine results from all GPU workers."""
        rows, batches, snapshots = [], [], []
        for worker in self.workers:
            self._read_worker_log(worker)
            snapshot = self._read_snapshot(worker)
            if snapshot is not None:
                rows.extend(snapshot["results"])
                batches.extend(
                    dict(batch, gpu=worker["rank"]) for batch in snapshot.get("batches", [])
                )
                if "model_config" in snapshot:
                    self.report["model_config"] = snapshot["model_config"]
            snapshots.append(self._worker_status(worker, snapshot))
        if len({row["index"] for row in rows}) != len(rows):
            raise ValueError("Duplicate question index across worker results")
        self.report.update(results=rows, batches=batches, workers=snapshots)

    def _checkpoint(self):
        """Save the combined worker results."""
        self._collect_results()
        self.checkpoint.save()

    def _monitor_workers(self):
        """Track worker progress until they finish."""
        last_print = 0.0
        while True:
            self._checkpoint()
            now = time.perf_counter()
            if self.config.log_interval is not None and now - last_print >= self.config.log_interval:
                print(self._progress_line(self.report["workers"]), flush=True)
                last_print = now
            if all(worker["process"].poll() is not None for worker in self.workers):
                break
            time.sleep(min(1, self.config.log_interval) if self.config.log_interval is not None else 1)
        self._checkpoint()
        for worker in self.workers:
            code = worker["process"].poll()
            if code != 0:
                self.report["worker_errors"].append(
                    f"GPU {worker['rank']} exited {code}; see {worker['log_path']}"
                )
        self.report["status"] = (
            "failed"
            if self.report["worker_errors"]
            else (
                "completed"
                if self.report["summary"]["total"] == len(self.examples)
                else "interrupted"
            )
        )

    def run(self):
        """Run GPU workers and save their final results."""
        self._prepare()
        self._create_workers()
        self.checkpoint.start()
        try:
            self._checkpoint()
            self._start_workers()
            self._monitor_workers()
        except KeyboardInterrupt:
            self.report["status"] = "interrupted"
            print("Stopping GPU workers and saving their checkpoints...", flush=True)
        except Exception as error:
            self.report["status"] = "failed"
            self.report["worker_errors"].append(f"{type(error).__name__}: {error}")
        finally:
            self._stop_workers(self.workers)
            for worker in self.workers:
                if "log" in worker:
                    worker["log"].close()
            self._checkpoint()
        score = self.report["summary"]
        print(
            f"{self.report['status']}: {score['correct']}/{score['total']} | accuracy={score['accuracy_percent']}% | "
            f"total wall={self.report['timing']['total_seconds']:.2f}s\nSaved: {self.output_path}",
            flush=True,
        )
        if self.report["worker_errors"]:
            print("\n".join(self.report["worker_errors"]), flush=True)
        return self.report

    @staticmethod
    def split_range(start, end, num_parts=2):
        """Split a range into balanced, contiguous parts."""
        size, extra = divmod(end - start, num_parts)
        ranges = []
        for rank in range(min(num_parts, end - start)):
            stop = start + size + (rank < extra)
            ranges.append((start, stop))
            start = stop
        return ranges

    @staticmethod
    def _read_worker_log(worker):
        """Read new progress and results from a worker's log."""
        path = worker["log_path"]
        if not path.exists():
            return
        with path.open(encoding="utf-8", errors="replace") as log:
            log.seek(worker.get("log_offset", 0))
            while True:
                offset = log.tell()
                line = log.readline()
                if not line.endswith("\n"):
                    worker["log_offset"] = offset  # Retry an incomplete line on the next poll.
                    break
                if "Starting tensor batch:" in line:
                    worker["max_reasoning"], worker["max_answer"] = 0, 0
                counters = re.search(r"CoT steps max=(\d+).*answer tokens max=(\d+)", line)
                if counters:
                    worker["max_reasoning"], worker["max_answer"] = map(int, counters.groups())
                sample = re.search(r"\[\d+/\d+\] index=.*", line)
                if sample:
                    print(f"GPU {worker['rank']}: {sample.group().strip()}", flush=True)

    @staticmethod
    def _progress_line(workers):
        """Format progress for all GPU workers."""
        return " | ".join(
            f"GPU {w['gpu']}: {w['completed']}/{w.get('requested') or w['end'] - w['start']} ; "
            f"max_reasoning: {w['max_reasoning']} ; max_answer: {w['max_answer']}"
            for w in workers
        )

    @staticmethod
    def _stop_workers(workers):
        """Stop running workers and wait for them to exit."""
        running = [w["process"] for w in workers if "process" in w and w["process"].poll() is None]
        for process in running:
            if os.name == "nt":
                process.terminate()
            else:
                process.send_signal(signal.SIGINT)
        deadline = time.monotonic() + 10
        while any(p.poll() is None for p in running) and time.monotonic() < deadline:
            time.sleep(0.1)
        for process in running:
            if process.poll() is None:
                process.terminate()
        for process in running:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _worker_main():
    """Run one benchmark shard on its assigned GPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    from .runner import ExperimentConfig, run_benchmark

    config = ExperimentConfig(**json.loads(args.config.read_text(encoding="utf-8")))
    if config.num_gpus != 1:
        parser.error("Worker config must use num_gpus=1")
    run_benchmark(config, args.output, resume=args.resume)


if __name__ == "__main__":
    _worker_main()
