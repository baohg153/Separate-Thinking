"""Run one model on a full benchmark from the command line."""

import argparse
from datetime import datetime
from pathlib import Path
from secrets import randbits


MODELS = {
    "qwen1.7": "Qwen/Qwen3-1.7B",
    "qwen8": "Qwen/Qwen3-8B",
    "qwen32": "Qwen/Qwen3-32B",
    "llama8": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
}


def parse_args(argv=None):
    """Read command-line options and their defaults."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model", choices=MODELS, default="qwen1.7")
    parser.add_argument(
        "--benchmark", choices=["aime24", "aime25", "gpqa", "gsm8k", "math500"], default="aime25"
    )
    parser.add_argument("--reasoning_steps", type=int, default=32768)
    parser.add_argument("--answer_steps", type=int, default=4096)
    parser.add_argument("--mode", choices=["greedy", "normal", "soft", "separate"], default="separate")
    parser.add_argument("--k", type=int, default=5, help="Top-k setting for the existing decoding pipeline")
    parser.add_argument("--entropy_t", type=float, default=0.8)
    parser.add_argument("--sharp_t", type=float, default=1.0)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None, help="Use a random seed when omitted")
    parser.add_argument("--save_candidates", action="store_true", help="Save reasoning candidates in JSON")
    return parser.parse_args(argv)


def main(argv=None):
    """Build the experiment settings, run the benchmark and report its output."""
    args = parse_args(argv)
    # Keep --help available without loading torch or model dependencies.
    from src import ExperimentConfig, run_benchmark

    config = ExperimentConfig(
        model=MODELS[args.model],
        benchmark="gpqa_diamond" if args.benchmark == "gpqa" else args.benchmark,
        subset_option="start_end",
        start=0,
        end=None,
        mode=args.mode,
        answer_decode="greedy" if args.mode == "greedy" else "sampling",
        max_reasoning_tokens=args.reasoning_steps,
        max_answer_tokens=args.answer_steps,
        top_k=args.k,
        separate_decision="entropy",
        entropy_threshold=args.entropy_t,
        sharp_t=args.sharp_t,
        batch_size=args.batch,
        seed=randbits(63) if args.seed is None else args.seed,
        save_candidates=args.save_candidates,
        dtype="bfloat16",
        device="cuda",
        num_gpus=1,
        fusion=False,
    )
    config.validate()

    # Store the resolved seed and all settings through the existing JSON pipeline.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = Path(__file__).resolve().parent / "results" / (
        f"{stamp}_{args.model}_{args.benchmark}_{args.mode}.json"
    )
    print("Seed:", config.seed, flush=True)
    report = run_benchmark(config, output)
    print("Result file:", output)
    print("Summary:", report["summary"])
    print("Compute:", report["compute"])


if __name__ == "__main__":
    main()
