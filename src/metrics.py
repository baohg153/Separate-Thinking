"""Auditable dense-matmul counts and lightweight experiment provenance.

This counts mathematical work with multiply-add = 2 FLOPs. It is not a count
of hardware instructions or of all operators; see FLOP_CONVENTION below.
"""

import hashlib
import platform
from importlib import metadata
from pathlib import Path

import torch
import transformers

FLOP_CONVENTION = {
    "version": "dense_matmul_v1",
    "multiply_add_flops": 2,
    "included": ["layer_linear_projections", "attention_QK_and_AV", "lm_head"],
    "excluded": [
        "embedding_lookup_and_mixture",
        "bias",
        "norm",
        "rope",
        "activations",
        "softmax",
        "priors_and_sharpening",
        "sampling_and_gates",
        "data_movement",
    ],
    "formula": "2*rows*sum(layer_linear_weight_numel) + 4*L*B*H*Q*K*D + 2*head_rows*head_weight_numel",
    "sample_scope": "unpadded_dense_matmuls; includes masked causal/sibling entries",
    "batch_scope": "executed_dense_shapes; includes padded queries/keys and inactive rows",
    "phases": "input rows forwarded: prefill, reasoning, control (closing marker), answer",
}


def phase_name(kind):
    """Map an input group to its compute phase."""
    return "prefill" if kind == "prompt" else "reasoning" if kind.startswith("reasoning_") else kind


class ComputeCounter:
    """Estimate dense matrix FLOPs for each request and the full batch."""

    def __init__(self, model, batch_size=1):
        """Read model dimensions and reset compute counts."""
        self.linear = 2 * sum(
            module.weight.numel()
            for module in model.model.layers.modules()
            if isinstance(module, torch.nn.Linear)
        )
        c = model.config
        self.attention = (
            4
            * len(model.model.layers)
            * c.num_attention_heads
            * (getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads)
        )
        self.head = 2 * model.lm_head.weight.numel()
        self.samples = [{} for _ in range(batch_size)]
        self.lengths = [0] * batch_size
        self.by_phase = {}
        self.total = self.calls = 0
        self.work = dict.fromkeys(("linear_rows", "query_key_pairs", "lm_head_rows"), 0)

    def cost(self, rows, keys, head_rows):
        """Estimate FLOPs for the given input and attention lengths."""
        return self.linear * rows + self.attention * rows * keys + self.head * head_rows

    def add(self, counts, kinds, *, width, keys, last_only=False):
        """Record compute for a successful forward pass."""
        actual = self.cost(width, keys, 1 if last_only else width)
        for i, (count, kind) in enumerate(zip(counts, kinds)):
            phase = phase_name(kind) if count else "padding"
            self.by_phase[phase] = self.by_phase.get(phase, 0) + actual
            self.lengths[i] += count
            if count:
                useful = self.cost(count, self.lengths[i], 1 if last_only else count)
                self.samples[i][phase] = self.samples[i].get(phase, 0) + useful
        self.total += actual * len(counts)
        self.calls += 1
        self.work["linear_rows"] += len(counts) * width
        self.work["query_key_pairs"] += len(counts) * width * keys
        self.work["lm_head_rows"] += len(counts) * (1 if last_only else width)

    def report(self):
        """Return total, per-request, and padding FLOPs."""
        useful = sum(sum(row.values()) for row in self.samples)
        return {
            "flops": self.total,
            "tflops": self.total / 1e12,
            "unpadded_flops": useful,
            "padding_flops": self.total - useful,
            "flops_by_phase": dict(self.by_phase),
            "forward_calls": self.calls,
            "matmul_work": dict(self.work),
            "flops_per_unit": {
                "linear_rows": self.linear,
                "query_key_pairs": self.attention,
                "lm_head_rows": self.head,
            },
        }


def source_signature():
    """Hash the source code and dependencies used by this run."""
    root = Path(__file__).resolve().parents[1]
    paths = sorted((root / "src").glob("*.py")) + [root / "requirements.txt"]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def environment(model=None, tokenizer=None):
    """Collect software, hardware, and model details for reproducibility."""
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "batching": "tensor_batch",
        "source_sha256": source_signature(),
        "cuda": torch.version.cuda,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
    }
    info["packages"] = {}
    for package in ("datasets", "safetensors", "huggingface-hub"):
        try:
            info["packages"][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            info["packages"][package] = None
    if model is None:
        return info
    c = getattr(model, "config", None)
    info.update(
        device=str(model.device),
        dtype=str(getattr(model, "dtype", "unknown")),
        precision="reasonlite_mixed_float16"
        if getattr(model, "_reasonlite_fp16_mixed", False)
        else str(getattr(model, "dtype", "unknown")),
        model_commit=getattr(c, "_commit_hash", None),
        tokenizer_class=type(tokenizer).__name__,
        tokenizer_commit=getattr(tokenizer, "init_kwargs", {}).get("_commit_hash"),
        attention_backend=getattr(c, "_attn_implementation", None),
    )
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        serialized = backend.to_str() + str(getattr(tokenizer, "chat_template", ""))
        info["tokenizer_sha256"] = hashlib.sha256(serialized.encode()).hexdigest()
    if str(model.device).startswith("cuda"):
        gpu = torch.cuda.get_device_properties(model.device)
        info["gpu"] = {
            "name": gpu.name,
            "total_memory_bytes": gpu.total_memory,
            "capability": [gpu.major, gpu.minor],
        }
    return info
