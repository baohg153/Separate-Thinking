"""Load frozen weights and keep model details behind one small interface."""

from pathlib import Path

import torch
import transformers
from torch import nn
from safetensors import SafetensorError
from transformers import AutoTokenizer, LlamaForCausalLM, Qwen3ForCausalLM
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb as llama_rope
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb as qwen_rope

QWEN_MODELS = (
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-32B",
    "amd/ReasonLite-0.6B-Turbo",
)
LLAMA_MODELS = (
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
)
SUPPORTED_MODELS = QWEN_MODELS + LLAMA_MODELS


def choose_device(requested):
    """Use CUDA when available, or use the requested CPU device."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this runtime")
    return torch.device(requested)


class Model:
    """Provide a common inference interface for supported models."""

    model_type = None
    weights_class = None

    def __init__(self, model, tokenizer=None):
        """Wrap loaded model weights for inference."""
        self.model = model.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.device = model.model.embed_tokens.weight.device
        self.validate()

    @classmethod
    def wrap(cls, model, tokenizer=None):
        """Choose an adapter for the model architecture."""
        if isinstance(model, Model):
            return model
        adapters = {"qwen3": QwenModel, "llama": LlamaModel}
        family = getattr(model.config, "model_type", None)
        if family not in adapters:
            raise ValueError(f"Unsupported model architecture: {family}")
        return adapters[family](model, tokenizer)

    @classmethod
    def load_model(
        cls,
        model_id=None,
        device="auto",
        dtype="auto",
        revision="main",
        cache_dir=None,
        local_files_only=False,
    ):
        """Load one frozen model and tokenizer for all requests."""
        if model_id is None:
            model_id = LLAMA_MODELS[0] if cls is LlamaModel else QWEN_MODELS[0]
        if cls is Model:
            if model_id not in SUPPORTED_MODELS:
                raise ValueError(f"Choose a model from {SUPPORTED_MODELS}")
            cls = QwenModel if model_id in QWEN_MODELS else LlamaModel
        if transformers.__version__ != "4.57.1":
            raise RuntimeError("This adapter requires transformers==4.57.1")
        
        device = choose_device(device)
        dtype = (
            (torch.float16 if device.type == "cuda" else torch.float32)
            if dtype == "auto"
            else getattr(torch, dtype)
        )
        args = dict(
            revision=revision,
            cache_dir=cache_dir or str(Path(__file__).resolve().parents[1] / ".hf_cache"),
            local_files_only=local_files_only,
        )

        tokenizer = AutoTokenizer.from_pretrained(model_id, **args)
        # Retry corrupt cached weights once, while preserving explicit offline mode.
        for attempt in range(2):
            try:
                model = cls.weights_class.from_pretrained(
                    model_id, dtype=dtype, attn_implementation="eager", use_safetensors=True, **args
                )
                break
            except SafetensorError:
                if local_files_only or attempt:
                    raise
                print(f"Corrupt safetensors cache for {model_id}; downloading weights again...", flush=True)
                args["force_download"] = True
        model = model.to(device)

        if model_id == "amd/ReasonLite-0.6B-Turbo" and dtype == torch.float16:
            enable_reasonlite_fp16(model)
            
        adapter = cls(model, tokenizer)
        from .thinking import TokenAdapter

        TokenAdapter.from_tokenizer(tokenizer, model)
        return adapter

    def validate(self):
        """Check that the model and attention type are supported."""
        if transformers.__version__ != "4.57.1":
            raise RuntimeError("This adapter requires transformers==4.57.1")
        if self.model.config.model_type != self.model_type:
            raise ValueError(f"Expected {self.model_type} weights")
        if any(
            getattr(layer.self_attn, "sliding_window", None) is not None
            for layer in self.model.model.layers
        ):
            raise ValueError("Sliding-window attention is not supported")

    def prepare_prompt(self, question, tokens):
        """Use the checkpoint's chat template and enter reasoning."""
        ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        if self.tokenizer.decode(ids, skip_special_tokens=False).endswith("<think>\n"):
            return ids
        return ids + self.tokenizer.encode("<think>\n", add_special_tokens=False)

    def embed(self, ids):
        """Read token embeddings."""
        return self.model.model.embed_tokens(ids)

    def project(self, hidden):
        """Convert hidden states to vocabulary logits."""
        return self.model.lm_head(hidden).float()

    def forward_native(self, hidden, positions, mask, cache, *, measure=False):
        """Run the original backbone with the batch's mask and cache."""
        output = self.model.model(
            inputs_embeds=hidden,
            position_ids=positions,
            attention_mask=mask,
            past_key_values=cache,
            use_cache=True,
            output_attentions=measure,
        )
        attention = output.attentions[-1] if measure else None
        return output.last_hidden_state, output.past_key_values, attention

    def _project_qkv(self, attn, hidden):
        """Produce query, key, and value states for attention."""
        shape = (*hidden.shape[:2], -1, attn.head_dim)
        return tuple(
            projection(hidden).view(shape).transpose(1, 2)
            for projection in (attn.q_proj, attn.k_proj, attn.v_proj)
        )

    def forward_separate(self, hidden, positions, cache, allowed, priors, attention_fn, **options):
        """Run separate candidate rows with the shared attention rule."""
        core = self.model.model
        batch, width = hidden.shape[:2]
        cos, sin = core.rotary_emb(hidden, positions)
        new_cache, attention = [], None
        measure = options.pop("measure", False)

        for index, layer in enumerate(core.layers):
            residual = hidden
            normed, attn = layer.input_layernorm(hidden), layer.self_attn
            q, k, v = self._project_qkv(attn, normed)
            q, k = self.apply_rope(q, k, cos, sin)
            if cache[index] is not None:
                old_k, old_v = cache[index]
                k, v = torch.cat((old_k, k), dim=-2), torch.cat((old_v, v), dim=-2)
            new_cache.append((k, v))

            collect = measure and index == len(core.layers) - 1
            output = attention_fn(q, k, v, allowed, priors, return_attention=collect, **options)
            out, attention = output if collect else (output, None)
            out = out.transpose(1, 2).contiguous().reshape(batch, width, -1)
            hidden = residual + attn.o_proj(out)
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        return core.norm(hidden), new_cache, attention


class QwenModel(Model):
    """Adapt Qwen3 models for prompting and inference."""

    model_type = "qwen3"
    weights_class = Qwen3ForCausalLM
    apply_rope = staticmethod(qwen_rope)

    def _project_qkv(self, attn, hidden):
        """Produce Qwen3 query, key, and value states."""
        shape = (*hidden.shape[:2], -1, attn.head_dim)
        q = attn.q_norm(attn.q_proj(hidden).view(shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(hidden).view(shape)).transpose(1, 2)
        v = attn.v_proj(hidden).view(shape).transpose(1, 2)
        return q, k, v

    def prepare_prompt(self, question, tokens):
        """Prepare a Qwen3 prompt that starts reasoning."""
        ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        if not self.tokenizer.decode(ids, skip_special_tokens=False).endswith(
            "<|im_start|>assistant\n"
        ):
            raise ValueError("Unexpected Qwen3 thinking chat template; adapter needs review")
        suffix = self.tokenizer.encode("<think>\n", add_special_tokens=False)
        if not suffix or suffix[0] != tokens.think_start:
            raise ValueError("Could not verify the reasoning-opening prefix")
        return ids + suffix


class LlamaModel(Model):
    """Adapt Llama models for prompting and inference."""

    model_type = "llama"
    weights_class = LlamaForCausalLM
    apply_rope = staticmethod(llama_rope)


def load_model(**kwargs):
    """Load a model and tokenizer for notebook inference."""
    adapter = Model.load_model(**kwargs)
    return adapter.model, adapter.tokenizer


class FP32Linear(nn.Linear):
    """Run a linear layer with FP32 weights, inputs, and outputs."""

    def __init__(self, original):
        """Create an FP32 version of an existing linear layer."""
        super().__init__(
            original.in_features,
            original.out_features,
            bias=original.bias is not None,
            device="meta",
        )
        self.weight = nn.Parameter(original.weight.float(), requires_grad=False)
        if original.bias is not None:
            self.bias = nn.Parameter(original.bias.float(), requires_grad=False)

    def forward(self, x):
        """Apply this linear layer in FP32."""
        return super().forward(x.float())


class FP16OutputNorm(nn.Module):
    """Normalize residual states and return FP16 values."""

    def __init__(self, original):
        """Reuse an existing norm's weights and settings."""
        super().__init__()
        self.weight = original.weight
        self.variance_epsilon = original.variance_epsilon

    def forward(self, x):
        """Normalize residual states and return FP16 values."""
        x = x.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.variance_epsilon)
        return (self.weight.float() * x).to(self.weight.dtype)


class StableMLP(nn.Module):
    """Run ReasonLite's MLP with FP16 input projections and an FP32 output."""

    def __init__(self, original):
        """Prepare the MLP for mixed-precision inference."""
        super().__init__()
        self.gate_proj, self.up_proj = original.gate_proj, original.up_proj
        self.down_proj = FP32Linear(original.down_proj)
        self.act_fn = original.act_fn

    def forward(self, x):
        """Apply the MLP and return FP32 values."""
        gate = self.act_fn(self.gate_proj(x).float())
        up = self.up_proj(x).float()
        return self.down_proj(gate * up)


def enable_reasonlite_fp16(model):
    """Prepare an FP16 ReasonLite model for stable inference by running selected layers in FP32."""
    if getattr(model, "_reasonlite_fp16_mixed", False):
        return model
    if model.model.embed_tokens.weight.dtype != torch.float16:
        raise ValueError("ReasonLite mixed precision expects an FP16 model")
    # Norms provide FP16 projection inputs; output/down updates stay in FP32.
    for layer in model.model.layers:
        layer.input_layernorm = FP16OutputNorm(layer.input_layernorm)
        layer.post_attention_layernorm = FP16OutputNorm(layer.post_attention_layernorm)
        layer.self_attn.o_proj = FP32Linear(layer.self_attn.o_proj)
        layer.mlp = StableMLP(layer.mlp)
    # Final normalization and vocabulary projection must accept FP32 residuals.
    model.model.norm.float()
    model.lm_head = FP32Linear(model.lm_head)
    model._reasonlite_fp16_mixed = True
    return model.eval().requires_grad_(False)
