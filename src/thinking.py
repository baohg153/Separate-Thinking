"""Shared decoding state and the four thinking methods."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from transformers.models.qwen3.modeling_qwen3 import repeat_kv


class AttentionWindow:
    """Track final-layer attention to recent generated positions."""

    def __init__(self, k):
        """Set how many future steps to track for each position."""
        self.k = k
        self.positions = []
        self.rows = []

    def observe(self, attention, key_positions, query_positions, priors):
        """Record how this step attends to earlier generated positions."""
        position = int(query_positions[0])
        p = torch.as_tensor(priors, dtype=torch.float32, device=attention.device)
        raw = (attention[0].float().mean(0) * p[:, None]).sum(0)
        past = key_positions < position
        total = raw[past].sum()
        for index in range(max(0, len(self.rows) - self.k), len(self.rows)):
            h = position - self.positions[index]
            if 1 <= h <= self.k and total > 0:
                mass = raw[key_positions == self.positions[index]].sum()
                self.rows[index][h - 1] = float((100 * mass / total).item())
        self.positions.append(position)
        self.rows.append([None] * self.k)


@dataclass
class TokenAdapter:
    """Read tokenizer markers and separate content from control tokens."""

    think_start: int
    think_end: int
    stop_ids: set[int]
    forbidden_ids: set[int]

    @classmethod
    def from_tokenizer(cls, tokenizer, model):
        """Read and validate reasoning and stop tokens from the tokenizer."""

        def single_token(text):
            """Require a marker represented by one exact tokenizer token."""
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) != 1 or tokenizer.convert_ids_to_tokens(ids[0]) != text:
                raise ValueError(f"Expected an exact single-token marker: {text!r}, got {ids}")
            return ids[0]

        start, end = single_token("<think>"), single_token("</think>")
        stops = set()
        for value in (
            model.generation_config.eos_token_id,
            model.config.eos_token_id,
            tokenizer.eos_token_id,
        ):
            if value is not None:
                stops.update(value if isinstance(value, (list, tuple)) else [value])
        if not stops or end in stops:
            raise ValueError("Sequence stop IDs must exist and differ from the closing CoT marker")
        reserved = set(tokenizer.all_special_ids) | set(tokenizer.get_added_vocab().values())
        # Vocabulary padding rows are real LM-head outputs but not tokenizer tokens.
        reserved.update(range(len(tokenizer), model.config.vocab_size))
        forbidden = (reserved | {start}) - stops - {end}
        return cls(start, end, stops, forbidden)

    def constrain(self, probs, phase):
        """Mask forbidden/control tokens and renormalize the valid distribution."""
        result = probs.float().clone()
        forbidden = self.forbidden_ids | ({self.think_end} if phase == "ANSWER" else set())
        if forbidden:
            result[list(forbidden)] = 0
        total = result.sum()
        if not torch.isfinite(total) or total <= 0:
            raise ValueError("No valid finite probability remains after generation constraints")
        return result / total

    @property
    def content_excluded(self):
        """Return token IDs that cannot be content candidates."""
        return self.forbidden_ids | self.stop_ids | {self.think_start, self.think_end}


@dataclass
class DecodeConfig:
    """Hold token selection settings and generation limits."""

    top_k: int | None = 2  # None keeps the full valid vocabulary before top-p.
    top_p: float = 1.0  # Applied after normalizing the top-k distribution.
    answer_decode: str = "greedy"  # Independent of the reasoning mode.
    entropy_threshold: float = 1.0  # separate decision: normalized top-k entropy in [0,1].
    temperature: float = 1.0
    seed: int = 42
    sharp_t: float = 1.0  # Separate attention only: sharpen inside each logical group.
    fusion: bool = True  # False chỉ bỏ trộn output rows, không bỏ ứng viên trong cache.
    output_probs: bool = False  # Bật khi cần đo và ghi thống kê attention.
    separate_prob_threshold: float = 1.0  # Chỉ mở top-k khi p_top1 <= threshold.
    separate_decision: str = "prob"  # Choose exactly one criterion for separate.
    max_reasoning_steps: int = 8192
    max_answer_steps: int = 4096
    max_physical_slots: int = 32768

    def validate(self):
        """Reject invalid decoding settings and token limits."""
        if self.separate_decision not in {"prob", "entropy"}:
            raise ValueError("separate_decision must be prob or entropy")
        if not math.isfinite(self.sharp_t) or self.sharp_t <= 0:
            raise ValueError("sharp_t must be finite and positive")
        if not isinstance(self.fusion, bool):
            raise ValueError("fusion must be True or False")
        if not isinstance(self.output_probs, bool):
            raise ValueError("output_probs must be True or False")
        if not 0.0 <= self.separate_prob_threshold <= 1.0:
            raise ValueError("separate prob threshold must be in [0,1]")
        if self.answer_decode not in {"sampling", "greedy"}:
            raise ValueError("answer_decode must be sampling or greedy")
        if self.top_k is not None and (type(self.top_k) is not int or self.top_k < 1):
            raise ValueError("top_k must be a positive integer or None")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0,1]")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        if not math.isfinite(self.entropy_threshold) or self.entropy_threshold < 0:
            raise ValueError("entropy threshold must be finite and nonnegative")
        if self.separate_decision == "entropy" and self.entropy_threshold > 1:
            raise ValueError("separate top-k entropy threshold must be in [0,1]")
        if self.max_reasoning_steps < 0 or self.max_answer_steps < 1 or self.max_physical_slots < 1:
            raise ValueError("Invalid reasoning/answer/slot limits")


def validate_budgets(prompt_length, reasoning_steps, answer_steps, max_slots, max_positions):
    """Check that the prompt, reasoning, and answer fit within model limits."""
    if prompt_length + 1 + answer_steps > max_slots:
        raise ValueError(
            "Prompt plus closing marker and answer reserve exceeds physical slot budget"
        )
    if prompt_length + reasoning_steps + 1 + answer_steps > max_positions:
        raise ValueError("Requested logical position budget exceeds backbone context limit")


@dataclass
class GenerationResult:
    """Keep generated tokens and groups, including valid partial output after errors."""

    reasoning_ids: list[int] = field(default_factory=list)
    answer_ids: list[int] = field(default_factory=list)
    groups: list[dict] = field(default_factory=list)
    stop_reason: str = "answer_limit"
    forced_close: str | None = None
    attention_percent: list[list[float | None]] = field(default_factory=list)
    prompt_tokens: int = 0
    flops_by_phase: dict[str, int] = field(default_factory=dict)


class Thinking:
    """Base class for decoding methods, managing token selection and generation state."""

    mode = "greedy"
    separate = False
    collapse = False
    expands = False
    sampling = False

    def __init__(self, result, adapter, config, position, device, seed=None):
        """Track one question's decoding state and random seed."""
        self.result, self.adapter, self.config = result, adapter, config
        self.position = self.slots = position
        self.phase, self.done = "REASONING", False
        self.generator = None
        if self.sampling or config.answer_decode == "sampling":
            self.generator = torch.Generator(device=device).manual_seed(
                config.seed if seed is None else seed
            )

    def choose(self, probs):
        """Choose one token using the decoding mode for the current phase."""
        sampling = self.config.answer_decode == "sampling" if self.phase == "ANSWER" else self.sampling
        return self.sample(probs) if sampling else int(probs.argmax().item())

    def sample(self, probs):
        """Sample a token using the configured top-k and top-p filters."""
        c = self.config
        if c.top_k is None and c.top_p == 1:
            return int(torch.multinomial(probs, 1, generator=self.generator).item())
        ids, priors, _, _ = self.select_candidates(probs, set(), c.top_k, c.top_p)
        index = torch.multinomial(priors, 1, generator=self.generator)
        return int(ids[index].item())

    def allow_expansion(self, probs, chosen, entropy):
        """Decide whether to keep more than one candidate."""
        return self.expands

    @staticmethod
    def fuse_probabilities(logits, priors, temperature=1.0, *, fusion=True):
        """Mix candidate predictions or use the top candidate's prediction."""
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        probs = torch.softmax(logits.float() / temperature, dim=-1)
        p = torch.as_tensor(priors, device=logits.device, dtype=torch.float32)
        if not fusion:
            return probs[p.argmax()]
        fused = (p[:, None] * probs).sum(dim=0)
        return fused / fused.sum()

    @staticmethod
    def select_candidates(probs, excluded, top_k, top_p=1.0, *, candidates=None):
        """Filter new or cached top-k candidates by top-p and report their mass."""
        if candidates is not None:
            ids, priors, mass, _ = candidates[:4]
            return Thinking.truncate_top_p(ids, priors, mass, top_p)

        content = probs.float().clone()
        if excluded:
            content[list(excluded)] = 0
        total = content.sum()
        if not torch.isfinite(total) or total <= 0:
            raise ValueError("No valid content token remains")
        content /= total
        if top_k is not None:
            values, ids = torch.topk(content, min(top_k, content.numel()))
        else:
            values, ids = content.sort(descending=True)
        positive = values > 0
        values, ids = values[positive], ids[positive]
        mass = float(probs[ids].sum().item())
        return Thinking.truncate_top_p(ids, values / values.sum(), mass, top_p)

    @staticmethod
    def truncate_top_p(ids, priors, mass, top_p):
        """Limit candidates by top-p and update their probability mass."""
        if top_p < 1:
            keep = priors.cumsum(0) - priors < top_p
            ids, priors = ids[keep], priors[keep]
            total = priors.sum()
            mass *= float(total.item())
            priors = priors / total
        return ids, priors, mass, False

    @staticmethod
    def select_top_k_with_entropy(probs, excluded, top_k):
        """Select top-k candidates and compute their normalized entropy."""
        try:
            ids, priors, mass, capped = Thinking.select_candidates(probs, excluded, top_k)
        except ValueError as error:
            if str(error) != "No valid content token remains":
                raise
            # A pure closing/EOS distribution has no content candidates to compare.
            return torch.empty(0, dtype=torch.long, device=probs.device), probs[:0], 0.0, False, 0.0
        entropy = (
            float((-(priors * priors.log()).sum() / math.log(len(priors))).clamp(0.0, 1.0).item())
            if len(priors) > 1
            else 0.0
        )
        return ids, priors, mass, capped, entropy

    @staticmethod
    def node_count(group):
        """Return the number of cache positions needed for a group."""
        return len(group.ids)

    @staticmethod
    def embed_batch(adapter, ids, groups, counts):
        """Embed the batch's input tokens."""
        return adapter.embed(ids)

    @staticmethod
    def attention_mask(positions, key_positions, self_mask):
        """Allow earlier logical positions and the query's own cache slot."""
        return (key_positions[:, None, :] < positions[:, :, None]) | self_mask[None]

    @staticmethod
    def forward(adapter, hidden, positions, cache, allowed, *, measure=False, **options):
        """Run one model forward pass with native attention."""
        mask = torch.zeros_like(allowed, dtype=hidden.dtype).masked_fill(
            ~allowed, torch.finfo(hidden.dtype).min
        )
        return adapter.forward_native(hidden, positions, mask[:, None], cache, measure=measure)

    @classmethod
    @torch.inference_mode()
    def run_inference(
        cls,
        model,
        tokenizer,
        question,
        config=None,
        prefill_chunk_size=8,
        progress=None,
        *,
        result=None,
        attention_k=0,
    ):
        """Generate reasoning and an answer for one question."""
        from .batching import Batching

        if not question.strip():
            raise ValueError("Question must not be empty")
        result = result if result is not None else GenerationResult()

        def report_progress(phase, outputs):
            """Forward the current question's generated token count."""
            if progress and phase != "prefill":
                state = engine.states[0]
                count = (
                    len(result.reasoning_ids)
                    if state.phase == "REASONING"
                    else len(result.answer_ids)
                )
                progress(state.phase, count)

        def finish(index, error=None):
            """Raise request errors for callers running a single question."""
            if error:
                raise ValueError(error)

        engine = Batching(model, tokenizer, cls.mode, config or DecodeConfig(), batch_size=1)
        engine.run(
            [question],
            prefill_chunk_size,
            results=[result],
            on_complete=finish,
            on_progress=report_progress,
            attention_k=attention_k,
        )
        return result

    def select(self, probs):
        """Select token candidates for the next decoding step."""
        a, c, r = self.adapter, self.config, self.result
        model_probs = probs
        probs = a.constrain(probs, self.phase)
        separate = self.separate
        needs_entropy = c.output_probs or (
            separate and self.phase == "REASONING" and c.separate_decision == "entropy"
        )
        candidates = (
            self.select_top_k_with_entropy(probs, a.content_excluded, c.top_k)
            if needs_entropy
            else None
        )
        top_entropy = candidates[-1] if candidates is not None else None
        entropy = top_entropy

        forced = self.phase == "REASONING" and len(r.reasoning_ids) >= c.max_reasoning_steps
        chosen = a.think_end if forced else self.choose(probs)
        if forced:
            r.forced_close = "reasoning_limit"
        if chosen in a.stop_ids:
            r.stop_reason, self.done = "eos", True
            return None

        closes = self.phase == "REASONING" and chosen == a.think_end
        expand = self.expands and self.phase == "REASONING" and not closes
        expand = expand and self.allow_expansion(probs, chosen, entropy)

        capped = False
        if expand:
            ids, priors, _, capped = self.select_candidates(
                probs, a.content_excluded, c.top_k, c.top_p, candidates=candidates
            )
            ids, priors = ids.tolist(), priors.tolist()
        else:
            ids, priors = [chosen], [1.0]

        # Reserve a real closing marker plus the whole hard answer budget.
        count = 1 if self.collapse else len(ids)
        if (
            self.phase == "REASONING"
            and not closes
            and self.slots + count + 1 + c.max_answer_steps > c.max_physical_slots
        ):
            ids, priors, closes, capped = [a.think_end], [1.0], True, False
            r.forced_close = "slot_limit"
        if self.slots + (1 if self.collapse else len(ids)) > c.max_physical_slots:
            raise ValueError("Physical slot capacity exhausted before group commit")

        kind = (
            "control"
            if closes
            else "answer"
            if self.phase == "ANSWER"
            else "reasoning_candidates"
            if len(ids) > 1
            else "reasoning_hard"
        )
        decoding_probs = model_probs[ids]
        group = dict(
            position=self.position,
            phase=self.phase,
            kind=kind,
            token_ids=ids,
            priors=priors,
            # Always measure the final retained IDs on the original model distribution.
            # A forced closing marker uses its model probability, not an artificial 1.
            retained_mass=float(decoding_probs.sum().item()),
            decoding_probs=decoding_probs.tolist(),
            entropy=entropy,
            top_k_entropy=top_entropy,
            candidate_cap_hit=capped,
        )
        if c.output_probs:
            count = c.top_k if c.top_k is not None else model_probs.numel()
            values, top_ids = torch.topk(model_probs, min(count, model_probs.numel()))
            group.update(
                top_token_ids=top_ids.tolist(),
                top_probs=values.tolist(),
            )
        return group

    def commit(self, group, attention=None):
        """Save a completed step and update the generation state."""
        r = self.result
        if attention is not None and r.groups and r.groups[-1]["kind"].startswith("reasoning_"):
            r.groups[-1].update(attention)
        r.groups.append(group)
        ids, priors = group["token_ids"], group["priors"]
        self.position += 1
        self.slots += 1 if self.collapse else len(ids)
        if group["kind"] == "control":
            self.phase = "ANSWER"
        elif self.phase == "REASONING":
            r.reasoning_ids.append(ids[max(range(len(ids)), key=priors.__getitem__)])
        else:
            r.answer_ids.append(ids[0])
            self.done = len(r.answer_ids) >= self.config.max_answer_steps


class Normal(Thinking):
    """Sample the next token using top-k and top-p filtering."""

    mode = "normal"
    sampling = True


class Greedy(Thinking):
    """Choose the most likely token without sampling."""

    mode = "greedy"


class SoftThinking(Thinking):
    """Mix candidate embeddings into one decoding position."""

    mode = "soft"
    collapse = True
    expands = True

    @staticmethod
    def node_count(group):
        """Return one cache position for a candidate group."""
        return 1 if len(set(group.positions)) == 1 else len(group.ids)

    @staticmethod
    def embed_group(adapter, group):
        """Return weighted candidate or unchanged prompt embeddings."""
        embedding = adapter.embed(torch.tensor(group.ids, device=adapter.device))
        if len(group.ids) > 1 and SoftThinking.node_count(group) == 1:
            p = torch.tensor(group.priors, device=adapter.device, dtype=torch.float32)
            return (p[:, None] * embedding.float()).sum(0).to(embedding.dtype)[None]
        return embedding

    @staticmethod
    def embed_batch(adapter, ids, groups, counts):
        """Build batch embeddings, mixing candidate groups."""
        hidden = adapter.embed(ids)
        for i, group in enumerate(groups):
            if group is not None and len(group.ids) > 1 and counts[i] == 1:
                hidden[i, 0] = SoftThinking.embed_group(adapter, group)[0]
        return hidden


class separateThinking(Thinking):
    """Keep candidate rows separate and use prior-weighted attention."""

    mode = "separate"
    separate = True
    expands = True

    @staticmethod
    def grouped_mask(query_positions, query_uids, key_positions, key_uids):
        """Allow each candidate to attend to earlier groups and itself."""
        return (key_positions[..., None, :] < query_positions[..., :, None]) | (
            key_uids[..., None, :] == query_uids[..., :, None]
        )

    @staticmethod
    def attention_mask(positions, key_positions, self_mask):
        """Block attention between candidates in the same group."""
        keys = torch.arange(key_positions.shape[-1], device=positions.device)
        queries = keys[-positions.shape[-1] :]
        return separateThinking.grouped_mask(positions, queries, key_positions, keys)

    @staticmethod
    def summarize_attention(weights, priors):
        """Report how much attention a candidate group receives."""
        p = torch.as_tensor(priors, device=weights.device, dtype=torch.float32)
        raw = (weights.mean(0) * p[:, None]).sum(0)
        mass = float(raw.sum().item())
        valid = math.isfinite(mass)
        return {
            "attention_p": (raw / mass).tolist() if valid and mass > 0 else None,
            "attention_group_mass": mass if valid else None,
        }

    @staticmethod
    def sharpen_group_attention(scores, probs, key_positions, sharp_t=1.0, *, num_groups=None):
        """Sharpen candidate attention within each group without changing group mass."""
        if not math.isfinite(sharp_t) or sharp_t <= 0:
            raise ValueError("sharp_t must be finite and positive")
        if sharp_t == 1.0:
            return probs  # Exact original path, without additional tensor allocations.
        if key_positions is None:
            raise ValueError("key_positions is required for group sharpening")
        positions = key_positions.to(device=scores.device, dtype=torch.long)
        if positions.ndim == 1:
            positions = positions[None]

        num_groups = int(positions.max().item()) + 1 if num_groups is None else num_groups
        index = positions[:, None, None, :].expand_as(scores)
        shape = (*scores.shape[:-1], num_groups)
        maximum = scores.new_full(shape, float("-inf"))
        maximum.scatter_reduce_(-1, index, scores, reduce="amax", include_self=True)
        
        # Center before dividing: tiny t cannot overflow the exponent. Avoid -inf-(-inf).
        centered = torch.where(
            torch.isfinite(scores), scores - maximum.gather(-1, index), float("-inf")
        )
        bounds = torch.finfo(scores.dtype)
        divisor = min(max(sharp_t, bounds.tiny), bounds.max)
        weights = torch.exp(centered / divisor)
        normalizer = scores.new_zeros(shape).scatter_add_(-1, index, weights)
        mass = probs.new_zeros(shape).scatter_add_(-1, index, probs)
        scale = mass / normalizer.clamp_min(torch.finfo(scores.dtype).tiny)
        return weights * scale.gather(-1, index)

    @staticmethod
    def weighted_attention(
        q,
        k,
        v,
        allowed,
        key_log_priors,
        *,
        self_mask=None,
        return_attention=False,
        key_positions=None,
        sharp_t=1.0,
        num_groups=None,
    ):
        """Apply prior-weighted attention to separate candidates."""
        repeats = q.shape[1] // k.shape[1]
        keys, values = repeat_kv(k, repeats), repeat_kv(v, repeats)
        scores = (q.float() @ keys.float().transpose(-2, -1)) / math.sqrt(q.shape[-1])
        # Broadcast key priors, applying the self-prior exception before softmax.
        key_bias = key_log_priors.float()
        if key_bias.ndim == 1:
            key_bias = key_bias[None, None, :]
        elif key_bias.ndim == 2:
            key_bias = key_bias[:, None, :]
        if self_mask is not None:
            # Chỉ bỏ prior cho chính node; query tương lai vẫn đọc prior gốc của key.
            key_bias = key_bias.expand(-1, allowed.shape[-2], -1).masked_fill(self_mask, 0.0)
        mask = allowed[None] if allowed.ndim == 2 else allowed
        scores = (scores + key_bias[:, None]).masked_fill(~mask[:, None], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        probs = separateThinking.sharpen_group_attention(
            scores, probs, key_positions, sharp_t, num_groups=num_groups
        )
        output = (probs @ values.float()).to(q.dtype)
        return (output, probs) if return_attention else output

    @staticmethod
    def forward(
        adapter,
        hidden,
        positions,
        cache,
        allowed,
        *,
        key_priors,
        self_mask,
        config,
        key_positions,
        num_groups,
        measure=False,
    ):
        """Run a model forward pass using separate candidate attention."""
        bias = key_priors[:, None, :].expand(-1, positions.shape[1], -1)
        bias = bias.masked_fill(self_mask[None], 0.0)
        return adapter.forward_separate(
            hidden,
            positions,
            cache,
            allowed,
            bias,
            separateThinking.weighted_attention,
            key_positions=key_positions,
            sharp_t=config.sharp_t,
            num_groups=num_groups,
            measure=measure,
        )

    def allow_expansion(self, probs, chosen, entropy):
        """Decide whether this step should keep multiple candidates."""
        c = self.config
        if c.separate_decision == "entropy":
            return entropy >= c.entropy_threshold
        return bool(probs[chosen] <= c.separate_prob_threshold)


THINKING_MODES = {
    "normal": Normal,
    "greedy": Greedy,
    "soft": SoftThinking,
    "separate": separateThinking,
}


def run_inference(
    model,
    tokenizer,
    question,
    mode="separate",
    config=None,
    prefill_chunk_size=8,
    progress=None,
    *,
    result=None,
    attention_k=0,
):
    """Generate an answer using the requested thinking mode."""
    mode = "separate" if mode == "latent" else mode
    if mode not in THINKING_MODES:
        raise ValueError("mode must be normal, greedy, soft or separate")
    return THINKING_MODES[mode].run_inference(
        model,
        tokenizer,
        question,
        config,
        prefill_chunk_size,
        progress,
        result=result,
        attention_k=attention_k,
    )
