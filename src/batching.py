"""One tensor-batch engine shared by Qwen, Llama and all thinking modes."""

from dataclasses import dataclass

import torch

from . import thinking
from .metrics import ComputeCounter
from .models import Model


@dataclass
class Nodes:
    """Hold one request's prompt chunk or candidate group."""

    ids: list[int]
    positions: list[int]
    priors: list[float]
    kind: str


class Batching:
    """Run questions together while keeping separate state for each request."""

    def __init__(self, model, tokenizer=None, mode="separate", config=None, batch_size=1):
        """Set up the model and thinking mode for a batch."""
        mode = "separate" if mode == "latent" else mode
        if mode not in thinking.THINKING_MODES:
            raise ValueError("mode must be normal, greedy, soft or separate")
        self.adapter = Model.wrap(model, tokenizer)
        self.model, self.device = self.adapter.model, self.adapter.device
        self.config = config or thinking.DecodeConfig()
        self.config.validate()
        self.method = thinking.THINKING_MODES[mode]
        self.mode = mode
        self._reset(batch_size)

    def _reset(self, size):
        """Reset caches and counters for a new batch."""
        self.batch_size, self.num_groups = size, 1
        self.compute = ComputeCounter(self.model, size)
        self.cache = [None] * len(self.model.model.layers) if self.method.separate else None
        self.positions = torch.empty((size, 0), dtype=torch.long, device=self.device)
        self.valid = torch.empty((size, 0), dtype=torch.bool, device=self.device)
        self.log_priors = torch.empty((size, 0), device=self.device)
        self.previous = [None] * size
        self.previous_group_attention = [None] * size
        self.windows = [None] * size

    def _pack_groups(self, groups):
        """Build padded inputs and embeddings for a batch."""
        self.num_groups = max(
            self.num_groups, max((max(g.positions) + 1 for g in groups if g is not None), default=1)
        )
        counts = [0 if g is None else self.method.node_count(g) for g in groups]
        width = max(1, max(counts))
        ids = torch.zeros((self.batch_size, width), dtype=torch.long, device=self.device)
        positions = torch.zeros_like(ids)
        valid = torch.zeros_like(ids, dtype=torch.bool)
        priors = torch.zeros((self.batch_size, width), device=self.device)

        for i, group in enumerate(groups):
            if group is None:
                continue
            size = counts[i]
            valid[i, :size] = True
            ids[i, :size] = torch.tensor(group.ids[:size], device=self.device)
            positions[i, :size] = torch.tensor(group.positions[:size], device=self.device)
            if self.method.separate:
                priors[i, :size] = torch.tensor(group.priors, device=self.device).log()

        hidden = self.method.embed_batch(self.adapter, ids, groups, counts)
        return hidden, positions, valid, priors, counts

    def _build_attention_mask(self, positions, valid, priors):
        """Allow past positions and self; block siblings and padded keys."""
        width, old_length = positions.shape[1], self.positions.shape[1]
        key_positions = torch.cat((self.positions, positions), dim=1)
        key_valid = torch.cat((self.valid, valid), dim=1)
        key_priors = torch.cat((self.log_priors, priors), dim=1)
        self_mask = (
            torch.arange(old_length + width, device=self.device)[None, :]
            == (old_length + torch.arange(width, device=self.device))[:, None]
        )
        allowed = key_valid[:, None, :] & self.method.attention_mask(
            positions, key_positions, self_mask
        )
        allowed |= (~valid[:, :, None]) & self_mask[None]
        return allowed, self_mask, key_positions, key_valid, key_priors

    def _measure_attention(self, attention, groups, counts, key_positions, last_only):
        """Summarize attention to earlier candidate groups."""
        self.previous_group_attention = [None] * self.batch_size
        if attention is None:
            return
        for i, group in enumerate(groups):
            if group is None or last_only:
                continue
            p = [1.0] if self.method.collapse else group.priors
            if self.windows[i] is not None:
                self.windows[i].observe(
                    attention[i : i + 1, :, : counts[i]], key_positions[i], group.positions, p
                )
            previous = self.previous[i]
            if (
                not self.method.separate
                or not self.config.output_probs
                or previous is None
                or not previous[1].startswith("reasoning_")
            ):
                continue
            indices = torch.tensor(previous[0], device=self.device)
            weights = attention[i, :, : counts[i]].index_select(-1, indices)
            self.previous_group_attention[i] = self.method.summarize_attention(
                weights, group.priors
            )

    @torch.inference_mode()
    def forward_nodes(self, groups, *, last_only=False):
        """Run one forward pass for all active requests."""
        hidden, positions, valid, priors, counts = self._pack_groups(groups)
        allowed, self_mask, key_positions, key_valid, key_priors = self._build_attention_mask(
            positions, valid, priors
        )
        width, old_length = positions.shape[1], self.positions.shape[1]
        measure = (self.method.separate and self.config.output_probs) or (
            not last_only and any(window is not None for window in self.windows)
        )

        # Thinking owns the decoding policy; adapters own architecture details.
        hidden, self.cache, attention = self.method.forward(
            self.adapter,
            hidden,
            positions,
            self.cache,
            allowed,
            self_mask=self_mask,
            key_priors=key_priors,
            key_positions=key_positions,
            config=self.config,
            num_groups=self.num_groups,
            measure=measure,
        )
        self._measure_attention(attention, groups, counts, key_positions, last_only)

        # Prefill projects one final row; decoding projects every candidate row.
        if last_only:
            last = torch.tensor([max(0, size - 1) for size in counts], device=self.device)
            hidden = hidden[torch.arange(self.batch_size, device=self.device), last][:, None, :]
        logits = self.adapter.project(hidden)
        self.positions, self.valid, self.log_priors = key_positions, key_valid, key_priors
        for i, group in enumerate(groups):
            if group is not None:
                self.previous[i] = (list(range(old_length, old_length + counts[i])), group.kind)
        self.compute.add(
            counts,
            [g.kind if g else "padding" for g in groups],
            width=width,
            keys=old_length + width,
            last_only=last_only,
        )
        return [
            None if not size else logits[i, : 1 if last_only else size]
            for i, size in enumerate(counts)
        ]

    def _finish(self, index, error=None):
        """Mark a request finished and notify the caller once."""
        self.active[index] = False
        if self.on_complete:
            self.on_complete(index, error)

    def _prepare_requests(self, questions, seeds, attention_k):
        """Prepare each question and report invalid prompts."""
        self.tokens = thinking.TokenAdapter.from_tokenizer(self.adapter.tokenizer, self.model)
        self.active, self.prompts = [True] * len(questions), [[] for _ in questions]
        for i, question in enumerate(questions):
            try:
                prompt = self.adapter.prepare_prompt(question, self.tokens)
                self.results[i].prompt_tokens = len(prompt)
                thinking.validate_budgets(
                    len(prompt),
                    self.config.max_reasoning_steps,
                    self.config.max_answer_steps,
                    self.config.max_physical_slots,
                    self.model.config.max_position_embeddings,
                )
                self.prompts[i] = prompt
            except ValueError as error:
                self._finish(i, str(error))
        self.states = [
            self.method(r, self.tokens, self.config, len(p), self.device, seed)
            for r, p, seed in zip(self.results, self.prompts, seeds)
        ]
        for i, result in enumerate(self.results):
            if attention_k:
                self.windows[i] = thinking.AttentionWindow(attention_k)
                result.attention_percent = self.windows[i].rows

    def _forward(self, groups, *, last_only=False):
        """Run a batch forward pass and update compute counts."""
        logits = self.forward_nodes(groups, last_only=last_only)
        for i, result in enumerate(self.results):
            result.flops_by_phase = dict(self.compute.samples[i])
        self.stats.update(self.compute.report())
        return logits

    def _progress(self, phase):
        """Send a progress update if the caller requested one."""
        if self.on_progress:
            self.on_progress(phase, self.results)

    def _prefill(self, chunk_size):
        """Process prompt tokens before decoding."""
        self.probs = [None] * self.batch_size
        for offset in range(0, max(map(len, self.prompts)), chunk_size):
            groups = [
                Nodes(
                    p[offset : offset + chunk_size],
                    list(range(offset, min(offset + chunk_size, len(p)))),
                    [1.0] * len(p[offset : offset + chunk_size]),
                    "prompt",
                )
                if p[offset : offset + chunk_size]
                else None
                for p in self.prompts
            ]
            logits = self._forward(groups, last_only=True)
            for i, group in enumerate(groups):
                if group is not None:
                    self.probs[i] = self.method.fuse_probabilities(
                        logits[i], [1.0], self.config.temperature
                    )
            self._progress("prefill")

    def _decode(self):
        """Generate tokens for all active questions."""
        while any(self.active):
            groups, details = [None] * self.batch_size, [None] * self.batch_size
            for i, state in enumerate(self.states):
                if not self.active[i]:
                    continue
                try:
                    details[i] = state.select(self.probs[i])
                except ValueError as error:
                    self._finish(i, str(error))
                    continue
                if details[i] is None:
                    self._finish(i)
                else:
                    g = details[i]
                    groups[i] = Nodes(
                        g["token_ids"],
                        [state.position] * len(g["token_ids"]),
                        g["priors"],
                        g["kind"],
                    )
            if not any(group is not None for group in groups):
                break
            logits = self._forward(groups)
            for i, group in enumerate(groups):
                if group is None:
                    continue
                self.probs[i] = self.method.fuse_probabilities(
                    logits[i],
                    [1.0] if self.method.collapse else group.priors,
                    self.config.temperature,
                    fusion=self.config.fusion,
                )
                self.states[i].commit(details[i], self.previous_group_attention[i])
                if self.states[i].done:
                    self._finish(i)
            self._progress("decode")

    @torch.inference_mode()
    def run(
        self,
        questions,
        prefill_chunk_size=8,
        *,
        results=None,
        on_complete=None,
        on_progress=None,
        sample_seeds=None,
        stats=None,
        attention_k=0,
    ):
        """Generate answers for a batch of independent questions."""
        if prefill_chunk_size < 1 or type(attention_k) is not int or attention_k < 0:
            raise ValueError("Invalid prefill_chunk_size or attention_k")
        if not questions:
            return []
        self._reset(len(questions))
        self.results = (
            results if results is not None else [thinking.GenerationResult() for _ in questions]
        )
        seeds = sample_seeds if sample_seeds is not None else [self.config.seed] * len(questions)
        if len(seeds) != len(questions) or len(self.results) != len(questions):
            raise ValueError("Results and seeds must match questions")
        self.stats = stats if stats is not None else {}
        self.on_complete, self.on_progress = on_complete, on_progress
        self._prepare_requests(questions, seeds, attention_k)
        if any(self.active):
            self._prefill(prefill_chunk_size)
            self._decode()
        return self.results


def run_batch(model, tokenizer, questions, mode, config, prefill_chunk_size=8, **kwargs):
    """Run batched inference with the selected thinking mode."""
    return Batching(model, tokenizer, mode, config).run(questions, prefill_chunk_size, **kwargs)
