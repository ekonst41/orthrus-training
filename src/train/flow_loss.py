"""FlashMap flow matching and semigroup distillation on packed Orthrus blocks."""

from dataclasses import dataclass
from typing import NamedTuple

import torch

from src.model import flow_jump, flow_time
from src.train.loss import Attention, layer_weights, packed_views


@dataclass(frozen=True)
class FlowTeacher:
    attention: tuple[Attention, ...]
    time_weight: torch.Tensor

    @classmethod
    def from_model(cls, model):
        """Snapshot only the flow weights. The frozen AR/MLP weights and K/V are shared."""
        attention = tuple(
            Attention(
                *(w.detach().clone() if w is not None else None for w in layer_weights(layer).diff)
            )
            for layer in model.model.layers
        )
        return cls(attention, model.flow_time.weight.detach().clone())


class MapTargets(NamedTuple):
    first: torch.Tensor
    second: torch.Tensor
    fraction: torch.Tensor


@torch.no_grad()
def _features(model, labels, keep, start, end, generator, chunk_size, *, diagonal, first=None):
    """Build features in vocabulary-sized chunks. Replay the noise for the second jump."""
    shape = labels.shape
    labels, keep = labels.flatten(), keep.flatten()
    start = start[..., None].expand(shape).reshape(-1, 1)
    end = end[..., None].expand(shape).reshape(-1, 1)
    if first is not None:
        first = first.flatten(0, -2)
    size = labels.numel()
    embedding = model.model.embed_tokens.weight
    features = embedding.new_empty(size, embedding.shape[1])
    for lo in range(0, size, chunk_size):
        hi = min(lo + chunk_size, size)
        s, t = start[lo:hi], end[lo:hi]
        state = torch.randn(
            hi - lo,
            model.vocab_size,
            device=labels.device,
            dtype=torch.float32,
            generator=generator,
        )
        state.mul_(1 - s)
        state.scatter_add_(1, labels[lo:hi, None], s * keep[lo:hi, None])
        if first is not None:
            middle = (s + t) / 2
            probs = model.lm_head(first[lo:hi].to(model.lm_head.weight.dtype)).float().softmax(-1)
            state = flow_jump(state, probs, s, middle)
            s = middle
        features[lo:hi] = model.flow_features(state, s, t, diagonal=diagonal)
    return features.reshape(*shape, -1)


def flow_states(
    model,
    input_ids,
    anchors,
    labels,
    keep,
    chunk_size,
    compiled,
    kernel_options,
    generator,
    teacher,
):
    is_map = model.draft_mode == "flow_map"
    if is_map and teacher is None:
        raise ValueError("flow_map training requires a frozen flow teacher")
    if generator is None:
        generator = torch.Generator(device=input_ids.device)
        generator.seed()
    kwargs = {"device": anchors.device, "generator": generator}
    sampled = flow_time(torch.rand(anchors.shape, **kwargs), model.vocab_size)
    start = end = sampled
    if is_map:
        other = flow_time(torch.rand(anchors.shape, **kwargs), model.vocab_size)
        start, end = torch.minimum(start, other), torch.maximum(start, other)
        draw = torch.rand(anchors.shape, **kwargs)
        # Half diagonal and 1/16 full jumps.
        diagonal = draw < 0.5
        full = draw >= 15 / 16
        start = torch.where(full, 0.0, torch.where(diagonal, sampled, start))
        end = torch.where(full, 1.0, torch.where(diagonal, sampled, end))
        replay = generator.clone_state()

    anchor_ids = input_ids.gather(1, anchors)
    draft, _ = packed_views(model, input_ids, anchors, compiled, kernel_options)

    def denoise(features, s, t, frozen=None):
        time_weight = frozen.time_weight if frozen is not None else None
        blocks = model.flow_block(anchor_ids, features, s, t, time_weight)
        frozen_diff = frozen.attention if frozen is not None else None
        states = draft(blocks.flatten(1, 2), frozen_diff)
        return states.reshape(*anchors.shape, model.config.block_size, -1)[:, :, 1:]

    features = _features(
        model, labels, keep, start, end, generator, chunk_size, diagonal=not is_map
    )
    student = denoise(features, start, end)
    if not is_map:
        return student, None

    with torch.no_grad():
        middle = (start + end) / 2
        # Compute the three target evaluations against the same AR K/V as the student.
        first_features = _features(
            model, labels, keep, start, middle, replay.clone_state(), chunk_size, diagonal=False
        )
        first = denoise(first_features, start, middle)
        second_features = _features(
            model,
            labels,
            keep,
            start,
            end,
            replay.clone_state(),
            chunk_size,
            diagonal=False,
            first=first,
        )
        second = denoise(second_features, middle, end)
        # On the diagonal the student's input features also equal the teacher's.
        diagonal = start == end
        frozen = denoise(features, start, start, teacher)
        diagonal_rows = diagonal[..., None].expand_as(keep)[keep]
        first = torch.where(diagonal_rows[:, None], frozen[keep], first[keep])
        # Eq. 7 with u = (s + t) / 2, so (u - s) / (t - s) = 1/2.
        fraction = 0.5 * (1 - end) / (1 - middle).clamp_min(1e-6)
        fraction = torch.where(diagonal, 1.0, fraction)[..., None].expand_as(keep)[keep]
    return student, MapTargets(first, second[keep], fraction)
