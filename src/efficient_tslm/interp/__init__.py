"""Tools to ask where the answer's information comes from: prompt segments, input-level
ablations, and hooks for recording, patching and attention knockout inside the LLM."""

from efficient_tslm.interp.hooks import (
    AttentionEdgeKnockout,
    ResidualPatcher,
    ResidualRecorder,
    answer_logprobs,
    decoder_layers,
    edge_mask,
    forward_hidden,
    knockout,
    option_logprobs,
    replace,
)
from efficient_tslm.interp.segments import SEGMENTS, Assembled, assemble, with_answers

__all__ = [
    "SEGMENTS", "Assembled", "assemble", "with_answers", "knockout", "replace", "forward_hidden",
    "option_logprobs", "answer_logprobs", "decoder_layers", "ResidualRecorder", "ResidualPatcher",
    "AttentionEdgeKnockout", "edge_mask",
]
