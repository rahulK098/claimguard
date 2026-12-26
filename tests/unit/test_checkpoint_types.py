"""The checkpointer restores only allow-listed types (`CHECKPOINT_TYPES`).

A type missing from the list is not a crash at write time: LangGraph logs
"Blocked deserialization" when it restores the checkpoint, and the value
comes back wrong. Found in the Phase 8 live run, when the new
`EscalationReason` enum was missing. This walks every type reachable from
`ClaimState` so the next new enum or model can't be missed.
"""

from __future__ import annotations

import types
import typing
from enum import Enum

from pydantic import BaseModel

from claimguard.graph.state import CHECKPOINT_TYPES, ClaimState


def _reachable(tp: object, seen: set[type]) -> None:
    origin = typing.get_origin(tp)
    if origin is not None or isinstance(tp, types.UnionType):
        for arg in typing.get_args(tp):
            _reachable(arg, seen)
        return
    if not isinstance(tp, type) or tp in seen:
        return
    if issubclass(tp, BaseModel):
        seen.add(tp)
        for field in tp.model_fields.values():
            _reachable(field.annotation, seen)
    elif issubclass(tp, Enum):
        seen.add(tp)


def test_every_model_and_enum_in_the_state_can_be_restored() -> None:
    seen: set[type] = set()
    _reachable(ClaimState, seen)
    missing = sorted(t.__name__ for t in seen - set(CHECKPOINT_TYPES))
    assert missing == []
