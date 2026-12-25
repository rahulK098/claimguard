"""Builds the claim-triage graph.

    extractor -> investigator -> reviewer -> human_gate -> writeback -> END
                      ^              |
                      +- send_back --+
    any agent / hop -- ceiling, loop guard or LLM failure --> terminate -> END

Every conditional edge is a Supervisor function; ``recursion_limit`` is set
on each invocation as a backstop only (the guards fire long before it).
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from claimguard.graph import supervisor
from claimguard.graph.nodes import NodeDeps, Nodes
from claimguard.graph.state import ClaimState
from claimguard.graph.supervisor import Node

ClaimGraph = CompiledStateGraph[Any, Any, Any, Any]


def build_graph(deps: NodeDeps, checkpointer: BaseCheckpointSaver[Any]) -> ClaimGraph:
    nodes = Nodes(deps)
    limits = deps.limits
    g: StateGraph[ClaimState, Any, Any, Any] = StateGraph(ClaimState)

    g.add_node(Node.EXTRACTOR.value, nodes.step(Node.EXTRACTOR, nodes.extractor))
    g.add_node(Node.INVESTIGATOR.value, nodes.step(Node.INVESTIGATOR, nodes.investigator))
    g.add_node(Node.REVIEWER.value, nodes.step(Node.REVIEWER, nodes.reviewer))
    g.add_node(Node.HUMAN_GATE.value, nodes.step(Node.HUMAN_GATE, nodes.human_gate))
    g.add_node(Node.WRITEBACK.value, nodes.step(Node.WRITEBACK, nodes.writeback))
    g.add_node(Node.TERMINATE.value, nodes.terminate)

    g.add_edge(START, Node.EXTRACTOR.value)
    g.add_conditional_edges(
        Node.EXTRACTOR.value,
        lambda s: supervisor.route_after_extractor(s, limits).to.value,
        [Node.INVESTIGATOR.value, Node.TERMINATE.value],
    )
    g.add_conditional_edges(
        Node.INVESTIGATOR.value,
        lambda s: supervisor.route_after_investigator(s, limits).to.value,
        [Node.REVIEWER.value, Node.TERMINATE.value],
    )
    g.add_conditional_edges(
        Node.REVIEWER.value,
        lambda s: supervisor.route_after_reviewer(s, limits).to.value,
        [Node.INVESTIGATOR.value, Node.HUMAN_GATE.value, Node.TERMINATE.value],
    )
    g.add_conditional_edges(
        Node.HUMAN_GATE.value,
        lambda s: supervisor.route_after_gate(s, limits).to.value,
        [Node.WRITEBACK.value, Node.TERMINATE.value],
    )
    g.add_edge(Node.WRITEBACK.value, END)
    g.add_edge(Node.TERMINATE.value, END)
    return g.compile(checkpointer=checkpointer)
