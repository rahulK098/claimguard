"""The claim-triage graph: agents, deterministic Supervisor, guards, human gate.

``builder.build_graph`` wires it; ``runner.ClaimRunner`` is what callers use
to start a run, see it park at the human gate, and resume it with a decision.
"""
