"""Scenario tests drive whole claims through the graph, like the integration
tests, so they share the in-process claims-system fixture."""

from tests.integration.conftest import claims_system_client

__all__ = ["claims_system_client"]
