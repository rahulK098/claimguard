"""Regenerates docs/api/openapi-*.json from the live FastAPI apps.

Kept for the docs policy's muscle memory; it is the same as
``claimguard export-openapi``:

    uv run python scripts/export_openapi.py

Both apps are constructed only to read their route tables; no lifespan runs,
so this never touches a database, a provider or the fixtures.
"""

from claimguard.cli import export_openapi

if __name__ == "__main__":
    export_openapi()
