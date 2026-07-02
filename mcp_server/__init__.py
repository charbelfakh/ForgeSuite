"""Headless MCP server exposing ForgeStation pipeline build/validate/run tools.

Imports from ``core`` only — never from ``ui`` — and keeps ``core`` Qt-free and
MCP-SDK-free. The pure tool functions live in :mod:`mcp_server.tools` (no SDK
dependency, directly unit-testable); the stdio server wrapper lives in
:mod:`mcp_server.server` and lazily imports the optional ``mcp`` package.
"""

from mcp_server.tools import (
    list_node_types,
    list_presets,
    load_pipeline,
    run_pipeline,
    save_pipeline,
    validate_pipeline,
)

__all__ = [
    "list_node_types",
    "list_presets",
    "load_pipeline",
    "run_pipeline",
    "save_pipeline",
    "validate_pipeline",
]
