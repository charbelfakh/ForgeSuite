"""Stdio MCP server wrapping the ForgeStation pipeline tools.

This module lazily imports the optional ``mcp`` SDK (in ``requirements-dev.txt``)
so the rest of the package — and the unit tests — stay importable without it.
Transport is stdio only; no network calls are made.
"""

from __future__ import annotations

from typing import Any

from mcp_server import tools


def build_server() -> Any:
    """Construct the FastMCP server with all ForgeStation tools registered."""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover - exercised only without the SDK
        raise ImportError(
            "The 'mcp' package is required to run the MCP server. "
            "Install it with: pip install -r requirements-dev.txt  (or: pip install mcp)"
        ) from exc

    server = FastMCP("forgestation")

    @server.tool()
    def list_node_types() -> dict:
        """List every pipeline node type with its ports and default config."""
        return tools.list_node_types()

    @server.tool()
    def validate_pipeline(document: dict) -> dict:
        """Validate a pipeline document: structurally_valid = wiring/types/cycles
        OK; valid = also runnable (templates/presets/models load)."""
        return tools.validate_pipeline(document)

    @server.tool()
    def run_pipeline(document: dict, image_path: str) -> dict:
        """Run a pipeline against an image and return verdict / score / outputs."""
        return tools.run_pipeline(document, image_path)

    @server.tool()
    def load_pipeline(path: str) -> dict:
        """Load a pipeline document from a JSON file on disk."""
        return tools.load_pipeline(path)

    @server.tool()
    def save_pipeline(path: str, document: dict) -> dict:
        """Save a pipeline document to a JSON file on disk."""
        return tools.save_pipeline(path, document)

    @server.tool()
    def list_presets() -> dict:
        """List trained model presets (for anomaly / object-detection nodes)."""
        return tools.list_presets()

    return server


def main() -> None:
    """Run the server over stdio (blocks until the client disconnects)."""
    build_server().run()


if __name__ == "__main__":
    main()
