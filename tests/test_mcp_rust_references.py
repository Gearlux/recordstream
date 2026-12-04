"""The Rust MCP server's answers on disk are what ``recordstream-mcp`` answers now.

``rust/recordstream/tests/references/mcp_answers.json`` is written by ``tests/mcp_rust_references.py``; the Rust test
``tests/test_mcp.rs`` replays its calls against the Rust server. When this fails, the Python server changed: write the
file again (``python tests/mcp_rust_references.py``) and make the Rust server agree.
"""

import pytest

pytest.importorskip("mcp")

from tests import mcp_rust_references  # noqa: E402


def test_the_rust_references_are_what_the_server_answers() -> None:
    assert mcp_rust_references.FILE.read_text() == mcp_rust_references.text()
