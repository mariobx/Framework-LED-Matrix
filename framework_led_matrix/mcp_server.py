"""Zero-dependency pure-stdlib Model Context Protocol (MCP) stdio server.

Implements newline-delimited JSON-RPC 2.0 over ``stdin``/``stdout`` supporting
MCP protocol versions ``2025-03-26`` and ``2024-11-05``.

Output discipline:
- ONLY valid single-line JSON-RPC 2.0 responses are written to ``stdout``.
- All diagnostics go strictly to ``stderr``.
- While serving, ``sys.stdout`` is redirected to ``stderr`` when bound to the
  protocol output stream so stray prints from libraries or background animation
  threads can never corrupt the JSON-RPC framing.
"""

from __future__ import annotations

import contextlib
import json
import sys
from typing import Any, TextIO

from framework_led_matrix.ai_tools import (
    DeckToolController,
    UnknownToolError,
    get_mcp_tools,
)

# ---------------------------------------------------------------------------
# Protocol & JSON-RPC 2.0 Constants
# ---------------------------------------------------------------------------

SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = ("2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION: str = "2024-11-05"

SERVER_NAME: str = "framework-led-matrix"
SERVER_VERSION: str = "0.2.0"

# Standard JSON-RPC 2.0 error codes
ERR_PARSE_ERROR: int = -32700
ERR_INVALID_REQUEST: int = -32600
ERR_METHOD_NOT_FOUND: int = -32601
ERR_INVALID_PARAMS: int = -32602
ERR_INTERNAL_ERROR: int = -32603


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": result,
    }


def _jsonrpc_error(
    req_id: Any,
    code: int,
    message: str,
    data: Any = None,
) -> dict[str, Any]:
    err: dict[str, Any] = {
        "code": code,
        "message": message,
    }
    if data is not None:
        err["data"] = data
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": err,
    }


# ---------------------------------------------------------------------------
# MCP Stdio Server
# ---------------------------------------------------------------------------


class MCPStdioServer:
    """Pure-stdlib JSON-RPC 2.0 MCP server over newline-delimited stdio."""

    def __init__(
        self,
        controller: DeckToolController | None = None,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
        stderr: TextIO | None = None,
    ) -> None:
        self.controller: Any = (
            controller if controller is not None else DeckToolController()
        )
        self.stdin: TextIO = stdin if stdin is not None else sys.stdin
        self.stdout: TextIO = stdout if stdout is not None else sys.stdout
        self.stderr: TextIO = stderr if stderr is not None else sys.stderr
        self.initialized: bool = False
        self.protocol_version: str = DEFAULT_PROTOCOL_VERSION

    def _log(self, message: str) -> None:
        try:
            self.stderr.write(f"[{SERVER_NAME}-mcp] {message}\n")
            self.stderr.flush()
        except Exception:
            pass

    def _write_response(self, response: dict[str, Any]) -> None:
        line = json.dumps(response, separators=(",", ":"), ensure_ascii=False)
        self.stdout.write(line + "\n")
        self.stdout.flush()

    def handle_message(self, msg: Any) -> dict[str, Any] | None:
        """Process a single decoded JSON-RPC 2.0 message and return a response or ``None``."""
        if not isinstance(msg, dict):
            return _jsonrpc_error(
                None,
                ERR_INVALID_REQUEST,
                "Invalid Request: message must be a JSON object.",
            )

        has_id = "id" in msg
        req_id = msg.get("id")
        if has_id and req_id is not None and (
            isinstance(req_id, bool) or not isinstance(req_id, (int, str))
        ):
            return _jsonrpc_error(
                None,
                ERR_INVALID_REQUEST,
                "Invalid Request: 'id' must be a string, integer, or null.",
            )

        if msg.get("jsonrpc") != "2.0":
            return _jsonrpc_error(
                req_id if has_id else None,
                ERR_INVALID_REQUEST,
                "Invalid Request: 'jsonrpc' must be '2.0'.",
            )

        method = msg.get("method")
        if not isinstance(method, str) or not method:
            return _jsonrpc_error(
                req_id if has_id else None,
                ERR_INVALID_REQUEST,
                "Invalid Request: 'method' must be a non-empty string.",
            )

        # JSON-RPC 2.0 notifications omit 'id' and MUST NOT receive a response.
        if not has_id:
            if method == "notifications/initialized":
                self.initialized = True
            return None

        params = msg.get("params")
        if params is not None and not isinstance(params, dict):
            return _jsonrpc_error(
                req_id,
                ERR_INVALID_PARAMS,
                "Invalid params: expected a JSON object.",
            )
        params_dict: dict[str, Any] = params if isinstance(params, dict) else {}

        if method == "initialize":
            return self._handle_initialize(req_id, params_dict)

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": get_mcp_tools()})

        if method == "tools/call":
            return self._handle_tools_call(req_id, params_dict)

        return _jsonrpc_error(
            req_id,
            ERR_METHOD_NOT_FOUND,
            f"Method not found: {method}",
        )

    def _handle_initialize(
        self,
        req_id: Any,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        client_version = params.get("protocolVersion")
        if (
            isinstance(client_version, str)
            and client_version in SUPPORTED_PROTOCOL_VERSIONS
        ):
            negotiated = client_version
        else:
            negotiated = DEFAULT_PROTOCOL_VERSION

        self.protocol_version = negotiated
        return _jsonrpc_result(
            req_id,
            {
                "protocolVersion": negotiated,
                "capabilities": {
                    "tools": {},
                },
                "serverInfo": {
                    "name": SERVER_NAME,
                    "version": SERVER_VERSION,
                },
            },
        )

    def _handle_tools_call(
        self,
        req_id: Any,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name.strip():
            return _jsonrpc_error(
                req_id,
                ERR_INVALID_PARAMS,
                "Invalid params: 'name' must be a non-empty string.",
            )

        raw_arguments = params.get("arguments")
        if raw_arguments is None:
            arguments: dict[str, Any] = {}
        elif isinstance(raw_arguments, dict):
            arguments = raw_arguments
        else:
            return _jsonrpc_error(
                req_id,
                ERR_INVALID_PARAMS,
                "Invalid params: 'arguments' must be a JSON object when provided.",
            )

        try:
            with contextlib.redirect_stdout(self.stderr):
                result = self.controller.call_tool(name, arguments)
        except UnknownToolError as exc:
            return _jsonrpc_error(req_id, ERR_INVALID_PARAMS, str(exc))
        except Exception as exc:
            self._log(f"tool {name!r} failed: {exc}")
            error_payload = {"error": str(exc)}
            return _jsonrpc_result(
                req_id,
                {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(error_payload, indent=2),
                        }
                    ],
                    "isError": True,
                },
            )

        return _jsonrpc_result(
            req_id,
            {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(result, indent=2),
                    }
                ],
                "isError": False,
            },
        )

    def serve_forever(self) -> None:
        """Read newline-delimited JSON-RPC 2.0 requests from stdin until EOF."""
        redirected_stdout = False
        original_stdout = sys.stdout
        if self.stdout is sys.stdout:
            sys.stdout = self.stderr
            redirected_stdout = True

        try:
            while True:
                line = self.stdin.readline()
                if line == "":
                    break
                stripped = line.strip()
                if not stripped:
                    continue

                try:
                    decoded = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    self._log(f"JSON parse error: {exc}")
                    self._write_response(
                        _jsonrpc_error(
                            None,
                            ERR_PARSE_ERROR,
                            f"Parse error: {exc.msg}",
                        )
                    )
                    continue

                try:
                    response = self.handle_message(decoded)
                except Exception as exc:
                    self._log(f"Unhandled internal error: {exc}")
                    req_id = decoded.get("id") if isinstance(decoded, dict) else None
                    response = _jsonrpc_error(
                        req_id,
                        ERR_INTERNAL_ERROR,
                        f"Internal error: {exc}",
                    )

                if response is not None:
                    self._write_response(response)
        except KeyboardInterrupt:
            self._log("Received interrupt; shutting down cleanly.")
        finally:
            try:
                with contextlib.redirect_stdout(self.stderr):
                    self.controller.close()
            except Exception as exc:
                self._log(f"Error closing controller on shutdown: {exc}")
            finally:
                if redirected_stdout:
                    sys.stdout = original_stdout


def run_mcp_server() -> None:
    """Start the Framework Laptop 16 MCP stdio server (entry point for ``frameworkled mcp``)."""
    from framework_led_matrix.core.led_commands import close_modules

    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        server = MCPStdioServer(
            stdin=sys.stdin,
            stdout=real_stdout,
            stderr=sys.stderr,
        )
        server.serve_forever()
    finally:
        try:
            close_modules()
        except Exception:
            pass
        sys.stdout = real_stdout


__all__ = [
    "SUPPORTED_PROTOCOL_VERSIONS",
    "DEFAULT_PROTOCOL_VERSION",
    "SERVER_NAME",
    "SERVER_VERSION",
    "ERR_PARSE_ERROR",
    "ERR_INVALID_REQUEST",
    "ERR_METHOD_NOT_FOUND",
    "ERR_INVALID_PARAMS",
    "ERR_INTERNAL_ERROR",
    "MCPStdioServer",
    "run_mcp_server",
]

if __name__ == "__main__":
    run_mcp_server()
