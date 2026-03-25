"""MCP Agent Bridge — expose any CLI agent as an MCP tool server.

Runs a streamable-http MCP server with a single `ask_agent` tool that
forwards natural-language requests to a CLI agent (e.g. OpenClaw) and
returns the response.
"""

import asyncio
import functools
import json
import os
import shlex
import subprocess

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

load_dotenv()

AGENT_COMMAND = os.environ.get(
    "AGENT_COMMAND",
    "docker exec openclaw openclaw agent --message {message} --json --session-id {session}",
)
AGENT_SESSION = os.environ.get("AGENT_SESSION", "dost")
TIMEOUT = int(os.environ.get("AGENT_TIMEOUT", "120"))

mcp = FastMCP(
    "agent-bridge",
    host="0.0.0.0",
    port=8808,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


def _run_agent(cmd: str, timeout: int) -> tuple[int, str, str]:
    """Run agent command synchronously (called in a thread)."""
    result = subprocess.run(
        cmd, shell=True, capture_output=True, text=True, timeout=timeout
    )
    return result.returncode, result.stdout, result.stderr


@mcp.tool()
async def ask_agent(message: str) -> str:
    """Send a natural-language request to the agent and return its response.

    The agent has access to tools like shell commands, file operations,
    web search, and more. Just describe what you need in plain language.
    """
    cmd = AGENT_COMMAND.format(
        message=shlex.quote(message),
        session=shlex.quote(AGENT_SESSION),
    )

    loop = asyncio.get_event_loop()
    try:
        returncode, stdout, stderr = await loop.run_in_executor(
            None, functools.partial(_run_agent, cmd, TIMEOUT)
        )
    except subprocess.TimeoutExpired:
        return "Agent timed out. Try a simpler request."
    except Exception as e:
        return f"Failed to reach agent: {e}"

    if returncode != 0:
        return f"Agent error: {stderr}" if stderr else "Agent returned an error."

    raw = stdout.strip()

    try:
        data = json.loads(raw)
        # OpenClaw: result.payloads[].text
        payloads = data.get("result", {}).get("payloads", [])
        if payloads:
            texts = [p["text"] for p in payloads if p.get("text")]
            if texts:
                return "\n".join(texts)
        # Fallback: check common keys
        for key in ("message", "content", "reply", "text", "output"):
            if key in data:
                return str(data[key])
        return json.dumps(data, indent=2)
    except json.JSONDecodeError:
        return raw


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
