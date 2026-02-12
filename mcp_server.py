""" mcp_server.py """
import time
import datetime
import json
import subprocess
import asyncio
import psutil
from mcp.server import Server
from mcp.types import Tool, TextContent
from mcp.server.stdio import stdio_server

server = Server("network-mcp")


@server.list_tools()
async def list_tools() -> list[Tool]:
    """List available tools."""
    return [
        Tool(
            name="get_interface_utilization",
            description="Returns bandwidth utilization for a given interface",
            inputSchema={
                "type": "object",
                "properties": {
                    "interface": {
                        "type": "string",
                        "description": "Network interface name (e.g., 'eth0', 'en0')"
                    }
                },
                "required": ["interface"]
            }
        ),
        Tool(
            name="get_traceroute",
            description="Returns traceroute information to a given host",
            inputSchema={
                "type": "object",
                "properties": {}
            }
        )
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """Handle tool calls."""
    if name == "get_interface_utilization":
        interface = arguments.get("interface")
        stats = psutil.net_io_counters(pernic=True).get(interface)

        if not stats:
            result = {"error": "Interface not found"}
        else:
            result = {
                "type": "interface_utilization",
                "interface": interface,
                "bytes_sent": stats.bytes_sent,
                "bytes_recv": stats.bytes_recv,
                "timestamp": time.time()
            }

        return [TextContent(type="text", text=json.dumps(result))]

    if name == "get_traceroute":
        host = arguments.get("host")
        trace_output = subprocess.run(
            ['traceroute', '-m', '30', host],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

        result = {
            "type": "traceroute",
            "host": host,
            "timestamp": datetime.datetime.now().isoformat(),
            "success": trace_output.returncode == 0,
            "hops": trace_output.stdout.split('\n'),
            "output": trace_output.stdout
        }
        return [TextContent(type="text", text=json.dumps(result))]

    return [
        TextContent(
            type="text",
            text=json.dumps({"error": f"Unknown tool: {name}"})
        )
    ]

async def main() -> None:
    """Run the MCP server over stdio."""
    async with stdio_server() as (reader, writer):
        await server.run(
            reader,
            writer,
            server.create_initialization_options()
        )


if __name__ == "__main__":
    asyncio.run(main())
