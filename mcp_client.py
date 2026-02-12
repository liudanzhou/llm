""" mcp_client.py """
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def mcp_client(arguments: dict):
    """Run the MCP client."""
    # Define server parameters
    server_params = StdioServerParameters(
        command="python3.12",
        args=["mcp_server.py"],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            # Initialize the connection
            results = []
            await session.initialize()

            # List available tools
            tools = await session.list_tools()
            print("Available tools:")
            for tool in tools.tools:
                print(f"  - {tool.name}: {tool.description}")

            # Call get_interface_utilization
            print("\nCalling get_interface_utilization...\n")
            response = await session.call_tool("get_interface_utilization",
                                               arguments={"interface": arguments.get("interface")})
            for content in response.content:
                print(content.text)
                results.append(content.text)

            # Call get_traceroute
            print("\nCalling get_traceroute...\n")
            response = await session.call_tool("get_traceroute",
                                               arguments={"host": arguments.get("host")})
            for content in response.content:
                print(content.text)
                results.append(content.text)
            return results


if __name__ == "__main__":
    mcp_results = asyncio.run(mcp_client({"interface": "en0", "host": "www.google.com"}))
    print(f"Final mcp_results: {mcp_results}")
