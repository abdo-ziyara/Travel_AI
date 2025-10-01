import asyncio
import sys
from .graph import TripSageOrchestrator
from .service_registry import ServiceRegistry
from .tool_registry import ToolRegistry
from .tools import flight_search, accommodation_search, destination_research, transport_search, process_payment

async def main():
    if len(sys.argv) < 2:
        print("Usage: python -m tripsage.cli [langgraph|full]")
        sys.exit(1)

    mode = sys.argv[1]
    if mode not in ["langgraph", "full"]:
        print("Invalid mode. Use 'langgraph' or 'full'.")
        sys.exit(1)

    light = mode == "langgraph"
    service_registry = ServiceRegistry()
    tool_registry = ToolRegistry()
    service_registry.register("tool_registry", tool_registry)

    if not light:
        tool_registry.register_tool("flight_search", flight_search)
        tool_registry.register_tool("accommodation_search", accommodation_search)
        tool_registry.register_tool("destination_research", destination_research)
        tool_registry.register_tool("transport_search", transport_search)
        tool_registry.register_tool("process_payment", process_payment)

    orchestrator = TripSageOrchestrator(light=light, service_registry=service_registry)
    await orchestrator.initialize()

    user_id = "user1"
    session_id = None

    print(f"Running in {'light/demo' if light else 'full'} mode. Type 'exit' to quit.")
    while True:
        message = input("User: ")
        if message.lower() == "exit":
            break

        result = await orchestrator.process_message(user_id, message, session_id)
        session_id = result["session_id"]
        print("Assistant:", result["response"])

if __name__ == "__main__":
    asyncio.run(main())