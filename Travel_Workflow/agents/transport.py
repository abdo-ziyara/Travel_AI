import re
from typing import Any
from ..base import BaseAgentNode
from ..state import TravelPlanningState
from ..logging_utils import get_logger

class TransportAgentNode(BaseAgentNode):
    def __init__(self, service_registry: Any):
        super().__init__("transport_agent", service_registry)
        self.tool_registry = service_registry.get("tool_registry")
        self._initialize_tools()

    def _initialize_tools(self) -> None:
        pass

    async def process(self, state: TravelPlanningState) -> TravelPlanningState:
        last_message = state["messages"][-1]["content"]
        self.logger.info(f"Processing transport request: {last_message}")

        location_match = re.search(r'in\s+(\w+)', last_message, re.IGNORECASE)
        location = location_match.group(1).capitalize() if location_match else "Los Angeles"

        transport_tool = self.tool_registry.get_tool("transport_search")
        if transport_tool:
            transports = transport_tool(location)
            response = f"Found {len(transports)} transport options in {location}:\n" + "\n".join([str(t) for t in transports])
        else:
            response = "Transport search tool not available."

        state["messages"].append({"role": "assistant", "content": response, "agent": "transport_agent"})
        state["agent_history"].append("transport_agent")
        return state