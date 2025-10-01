import re
from typing import Any
from ..base import BaseAgentNode
from ..state import TravelPlanningState
from ..logging_utils import get_logger

class AccommodationAgentNode(BaseAgentNode):
    def __init__(self, service_registry: Any):
        super().__init__("accommodation_agent", service_registry)
        self.tool_registry = service_registry.get("tool_registry")
        self._initialize_tools()

    def _initialize_tools(self) -> None:
        pass

    async def process(self, state: TravelPlanningState) -> TravelPlanningState:
        last_message = state["messages"][-1]["content"]
        self.logger.info(f"Processing accommodation request: {last_message}")

        location_match = re.search(r'in\s+(\w+)', last_message, re.IGNORECASE)
        location = location_match.group(1).capitalize() if location_match else "Los Angeles"

        accom_tool = self.tool_registry.get_tool("accommodation_search")
        if accom_tool:
            accommodations = accom_tool(location)
            response = f"Found {len(accommodations)} accommodations in {location}:\n" + "\n".join([str(a) for a in accommodations])
        else:
            response = "Accommodation search tool not available."

        state["messages"].append({"role": "assistant", "content": response, "agent": "accommodation_agent"})
        state["accommodation_searches"].append({"location": location})
        state["agent_history"].append("accommodation_agent")
        return state