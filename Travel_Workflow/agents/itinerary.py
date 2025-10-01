from typing import Any
from ..base import BaseAgentNode
from ..state import TravelPlanningState
from ..logging_utils import get_logger

class ItineraryAgentNode(BaseAgentNode):
    def __init__(self, service_registry: Any):
        super().__init__("itinerary_agent", service_registry)
        self.tool_registry = service_registry.get("tool_registry")
        self._initialize_tools()

    def _initialize_tools(self) -> None:
        pass

    async def process(self, state: TravelPlanningState) -> TravelPlanningState:
        last_message = state["messages"][-1]["content"]
        self.logger.info(f"Processing itinerary request: {last_message}")

        response = "Day 1: Arrival and sightseeing\nDay 2: Beach activities\nDay 3: Departure"

        state["messages"].append({"role": "assistant", "content": response, "agent": "itinerary_agent"})
        state["agent_history"].append("itinerary_agent")
        return state