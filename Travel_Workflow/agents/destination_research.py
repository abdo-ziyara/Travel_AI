import re
from typing import Any
from ..base import BaseAgentNode
from ..state import TravelPlanningState
from ..logging_utils import get_logger

class DestinationResearchAgentNode(BaseAgentNode):
    def __init__(self, service_registry: Any):
        super().__init__("destination_research_agent", service_registry)
        self.tool_registry = service_registry.get("tool_registry")
        self._initialize_tools()

    def _initialize_tools(self) -> None:
        pass

    async def process(self, state: TravelPlanningState) -> TravelPlanningState:
        last_message = state["messages"][-1]["content"]
        self.logger.info(f"Processing destination research: {last_message}")

        dest_match = re.search(r'about\s+(\w+)', last_message, re.IGNORECASE)
        destination = dest_match.group(1).capitalize() if dest_match else "Los Angeles"

        research_tool = self.tool_registry.get_tool("destination_research")
        if research_tool:
            info = research_tool(destination)
            response = f"Research on {destination}:\n" + "\n".join([str(i) for i in info])
        else:
            response = "Destination research tool not available."

        state["messages"].append({"role": "assistant", "content": response, "agent": "destination_research_agent"})
        state["destination_info"] = {"destination": destination}
        state["agent_history"].append("destination_research_agent")
        return state