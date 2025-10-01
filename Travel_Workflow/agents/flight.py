import re
from typing import Any
from ..base import BaseAgentNode
from ..state import TravelPlanningState
from ..logging_utils import get_logger

class FlightAgentNode(BaseAgentNode):
    def __init__(self, service_registry: Any):
        super().__init__("flight_agent", service_registry)
        self.tool_registry = service_registry.get("tool_registry")
        self._initialize_tools()

    def _initialize_tools(self) -> None:
        pass

    async def process(self, state: TravelPlanningState) -> TravelPlanningState:
        """ 
        Handle flight search requests using the flight_search tool.
        example user message: "Find me flights from NYC to LAX next weekend."
        gets origin, destination from the message and uses the flight_search tool to find flights.
        
        """
        print(f"State messages: {state['messages']}")
        last_message = state["messages"][-1]["content"]
        self.logger.info(f"Processing flight request: {last_message}")

        # origin_match = re.search(r'from\s+(\w+)', last_message, re.IGNORECASE)
        # dest_match = re.search(r'to\s+(\w+)', last_message, re.IGNORECASE)
        # origin = origin_match.group(1).upper() if origin_match else "NYC"
        # destination = dest_match.group(1).upper() if dest_match else "LAX"

        flight_tool = self.tool_registry.get_tool("flight_search")
        print(f"Using flight tool: {flight_tool}")
        if flight_tool:
            flights = flight_tool(str(last_message), str(last_message))
            print(f"Flight tool found flights: {flights}")
            response = f"Found {len(flights)} flights {flights} :\n"
        else:
            response = "Flight search tool not available."

        state["messages"].append({"role": "assistant", "content": response, "agent": "flight_agent"})
        state["flight_searches"].append({"origin": last_message, "destination": last_message})
        state["agent_history"].append("flight_agent")
        return state