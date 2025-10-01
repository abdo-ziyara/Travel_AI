from typing import Any
from ..base import BaseAgentNode
from ..state import TravelPlanningState
from ..logging_utils import get_logger

class BudgetAgentNode(BaseAgentNode):
    def __init__(self, service_registry: Any):
        super().__init__("budget_agent", service_registry)
        self.tool_registry = service_registry.get("tool_registry")
        self._initialize_tools()

    def _initialize_tools(self) -> None:
        pass

    async def process(self, state: TravelPlanningState) -> TravelPlanningState:
        last_message = state["messages"][-1]["content"]
        self.logger.info(f"Processing budget request: {last_message}")

        response = "Your estimated budget for the trip is $1500, including flights ($300), accommodations ($500), and activities ($700)."

        state["messages"].append({"role": "assistant", "content": response, "agent": "budget_agent"})
        state["agent_history"].append("budget_agent")
        return state