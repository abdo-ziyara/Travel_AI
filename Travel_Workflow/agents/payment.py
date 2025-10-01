from typing import Any
from ..base import BaseAgentNode
from ..state import TravelPlanningState
from ..logging_utils import get_logger

class PaymentAgentNode(BaseAgentNode):
    def __init__(self, service_registry: Any):
        super().__init__("payment_agent", service_registry)
        self.tool_registry = service_registry.get("tool_registry")
        self._initialize_tools()

    def _initialize_tools(self) -> None:
        pass

    async def process(self, state: TravelPlanningState) -> TravelPlanningState:
        last_message = state["messages"][-1]["content"]
        self.logger.info(f"Processing payment request: {last_message}")

        payment_tool = self.tool_registry.get_tool("process_payment")
        if payment_tool:
            result = payment_tool(last_message)
            response = result
        else:
            response = "Payment tool not available."

        state["messages"].append({"role": "assistant", "content": response, "agent": "payment_agent"})
        state["booking_progress"] = {"paid": True}
        state["agent_history"].append("payment_agent")
        return state