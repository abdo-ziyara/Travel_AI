from typing import Any
from ..base import BaseAgentNode
from ..state import TravelPlanningState

class ErrorRecoveryNode(BaseAgentNode):
    def __init__(self, service_registry: Any):
        super().__init__("error_recovery", service_registry)

    async def process(self, state: TravelPlanningState) -> TravelPlanningState:
        self.logger.info("Recovering from error")
        state["error_info"] = {}
        return state