from typing import Any
from ..base import BaseAgentNode
from ..state import TravelPlanningState

class MemoryUpdateNode(BaseAgentNode):
    def __init__(self, service_registry: Any):
        super().__init__("memory_update", service_registry)

    async def process(self, state: TravelPlanningState) -> TravelPlanningState:
        self.logger.info("Updating memory (dummy operation)")
        return state