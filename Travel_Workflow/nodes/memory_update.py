from typing import Any
from ..base import BaseAgentNode
from ..state import TravelPlanningState
from ..memory import get_memory_bridge


class MemoryUpdateNode(BaseAgentNode):
    def __init__(self, service_registry: Any):
        super().__init__("memory_update", service_registry)
        self.memory_bridge = get_memory_bridge()  # get an instance of MemoryBridge

    async def process(self, state: TravelPlanningState) -> TravelPlanningState:
        self.logger.info("Updating memory with latest travel planning state")

        try:
            # Persist insights to Mem0 via MemoryBridge
            insights = await self.memory_bridge.extract_and_persist_insights(state)

            if insights:
                self.logger.info(f"Successfully updated memory with insights: {insights}")
            else:
                self.logger.warning("No insights were persisted to Mem0")

        except Exception as e:
            self.logger.error(f"Memory update failed: {str(e)}")

        return state
