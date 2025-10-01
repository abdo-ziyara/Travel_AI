from typing import Any
from .state import TravelPlanningState
from .logging_utils import get_logger

class BaseAgentNode:
    def __init__(self, name: str, service_registry: Any):
        self.name = name
        self.service_registry = service_registry
        self.logger = get_logger(__name__)

    async def process(self, state: TravelPlanningState) -> TravelPlanningState:
        raise NotImplementedError("Subclasses must implement process method")

    async def __call__(self, state: TravelPlanningState) -> TravelPlanningState:
        return await self.process(state)

    def _initialize_tools(self) -> None:
        pass