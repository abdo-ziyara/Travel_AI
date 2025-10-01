from enum import Enum
from typing import Optional, Tuple, Dict, Any

class HandoffTrigger(Enum):
    TASK_COMPLETION = "task_completion"

class HandoffContext:
    def __init__(self, context: Dict[str, Any] = None):
        self.context = context or {}

    def model_dump(self):
        return self.context

class HandoffCoordinator:
    def determine_next_agent(self, current_agent: str, state: Dict[str, Any], trigger: HandoffTrigger) -> Optional[Tuple[str, HandoffContext]]:
        return None

def get_handoff_coordinator():
    return HandoffCoordinator()