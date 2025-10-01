# File: tripsage/memory.py
from typing import Dict, Any
from datetime import datetime, timezone
from mem0 import MemoryClient
from .state import TravelPlanningState
from .logging_utils import get_logger
import os


class MemoryBridge:
    def __init__(self):
        self.logger = get_logger(__name__)
        self.mem_key = os.getenv("MEM0_API_KEY", "your-default-mem0-key")
        self.client = MemoryClient(self.mem_key)  # Uses MEM0_API_KEY from environment

    async def hydrate_state(self, state: TravelPlanningState) -> TravelPlanningState:
        """
        Retrieve user-specific memories from Mem0 and update the state.
        """
        session_id = state["session_id"]
        self.logger.info(f"Hydrating state for session {session_id}")
        try:
            # Search existing memories
            memories = self.client.search(query="travel preferences", user_id=session_id)

            for memory in memories:
                # Mem0 typically stores memories as messages
                message_content = memory.get("content") if isinstance(memory, dict) else None
                if not message_content:
                    continue

                # Try parsing structured insights back into state
                if "user_preferences" in message_content:
                    state["user_preferences"] = message_content.get("user_preferences", {})
                if "destination_info" in message_content:
                    state["destination_info"] = message_content.get("destination_info", {})
                if "booking_progress" in message_content:
                    state["booking_progress"] = message_content.get("booking_progress", {})
                if "travel_dates" in message_content:
                    state["travel_dates"] = message_content.get("travel_dates", {})

            self.logger.debug(f"Hydrated state with memories: {state}")
        except Exception as e:
            self.logger.warning(f"Failed to hydrate state from Mem0: {str(e)}")
        return state

    async def extract_and_persist_insights(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract insights from the state and persist them to Mem0.
        """
        session_id = result["session_id"]
        self.logger.info(f"Persisting insights for session {session_id}")
        try:
            insights = {
                "user_preferences": result.get("user_preferences", {}),
                "destination_info": result.get("destination_info", {}),
                "booking_progress": result.get("booking_progress", {}),
                "travel_dates": result.get("travel_dates", {})
            }

            # Mem0 expects `messages`, not `data`
            self.client.add(
                messages=[{
                    "role": "user",
                    "content": f"Travel insights: {insights}"
                }],
                user_id=session_id,
                metadata={
                    "context": "travel planning",
                    "timestamp": datetime.now(timezone.utc).isoformat()
                }
            )
            self.logger.debug(f"Persisted insights to Mem0: {insights}")
            return insights
        except Exception as e:
            self.logger.warning(f"Failed to persist insights to Mem0: {str(e)}")
            return {}


def get_memory_bridge():
    return MemoryBridge()
