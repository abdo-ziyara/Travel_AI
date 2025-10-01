import uuid
from .state import TravelPlanningState

def create_initial_state(user_id: str, message: str, session_id: str = None) -> TravelPlanningState:
    if not session_id:
        session_id = str(uuid.uuid4())
    return TravelPlanningState(
        messages=[{"role": "user", "content": message}],
        current_agent="router",
        error_info={},
        user_preferences={},
        destination_info={},
        booking_progress={},
        handoff_context={},
        session_id=session_id,
        flight_searches=[],
        accommodation_searches=[],
        activity_searches=[],
        agent_history=[],
        travel_dates={},
    )