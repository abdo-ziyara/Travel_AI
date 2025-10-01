from typing import TypedDict, List, Dict, Any, Optional

class TravelPlanningState(TypedDict):
    messages: List[Dict[str, Any]]
    current_agent: str
    error_info: Dict[str, Any]
    user_preferences: Optional[Dict[str, Any]]
    destination_info: Optional[Dict[str, Any]]
    booking_progress: Optional[Dict[str, Any]]
    handoff_context: Optional[Dict[str, Any]]
    session_id: str
    flight_searches: List[Dict[str, Any]]
    accommodation_searches: List[Dict[str, Any]]
    activity_searches: List[Dict[str, Any]]
    agent_history: List[str]
    travel_dates: Optional[Dict[str, Any]]