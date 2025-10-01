import json
from datetime import datetime, timezone
from typing import Any, Dict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from .base import BaseAgentNode
from .state import TravelPlanningState
from .config import get_settings
from .logging_utils import get_logger

logger = get_logger(__name__)

class RouterNode(BaseAgentNode):
    def __init__(self, service_registry):
        super().__init__("router", service_registry)
        settings = get_settings()
        print("OPENAI_API_KEY:", settings.openai_api_key)
        self.classifier = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.1,
            api_key=settings.openai_api_key,
        )
        self.agent_capabilities = {
            "flight_agent": {
                "description": "Flight search, booking, changes, airline information",
                "keywords": [
                    "flight",
                    "flights",
                    "fly",
                    "airline",
                    "airport",
                    "departure",
                    "arrival",
                    "booking",
                ],
                "entities": [
                    "origin",
                    "destination",
                    "departure_date",
                    "return_date",
                    "passengers",
                    "class",
                ],
            },
            "accommodation_agent": {
                "description": "Hotels, rentals, lodging, accommodation booking",
                "keywords": [
                    "hotel",
                    "hotels",
                    "accommodation",
                    "stay",
                    "rental",
                    "airbnb",
                    "lodging",
                    "room",
                ],
                "entities": [
                    "location",
                    "check_in",
                    "check_out",
                    "guests",
                    "room_type",
                ],
            },
            "budget_agent": {
                "description": "Budget planning, cost analysis, expense tracking",
                "keywords": [
                    "budget",
                    "cost",
                    "price",
                    "expensive",
                    "cheap",
                    "afford",
                    "money",
                    "expenses",
                ],
                "entities": ["budget_total", "currency", "price_range"],
            },
            "itinerary_agent": {
                "description": "Trip planning, scheduling, activities, day-by-day planning",
                "keywords": [
                    "itinerary",
                    "plan",
                    "schedule",
                    "activity",
                    "activities",
                    "tour",
                    "sightseeing",
                ],
                "entities": ["travel_dates", "duration", "activities", "preferences"],
            },
            "destination_research_agent": {
                "description": "Destination research, recommendations, local information",
                "keywords": [
                    "destination",
                    "place",
                    "city",
                    "country",
                    "visit",
                    "recommend",
                    "explore",
                    "travel",
                ],
                "entities": ["destination", "interests", "season", "duration"],
            },
            "travel_agent": {
                "description": "General travel assistance, documentation, travel tips, multi-domain queries",
                "keywords": [
                    "travel",
                    "trip",
                    "vacation",
                    "passport",
                    "visa",
                    "insurance",
                    "tips",
                ],
                "entities": ["travel_type", "duration", "group_size"],
            },
        }

    def _initialize_tools(self) -> None:
        pass

    async def process(self, state: TravelPlanningState) -> TravelPlanningState:
        last_message = state["messages"][-1]["content"] if state["messages"] else ""
        conversation_context = self._build_conversation_context(state)
        classification = await self._enhanced_classification_with_fallback(
            last_message, conversation_context
        )
        state["current_agent"] = classification["agent"]
        state["handoff_context"] = {
            "routing_confidence": classification["confidence"],
            "routing_reasoning": classification["reasoning"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "message_analyzed": last_message[:100] + "..." if len(last_message) > 100 else last_message,
        }
        self.logger.info(
            f"Routed to {classification['agent']} with confidence "
            f"{classification['confidence']:.2f}: {classification['reasoning']}"
        )
        return state

    async def _classify_intent(self, message: str, context: Dict[str, Any]) -> Dict[str, Any]:
        classification_prompt = self._build_classification_prompt(message, context)
        try:
            messages = [
                SystemMessage(content="You are an expert travel assistant intent classifier."),
                HumanMessage(content=classification_prompt),
            ]
            response = await self.classifier.ainvoke(messages)
            content = response.content if hasattr(response, "content") else str(response)
            classification = json.loads(content)
            if not self._validate_classification(classification):
                return {
                    "agent": "travel_agent",
                    "confidence": 0.5,
                    "reasoning": "Fallback routing due to classification error",
                }
            return classification
        except Exception as e:
            self.logger.error(f"Intent classification failed: {str(e)}")
            return {
                "agent": "travel_agent",
                "confidence": 0.3,
                "reasoning": f"Error in classification, using fallback: {str(e)}",
            }

    def _build_classification_prompt(self, message: str, context: Dict[str, Any]) -> str:
        context_str = ""
        if context.get("previous_searches"):
            context_str += f"Previous searches: {context['previous_searches']}\n"
        if context.get("user_preferences"):
            context_str += f"User preferences: {context['user_preferences']}\n"
        if context.get("current_trip_context"):
            context_str += f"Current trip context: {context['current_trip_context']}\n"
        return f"""
        Analyze this travel-related message and classify the primary intent.
        
        Message: "{message}"
        
        Context:
        {context_str}
        
        Available agents and their specialties:
        - flight_agent: Flight search, booking, changes, airline information
        - accommodation_agent: Hotels, rentals, lodging, accommodation booking
        - budget_agent: Budget planning, cost analysis, expense tracking
        - itinerary_agent: Trip planning, scheduling, activities, day-by-day planning
        - destination_agent: Destination research, recommendations, local information
        - travel_agent: General travel assistance, documentation, travel tips, multi-domain queries
        
        Classification Rules:
        1. If asking about specific flights, airlines, or flight booking → flight_agent
        2. If asking about hotels, accommodations, places to stay → accommodation_agent
        3. If asking about costs, budgets, expenses → budget_agent
        4. If asking about itineraries, schedules, daily plans → itinerary_agent
        5. If asking about destinations, attractions, local info → destination_agent
        6. For general travel questions or unclear intent → travel_agent
        
        Respond with valid JSON only:
        {{"agent": "agent_name", "confidence": 0.9, "reasoning": "brief explanation"}}
        """

    def _build_conversation_context(self, state: TravelPlanningState) -> Dict[str, Any]:
        context = {}
        if state["flight_searches"]:
            context["previous_searches"] = "flights"
        elif state["accommodation_searches"]:
            context["previous_searches"] = "accommodations"
        elif state["activity_searches"]:
            context["previous_searches"] = "activities"
        if state["user_preferences"]:
            context["user_preferences"] = state["user_preferences"]
        if state["destination_info"]:
            context["current_trip_context"] = state["destination_info"]
        elif state["travel_dates"]:
            context["current_trip_context"] = state["travel_dates"]
        if state["agent_history"]:
            context["recent_agents"] = state["agent_history"][-3:]
        return context

    def _validate_classification(self, classification: Dict[str, Any]) -> bool:
        required_keys = ["agent", "confidence", "reasoning"]
        valid_agents = [
            "flight_agent",
            "accommodation_agent",
            "budget_agent",
            "itinerary_agent",
            "destination_research_agent",
            "general_agent",
        ]
        if not all(key in classification for key in required_keys):
            logger.warning(f"Classification missing required keys: {classification}")
            return False
        if classification["agent"] not in valid_agents:
            logger.warning(f"Invalid agent in classification: {classification['agent']}")
            return False
        if (
            not isinstance(classification["confidence"], (int, float))
            or not 0 <= classification["confidence"] <= 1
        ):
            logger.warning(f"Invalid confidence score: {classification['confidence']}")
            return False
        if not classification.get("reasoning", "").strip():
            logger.warning("Classification reasoning is empty")
            return False
        return True

    async def _enhanced_classification_with_fallback(self, message: str, context: Dict[str, Any]) -> Dict[str, Any]:
        try:
            classification = await self._classify_intent(message, context)
            if classification["confidence"] < 0.7:
                keyword_classification = self._keyword_based_classification(message)
                if keyword_classification["confidence"] > classification["confidence"]:
                    logger.info(
                        f"Using keyword-based classification over LLM: "
                        f"{keyword_classification['agent']} "
                        f"(confidence: {keyword_classification['confidence']})"
                    )
                    return keyword_classification
            return classification
        except Exception as e:
            logger.error(f"Enhanced classification failed: {str(e)}")
            return self._get_safe_fallback_classification()

    def _keyword_based_classification(self, message: str) -> Dict[str, Any]:
        message_lower = message.lower()
        agent_scores = {}
        agent_keyword_counts = {}
        for agent, capabilities in self.agent_capabilities.items():
            score = 0
            keyword_matches = 0
            for keyword in capabilities.get("keywords", []):
                if keyword.lower() in message_lower:
                    keyword_matches += 1
                    if keyword.lower() in ["flight", "hotel", "budget", "destination"]:
                        score += 2
                    else:
                        score += 1
            agent_keyword_counts[agent] = keyword_matches
            if keyword_matches > 0:
                word_count = max(len(message_lower.split()), 1)
                agent_scores[agent] = min(0.95, score / word_count)
        if agent_scores:
            best_agent = max(agent_scores, key=agent_scores.get)
            confidence = agent_scores[best_agent]
            best_keyword_matches = agent_keyword_counts[best_agent]
            return {
                "agent": best_agent,
                "confidence": confidence,
                "reasoning": f"Keyword-based classification: {best_keyword_matches} keyword matches",
            }
        else:
            return self._get_safe_fallback_classification()

    def _get_safe_fallback_classification(self) -> Dict[str, Any]:
        return {
            "agent": "general_agent",
            "confidence": 0.3,
            "reasoning": "Safe fallback due to classification failure",
        }
