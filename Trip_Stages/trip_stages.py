import asyncio
import json
import logging
import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from enum import Enum
from dataclasses import dataclass, field
import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from typing_extensions import TypedDict

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# ============================================================================
# LOGGING SETUP
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def get_logger(name: str):
    return logging.getLogger(name)


# ============================================================================
# CONFIGURATION
# ============================================================================

def get_openai_api_key() -> str:
    """Get OpenAI API key from environment"""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY not found in environment variables. "
            "Please set it with: export OPENAI_API_KEY='your-key'"
        )
    return api_key


def get_llm(temperature=0.7, max_tokens=500):
    """Get LLM with proper configuration and token limits"""
    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=get_openai_api_key(),
    )


# ============================================================================
# ENUMS AND DATA MODELS
# ============================================================================

class HandoffTrigger(Enum):
    """Reasons for agent handoffs"""
    TASK_COMPLETION = "task_completion"
    USER_REQUEST = "user_request"
    ERROR_ESCALATION = "error_escalation"
    MISSING_INFO = "missing_info"


@dataclass
class HandoffContext:
    """Context for agent handoffs"""
    from_agent: str
    to_agent: str
    reason: str
    context_data: Dict[str, Any] = field(default_factory=dict)
    
    def model_dump(self) -> Dict[str, Any]:
        return {
            "from_agent": self.from_agent,
            "to_agent": self.to_agent,
            "reason": self.reason,
            "context_data": self.context_data
        }


# ============================================================================
# STATE DEFINITION
# ============================================================================

class TravelPlanningState(TypedDict, total=False):
    """Main state for travel planning conversations"""
    session_id: str
    user_id: str
    messages: List[Dict[str, Any]]
    current_agent: str
    awaiting_user_input: bool  # NEW: Flag to prevent routing loops
    conversation_turn: int  # NEW: Track conversation turns
    user_preferences: Dict[str, Any]
    destination_info: Dict[str, Any]
    flight_info: Dict[str, Any]
    accommodation_info: Dict[str, Any]
    budget_info: Dict[str, Any]
    itinerary_info: Dict[str, Any]
    booking_progress: Dict[str, Any]
    error_info: Dict[str, Any]
    handoff_context: Dict[str, Any]
    metadata: Dict[str, Any]


# ============================================================================
# DUMMY DATA GENERATORS
# ============================================================================

class DummyDataGenerator:
    """Generate realistic dummy data for travel planning"""
    
    DESTINATIONS = ["Paris", "Tokyo", "New York", "London", "Barcelona", "Dubai", "Sydney"]
    AIRLINES = ["Delta", "United", "Emirates", "British Airways", "Lufthansa", "Air France"]
    HOTELS = ["Hilton", "Marriott", "Hyatt", "InterContinental", "Four Seasons"]
    
    @staticmethod
    def generate_flights(origin: str, destination: str, date: str) -> List[Dict[str, Any]]:
        """Generate dummy flight data"""
        flights = []
        for i in range(3):
            price = 300 + (i * 150)
            flights.append({
                "flight_id": f"FL{uuid.uuid4().hex[:8].upper()}",
                "airline": DummyDataGenerator.AIRLINES[i % len(DummyDataGenerator.AIRLINES)],
                "origin": origin,
                "destination": destination,
                "departure": date,
                "departure_time": f"{8 + i*4}:00 AM",
                "arrival_time": f"{2 + i*4}:00 PM",
                "duration": f"{6 + i} hours",
                "price": price,
                "class": "Economy",
                "stops": i,
                "available_seats": 50 - (i * 10)
            })
        return flights
    
    @staticmethod
    def generate_accommodations(destination: str, checkin: str, checkout: str) -> List[Dict[str, Any]]:
        """Generate dummy accommodation data"""
        accommodations = []
        for i in range(3):
            price_per_night = 100 + (i * 75)
            accommodations.append({
                "hotel_id": f"HT{uuid.uuid4().hex[:8].upper()}",
                "name": f"{DummyDataGenerator.HOTELS[i % len(DummyDataGenerator.HOTELS)]} {destination}",
                "destination": destination,
                "checkin": checkin,
                "checkout": checkout,
                "price_per_night": price_per_night,
                "rating": 4.5 - (i * 0.3),
                "reviews": 1000 - (i * 200),
                "amenities": ["WiFi", "Pool", "Gym", "Restaurant"][:3-i],
                "room_type": ["Suite", "Deluxe Room", "Standard Room"][i],
                "distance_to_center": f"{1 + i} km"
            })
        return accommodations
    
    @staticmethod
    def generate_itinerary(destination: str, days: int) -> List[Dict[str, Any]]:
        """Generate dummy itinerary"""
        activities = {
            "Paris": ["Visit Eiffel Tower", "Louvre Museum", "Notre-Dame Cathedral", "Versailles Palace"],
            "Tokyo": ["Senso-ji Temple", "Tokyo Tower", "Shibuya Crossing", "Mount Fuji Tour"],
            "New York": ["Statue of Liberty", "Central Park", "Times Square", "Brooklyn Bridge"],
            "London": ["Big Ben", "British Museum", "Tower of London", "Buckingham Palace"],
            "Barcelona": ["Sagrada Familia", "Park Guell", "La Rambla", "Gothic Quarter"],
        }
        
        default_activities = ["City Tour", "Local Cuisine", "Shopping", "Cultural Sites"]
        destination_activities = activities.get(destination, default_activities)
        
        itinerary = []
        for day in range(1, min(days + 1, 5)):
            itinerary.append({
                "day": day,
                "date": (datetime.now() + timedelta(days=day)).strftime("%Y-%m-%d"),
                "activities": [
                    {
                        "time": f"{9 + i*3}:00 AM" if i < 2 else f"{2 + (i-2)*3}:00 PM",
                        "activity": destination_activities[i % len(destination_activities)],
                        "duration": "2-3 hours",
                        "estimated_cost": "$20-50"
                    }
                    for i in range(min(3, len(destination_activities)))
                ]
            })
        return itinerary


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def create_initial_state(
    user_id: str, 
    message: str, 
    session_id: Optional[str] = None,
    existing_state: Optional[TravelPlanningState] = None
) -> TravelPlanningState:
    """Create initial state for a conversation or append to existing state"""
    if existing_state:
        # Append new message to existing conversation
        existing_state["messages"].append({"role": "user", "content": message})
        existing_state["awaiting_user_input"] = False
        existing_state["conversation_turn"] = existing_state.get("conversation_turn", 0) + 1
        return existing_state
    
    # Create new state
    if not session_id:
        session_id = f"session_{uuid.uuid4().hex[:12]}"
    
    return TravelPlanningState(
        session_id=session_id,
        user_id=user_id,
        messages=[{"role": "user", "content": message}],
        current_agent="router",
        awaiting_user_input=False,
        conversation_turn=1,
        user_preferences={},
        destination_info={},
        flight_info={},
        accommodation_info={},
        budget_info={},
        itinerary_info={},
        booking_progress={},
        error_info={},
        handoff_context={},
        metadata={"created_at": datetime.now().isoformat()}
    )


# ============================================================================
# SERVICE REGISTRY (Dependency Injection)
# ============================================================================

class ServiceRegistry:
    """Simple service registry for dependency injection"""
    
    def __init__(self):
        self._services = {}
        self.data_generator = DummyDataGenerator()
    
    def register(self, name: str, service: Any):
        self._services[name] = service
    
    def get(self, name: str) -> Any:
        return self._services.get(name)


def get_default_config():
    """Get default configuration"""
    return {
        "model": "gpt-4o-mini",
        "temperature": 0.7,
        "max_retries": 3
    }


# ============================================================================
# MEMORY AND HANDOFF COORDINATORS
# ============================================================================

class MemoryBridge:
    """Bridge for memory operations"""
    
    async def hydrate_state(self, state: TravelPlanningState) -> TravelPlanningState:
        """Hydrate state with user context"""
        # Simulate loading user preferences
        if not state.get("user_preferences"):
            state["user_preferences"] = {
                "preferred_airline": "Any",
                "budget_range": "moderate",
                "travel_class": "economy"
            }
        return state
    
    async def extract_and_persist_insights(self, state: TravelPlanningState) -> Dict[str, Any]:
        """Extract and persist conversation insights"""
        insights = {
            "destinations_searched": list(state.get("destination_info", {}).keys()),
            "budget_discussed": bool(state.get("budget_info")),
            "bookings_made": len(state.get("booking_progress", {}))
        }
        logger.info(f"Persisted insights: {insights}")
        return insights


class HandoffCoordinator:
    """Coordinate agent handoffs"""
    
    def determine_next_agent(
        self, 
        current_agent: str, 
        state: TravelPlanningState, 
        trigger: HandoffTrigger
    ) -> Optional[Tuple[str, HandoffContext]]:
        """Determine if handoff is needed"""
        # For this demo, we don't do automatic handoffs
        # Each agent completes and returns to user
        return None


def get_memory_bridge() -> MemoryBridge:
    return MemoryBridge()


def get_handoff_coordinator() -> HandoffCoordinator:
    return HandoffCoordinator()


class CheckpointManager:
    """Manage checkpointers"""
    
    async def get_async_checkpointer(self):
        """Get async checkpointer (fallback to MemorySaver)"""
        return MemorySaver()


def get_checkpoint_manager() -> CheckpointManager:
    return CheckpointManager()


# ============================================================================
# BASE AGENT NODE
# ============================================================================

class BaseAgentNode:
    """Base class for all agent nodes"""
    
    def __init__(self, node_name: str, service_registry: ServiceRegistry):
        self.node_name = node_name
        self.service_registry = service_registry
        self.logger = get_logger(node_name)
    
    def _initialize_tools(self) -> None:
        """Initialize tools for the agent. Override in subclasses."""
        pass


# ============================================================================
# ROUTER NODE
# ============================================================================

class RouterNode(BaseAgentNode):
    """Intelligent routing node using semantic analysis"""
    
    def __init__(self, service_registry: ServiceRegistry):
        super().__init__("router", service_registry)
        
        try:
            self.classifier = get_llm(temperature=0.1, max_tokens=300)
            self.use_llm = True
            logger.info("Router initialized with GPT-4o-mini")
        except Exception as e:
            logger.warning(f"Failed to initialize LLM classifier: {e}")
            self.classifier = None
            self.use_llm = False
        
        self.agent_capabilities = {
            "flight_agent": {
                "description": "Flight search, booking, changes, airline information",
                "keywords": [
                    "flight", "flights", "fly", "airline", "airport",
                    "departure", "arrival", "booking", "plane"
                ],
            },
            "accommodation_agent": {
                "description": "Hotels, rentals, lodging, accommodation booking",
                "keywords": [
                    "hotel", "hotels", "accommodation", "stay",
                    "rental", "airbnb", "lodging", "room"
                ],
            },
            "budget_agent": {
                "description": "Budget planning, cost analysis, expense tracking",
                "keywords": [
                    "budget", "cost", "price", "expensive",
                    "cheap", "afford", "money", "expenses"
                ],
            },
            "itinerary_agent": {
                "description": "Trip planning, scheduling, activities, day-by-day planning",
                "keywords": [
                    "itinerary", "plan", "schedule", "activity",
                    "activities", "tour", "sightseeing", "things to do"
                ],
            },
            "destination_research_agent": {
                "description": "Destination research, recommendations, local information",
                "keywords": [
                    "destination", "place", "city", "country",
                    "visit", "recommend", "explore", "travel", "where"
                ],
            },
            "general_agent": {
                "description": "General travel assistance, documentation, travel tips",
                "keywords": [
                    "travel", "trip", "vacation", "passport",
                    "visa", "insurance", "tips", "help"
                ],
            },
        }
    
    async def __call__(self, state: TravelPlanningState) -> TravelPlanningState:
        """Route to appropriate agent based on intent"""
        return await self.process(state)
    
    async def process(self, state: TravelPlanningState) -> TravelPlanningState:
        """Analyze user intent and route to appropriate agent"""
        
        # Check if we already have a response (shouldn't re-route)
        if state.get("awaiting_user_input", False):
            state["awaiting_user_input"] = False
            self.logger.info("Resetting awaiting_user_input flag")
        
        # Get the last message
        if not state["messages"]:
            state["current_agent"] = "general_agent"
            return state
        
        last_message = state["messages"][-1]
        
        # Only route on user messages
        if last_message.get("role") != "user":
            self.logger.info("Last message is not from user, maintaining state")
            return state
        
        user_message = last_message["content"]
        
        # Build conversation context
        conversation_context = self._build_conversation_context(state)
        
        # Perform classification
        classification = await self._enhanced_classification_with_fallback(
            user_message, conversation_context
        )
        
        # Update state with routing decision
        state["current_agent"] = classification["agent"]
        state["handoff_context"] = {
            "routing_confidence": classification["confidence"],
            "routing_reasoning": classification["reasoning"],
            "timestamp": datetime.now().isoformat(),
            "message_analyzed": user_message[:100] + "..."
            if len(user_message) > 100
            else user_message,
        }
        
        self.logger.info(
            f"Routed to {classification['agent']} with confidence "
            f"{classification['confidence']:.2f}: {classification['reasoning']}"
        )
        
        return state
    
    def _build_conversation_context(self, state: TravelPlanningState) -> Dict[str, Any]:
        """Build conversation context for better routing"""
        context = {}
        
        if state.get("flight_info"):
            context["previous_searches"] = "flights"
        elif state.get("accommodation_info"):
            context["previous_searches"] = "accommodations"
        elif state.get("itinerary_info"):
            context["previous_searches"] = "activities"
        
        if state.get("user_preferences"):
            context["user_preferences"] = state["user_preferences"]
        
        if state.get("destination_info"):
            context["current_trip_context"] = state["destination_info"]
        
        return context
    
    async def _enhanced_classification_with_fallback(
        self, message: str, context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Enhanced classification with fallback"""
        try:
            if self.use_llm and self.classifier:
                classification = await self._classify_intent_with_llm(message, context)
                
                if self._validate_classification(classification):
                    if context.get("previous_searches"):
                        prev_search = context["previous_searches"]
                        if prev_search in classification["agent"]:
                            classification["confidence"] = min(0.95, classification["confidence"] + 0.05)
                            classification["reasoning"] += " (context-boosted)"
                    
                    return classification
                else:
                    logger.warning("LLM classification failed validation, using keyword fallback")
            
            classification = self._keyword_based_classification(message)
            
            if context.get("previous_searches"):
                prev_search = context["previous_searches"]
                if prev_search in classification["agent"]:
                    classification["confidence"] = min(0.95, classification["confidence"] + 0.1)
                    classification["reasoning"] += " (context-boosted)"
            
            return classification
        
        except Exception as e:
            logger.error(f"Enhanced classification failed: {str(e)}")
            return self._get_safe_fallback_classification()
    
    async def _classify_intent_with_llm(
        self, message: str, context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Classify user intent using LLM"""
        classification_prompt = self._build_classification_prompt(message, context)
        
        try:
            messages = [
                SystemMessage(
                    content="You are an expert travel assistant intent classifier. "
                    "Respond ONLY with valid JSON, no other text."
                ),
                HumanMessage(content=classification_prompt),
            ]
            
            response = await self.classifier.ainvoke(messages)
            content = response.content if hasattr(response, "content") else str(response)
            
            # Clean response
            content = content.strip()
            if content.startswith("```json"):
                content = content[7:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()
            
            classification = json.loads(content)
            return classification
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM response as JSON: {e}")
            return self._keyword_based_classification(message)
        except Exception as e:
            logger.error(f"LLM classification failed: {str(e)}")
            return self._keyword_based_classification(message)
    
    def _build_classification_prompt(
        self, message: str, context: Dict[str, Any]
    ) -> str:
        """Build the classification prompt"""
        context_str = ""
        if context.get("previous_searches"):
            context_str += f"Previous searches: {context['previous_searches']}\n"
        
        return f"""Analyze this travel-related message and classify the primary intent.

Message: "{message}"

Context:
{context_str if context_str else "No prior context"}

Available agents:
- flight_agent: Flight search, booking, changes
- accommodation_agent: Hotels, rentals, lodging
- budget_agent: Budget planning, cost analysis
- itinerary_agent: Trip planning, activities
- destination_research_agent: Destination recommendations
- general_agent: General travel assistance

Respond with valid JSON only:
{{"agent": "agent_name", "confidence": 0.9, "reasoning": "brief explanation"}}"""
    
    def _validate_classification(self, classification: Dict[str, Any]) -> bool:
        """Validate classification result"""
        required_keys = ["agent", "confidence", "reasoning"]
        valid_agents = [
            "flight_agent", "accommodation_agent", "budget_agent",
            "itinerary_agent", "destination_research_agent", "general_agent"
        ]
        
        if not all(key in classification for key in required_keys):
            return False
        
        if classification["agent"] not in valid_agents:
            return False
        
        if not isinstance(classification["confidence"], (int, float)) or not 0 <= classification["confidence"] <= 1:
            return False
        
        if not classification.get("reasoning", "").strip():
            return False
        
        return True
    
    def _keyword_based_classification(self, message: str) -> Dict[str, Any]:
        """Keyword-based classification fallback"""
        message_lower = message.lower()
        agent_scores = {}
        
        for agent, capabilities in self.agent_capabilities.items():
            score = 0
            keyword_matches = 0
            
            for keyword in capabilities.get("keywords", []):
                if keyword.lower() in message_lower:
                    keyword_matches += 1
                    if keyword.lower() in ["flight", "hotel", "budget", "destination", "itinerary"]:
                        score += 2
                    else:
                        score += 1
            
            if keyword_matches > 0:
                word_count = max(len(message_lower.split()), 1)
                agent_scores[agent] = min(0.95, score / word_count * 2)
        
        if agent_scores:
            best_agent = max(agent_scores, key=agent_scores.get)
            confidence = agent_scores[best_agent]
            
            return {
                "agent": best_agent,
                "confidence": confidence,
                "reasoning": f"Keyword-based classification for {best_agent}",
            }
        else:
            return self._get_safe_fallback_classification()
    
    def _get_safe_fallback_classification(self) -> Dict[str, Any]:
        """Safe fallback classification"""
        return {
            "agent": "general_agent",
            "confidence": 0.3,
            "reasoning": "Safe fallback - no clear intent detected",
        }


# ============================================================================
# AGENT NODES
# ============================================================================

class FlightAgentNode:
    """Flight search and booking agent"""
    
    def __init__(self, service_registry: ServiceRegistry):
        self.service_registry = service_registry
        self.data_generator = service_registry.data_generator
        self.logger = get_logger("flight_agent")
        
        try:
            self.llm = get_llm(temperature=0.7, max_tokens=800)
            self.use_llm = True
            logger.info("Flight Agent initialized with GPT-4o-mini")
        except Exception as e:
            logger.warning(f"Flight Agent using fallback responses: {e}")
            self.llm = None
            self.use_llm = False
    
    async def __call__(self, state: TravelPlanningState) -> TravelPlanningState:
        self.logger.info("Flight Agent: Processing flight request")
        
        # Extract user message
        user_message = [msg for msg in state["messages"] if msg.get("role") == "user"][-1]["content"]
        
        # Extract travel details
        origin = "New York"
        destination = "Paris"
        date = (datetime.now() + timedelta(days=30)).strftime("%Y-%m-%d")
        
        # Check for destination in message
        for dest in DummyDataGenerator.DESTINATIONS:
            if dest.lower() in user_message.lower():
                destination = dest
                break
        
        # Generate flight options
        flights = self.data_generator.generate_flights(origin, destination, date)
        state["flight_info"] = {
            "origin": origin,
            "destination": destination,
            "date": date,
            "results": flights
        }
        
        # Generate response
        if self.use_llm and self.llm:
            response = await self._generate_llm_response(user_message, flights, origin, destination, date)
        else:
            response = self._generate_fallback_response(flights, origin, destination, date)
        
        state["messages"].append({
            "role": "assistant",
            "content": response,
            "agent": "flight_agent"
        })
        
        return state
    
    async def _generate_llm_response(
        self, user_message: str, flights: List[Dict], origin: str, destination: str, date: str
    ) -> str:
        """Generate intelligent response using LLM"""
        flights_summary = "\n".join([
            f"- {f['airline']}: ${f['price']}, {f['departure_time']}-{f['arrival_time']}, "
            f"{f['duration']}, {f['stops']} stops"
            for f in flights[:3]
        ])
        
        prompt = f"""You are a helpful flight booking assistant. The user asked: "{user_message}"

You found these flights from {origin} to {destination} on {date}:
{flights_summary}

Provide a friendly, concise response that:
1. Acknowledges their request
2. Presents the flight options clearly
3. Highlights key differences (price, duration, stops)
4. Asks if they'd like to proceed or need help with hotels

Keep the response natural and conversational, under 200 words."""
        
        try:
            messages = [
                SystemMessage(content="You are a friendly travel booking assistant specializing in flights."),
                HumanMessage(content=prompt)
            ]
            response = await self.llm.ainvoke(messages)
            return response.content
        except Exception as e:
            logger.error(f"LLM response generation failed: {e}")
            return self._generate_fallback_response(flights, origin, destination, date)
    
    def _generate_fallback_response(
        self, flights: List[Dict], origin: str, destination: str, date: str
    ) -> str:
        """Generate fallback response without LLM"""
        response = f"I found {len(flights)} flights from {origin} to {destination} on {date}:\n\n"
        for i, flight in enumerate(flights, 1):
            response += f"{i}. {flight['airline']} - ${flight['price']}\n"
            response += f"   Departure: {flight['departure_time']} | Arrival: {flight['arrival_time']}\n"
            response += f"   Duration: {flight['duration']} | Stops: {flight['stops']}\n\n"
        
        response += "Would you like to book any of these flights or search for accommodations?"
        return response


class AccommodationAgentNode:
    """Accommodation search agent"""
    
    def __init__(self, service_registry: ServiceRegistry):
        self.service_registry = service_registry
        self.data_generator = service_registry.data_generator
        self.logger = get_logger("accommodation_agent")
        
        try:
            self.llm = get_llm(temperature=0.7, max_tokens=800)
            self.use_llm = True
        except Exception as e:
            logger.warning(f"Accommodation Agent using fallback responses: {e}")
            self.llm = None
            self.use_llm = False
    
    async def __call__(self, state: TravelPlanningState) -> TravelPlanningState:
        self.logger.info("Accommodation Agent: Processing hotel request")
        
        # Get destination from flight info or message
        destination = state.get("flight_info", {}).get("destination", "Paris")
        checkin = (datetime.now() + timedelta(days=30)).strftime("%Y-%m-%d")
        checkout = (datetime.now() + timedelta(days=33)).strftime("%Y-%m-%d")
        
        # Generate accommodation options
        accommodations = self.data_generator.generate_accommodations(destination, checkin, checkout)
        state["accommodation_info"] = {
            "destination": destination,
            "checkin": checkin,
            "checkout": checkout,
            "results": accommodations
        }
        
        # Get user message for context
        user_message = [msg for msg in state["messages"] if msg.get("role") == "user"][-1]["content"]
        
        # Generate response
        if self.use_llm and self.llm:
            response = await self._generate_llm_response(user_message, accommodations, destination)
        else:
            response = self._generate_fallback_response(accommodations, destination)
        
        state["messages"].append({
            "role": "assistant",
            "content": response,
            "agent": "accommodation_agent"
        })
        
        return state
    
    async def _generate_llm_response(
        self, user_message: str, accommodations: List[Dict], destination: str
    ) -> str:
        """Generate intelligent response using LLM"""
        hotels_summary = "\n".join([
            f"- {h['name']}: ${h['price_per_night']}/night, {h['rating']} stars, "
            f"{h['room_type']}, {h['distance_to_center']} from center"
            for h in accommodations[:3]
        ])
        
        prompt = f"""You are a helpful accommodation booking assistant. The user asked: "{user_message}"

You found these hotels in {destination}:
{hotels_summary}

Provide a friendly, concise response that:
1. Acknowledges their request
2. Presents the hotel options clearly
3. Highlights key features (location, amenities, value)
4. Asks if they'd like more details or want to plan their itinerary

Keep the response natural and conversational, under 200 words."""
        
        try:
            messages = [
                SystemMessage(content="You are a friendly travel booking assistant specializing in accommodations."),
                HumanMessage(content=prompt)
            ]
            response = await self.llm.ainvoke(messages)
            return response.content
        except Exception as e:
            logger.error(f"LLM response generation failed: {e}")
            return self._generate_fallback_response(accommodations, destination)
    
    def _generate_fallback_response(
        self, accommodations: List[Dict], destination: str
    ) -> str:
        """Generate fallback response without LLM"""
        response = f"Here are {len(accommodations)} accommodation options in {destination}:\n\n"
        for i, hotel in enumerate(accommodations, 1):
            response += f"{i}. {hotel['name']} - ${hotel['price_per_night']}/night\n"
            response += f"   Rating: {hotel['rating']}⭐ ({hotel['reviews']} reviews)\n"
            response += f"   Room: {hotel['room_type']} | Distance: {hotel['distance_to_center']}\n"
            response += f"   Amenities: {', '.join(hotel['amenities'])}\n\n"
        
        response += "Would you like to book any of these hotels or plan your itinerary?"
        return response


class BudgetAgentNode:
    """Budget planning agent"""
    
    def __init__(self, service_registry: ServiceRegistry):
        self.service_registry = service_registry
        self.logger = get_logger("budget_agent")
        
        try:
            self.llm = get_llm(temperature=0.7, max_tokens=600)
            self.use_llm = True
        except Exception as e:
            logger.warning(f"Budget Agent using fallback responses: {e}")
            self.llm = None
            self.use_llm = False
    
    async def __call__(self, state: TravelPlanningState) -> TravelPlanningState:
        self.logger.info("Budget Agent: Analyzing budget")
        
        # Calculate budget from available info
        flight_cost = 0
        if state.get("flight_info", {}).get("results"):
            flight_cost = state["flight_info"]["results"][0]["price"]
        
        accommodation_cost = 0
        if state.get("accommodation_info", {}).get("results"):
            hotel = state["accommodation_info"]["results"][0]
            nights = 3  # Default
            accommodation_cost = hotel["price_per_night"] * nights
        
        daily_expenses = 100  # Estimated daily expenses
        total_days = 3
        food_activities = daily_expenses * total_days
        
        total = flight_cost + accommodation_cost + food_activities
        
        state["budget_info"] = {
            "flight": flight_cost,
            "accommodation": accommodation_cost,
            "food_and_activities": food_activities,
            "total": total,
            "currency": "USD"
        }
        
        # Get user message for context
        user_message = [msg for msg in state["messages"] if msg.get("role") == "user"][-1]["content"]
        
        if self.use_llm and self.llm:
            response = await self._generate_llm_response(user_message, state["budget_info"])
        else:
            response = self._generate_fallback_response(state["budget_info"])
        
        state["messages"].append({
            "role": "assistant",
            "content": response,
            "agent": "budget_agent"
        })
        
        return state
    
    async def _generate_llm_response(self, user_message: str, budget_info: Dict) -> str:
        """Generate intelligent budget response"""
        prompt = f"""You are a helpful travel budget planning assistant. The user asked: "{user_message}"

Budget breakdown:
- Flights: ${budget_info['flight']}
- Accommodation: ${budget_info['accommodation']}
- Food & Activities: ${budget_info['food_and_activities']}
- Total: ${budget_info['total']}

Provide a friendly response that:
1. Presents the budget breakdown clearly
2. Offers money-saving tips if appropriate
3. Asks if they want to adjust anything

Keep it under 150 words."""
        
        try:
            messages = [
                SystemMessage(content="You are a friendly travel budget planning assistant."),
                HumanMessage(content=prompt)
            ]
            response = await self.llm.ainvoke(messages)
            return response.content
        except Exception as e:
            logger.error(f"LLM response generation failed: {e}")
            return self._generate_fallback_response(budget_info)
    
    def _generate_fallback_response(self, budget_info: Dict) -> str:
        """Generate fallback budget response"""
        response = "Here's your estimated budget breakdown:\n\n"
        response += f"✈️ Flights: ${budget_info['flight']}\n"
        response += f"🏨 Accommodation: ${budget_info['accommodation']}\n"
        response += f"🍽️ Food & Activities: ${budget_info['food_and_activities']}\n"
        response += f"━━━━━━━━━━━━━━━━━━━━\n"
        response += f"💰 Total: ${budget_info['total']}\n\n"
        response += "Would you like to adjust your budget or explore different options?"
        return response


class DestinationResearchAgentNode:
    """Destination research agent"""
    
    def __init__(self, service_registry: ServiceRegistry):
        self.service_registry = service_registry
        self.data_generator = service_registry.data_generator
        self.logger = get_logger("destination_research_agent")
        
        try:
            self.llm = get_llm(temperature=0.7, max_tokens=700)
            self.use_llm = True
        except Exception as e:
            logger.warning(f"Destination Agent using fallback responses: {e}")
            self.llm = None
            self.use_llm = False
    
    async def __call__(self, state: TravelPlanningState) -> TravelPlanningState:
        self.logger.info("Destination Research Agent: Researching destinations")
        
        # Recommend destinations
        destinations = DummyDataGenerator.DESTINATIONS[:3]
        
        user_message = [msg for msg in state["messages"] if msg.get("role") == "user"][-1]["content"]
        
        if self.use_llm and self.llm:
            response = await self._generate_llm_response(user_message, destinations)
        else:
            response = self._generate_fallback_response(destinations)
        
        state["destination_info"] = {"recommendations": destinations}
        state["messages"].append({
            "role": "assistant",
            "content": response,
            "agent": "destination_research_agent"
        })
        
        return state
    
    async def _generate_llm_response(self, user_message: str, destinations: List[str]) -> str:
        """Generate intelligent destination recommendations"""
        prompt = f"""You are a travel destination expert. The user asked: "{user_message}"

Top recommended destinations: {', '.join(destinations)}

Provide a friendly response that:
1. Recommends these destinations with brief highlights
2. Mentions what makes each special
3. Asks which interests them for flight/hotel search

Keep it conversational, under 200 words."""
        
        try:
            messages = [
                SystemMessage(content="You are a friendly travel destination expert."),
                HumanMessage(content=prompt)
            ]
            response = await self.llm.ainvoke(messages)
            return response.content
        except Exception as e:
            logger.error(f"LLM response generation failed: {e}")
            return self._generate_fallback_response(destinations)
    
    def _generate_fallback_response(self, destinations: List[str]) -> str:
        """Generate fallback destination response"""
        response = "Based on popular trends, here are some amazing destinations:\n\n"
        for i, dest in enumerate(destinations, 1):
            response += f"{i}. {dest}\n"
            response += f"   Perfect for: Culture, History, Cuisine\n"
            response += f"   Best time: Spring & Fall\n"
            response += f"   Estimated budget: $1,500-2,500\n\n"
        
        response += "Which destination interests you? I can help you search for flights and hotels!"
        return response


class ItineraryAgentNode:
    """Itinerary planning agent"""
    
    def __init__(self, service_registry: ServiceRegistry):
        self.service_registry = service_registry
        self.data_generator = service_registry.data_generator
        self.logger = get_logger("itinerary_agent")
        
        try:
            self.llm = get_llm(temperature=0.7, max_tokens=1000)
            self.use_llm = True
        except Exception as e:
            logger.warning(f"Itinerary Agent using fallback responses: {e}")
            self.llm = None
            self.use_llm = False
    
    async def __call__(self, state: TravelPlanningState) -> TravelPlanningState:
        self.logger.info("Itinerary Agent: Creating itinerary")
        
        # Get destination
        destination = state.get("flight_info", {}).get("destination") or \
                     state.get("accommodation_info", {}).get("destination", "Paris")
        
        # Generate itinerary
        days = 3
        itinerary = self.data_generator.generate_itinerary(destination, days)
        state["itinerary_info"] = {
            "destination": destination,
            "days": days,
            "schedule": itinerary
        }
        
        user_message = [msg for msg in state["messages"] if msg.get("role") == "user"][-1]["content"]
        
        if self.use_llm and self.llm:
            response = await self._generate_llm_response(user_message, destination, itinerary)
        else:
            response = self._generate_fallback_response(destination, itinerary)
        
        state["messages"].append({
            "role": "assistant",
            "content": response,
            "agent": "itinerary_agent"
        })
        
        return state
    
    async def _generate_llm_response(
        self, user_message: str, destination: str, itinerary: List[Dict]
    ) -> str:
        """Generate intelligent itinerary response"""
        itinerary_summary = "\n".join([
            f"Day {day['day']}: {', '.join([a['activity'] for a in day['activities']])}"
            for day in itinerary
        ])
        
        prompt = f"""You are a travel itinerary planning expert. The user asked: "{user_message}"

{len(itinerary)}-day itinerary for {destination}:
{itinerary_summary}

Provide a friendly response that:
1. Presents the day-by-day plan
2. Highlights key activities
3. Asks if they want modifications

Keep it under 250 words."""
        
        try:
            messages = [
                SystemMessage(content="You are a friendly travel itinerary planner."),
                HumanMessage(content=prompt)
            ]
            response = await self.llm.ainvoke(messages)
            return response.content
        except Exception as e:
            logger.error(f"LLM response generation failed: {e}")
            return self._generate_fallback_response(destination, itinerary)
    
    def _generate_fallback_response(self, destination: str, itinerary: List[Dict]) -> str:
        """Generate fallback itinerary response"""
        response = f"Here's your {len(itinerary)}-day itinerary for {destination}:\n\n"
        for day_plan in itinerary:
            response += f"📅 Day {day_plan['day']} - {day_plan['date']}\n"
            for activity in day_plan['activities']:
                response += f"   {activity['time']}: {activity['activity']}\n"
                response += f"   Duration: {activity['duration']} | Cost: {activity['estimated_cost']}\n"
            response += "\n"
        
        response += "Would you like to modify this itinerary or get more details?"
        return response


# ============================================================================
# UTILITY NODES
# ============================================================================

class MemoryUpdateNode:
    """Update memory with conversation insights"""
    
    def __init__(self, service_registry: ServiceRegistry):
        self.service_registry = service_registry
        self.logger = get_logger("memory_update")
    
    async def __call__(self, state: TravelPlanningState) -> TravelPlanningState:
        self.logger.info("Memory Update: Persisting conversation insights")
        # In production, this would save to database
        state["awaiting_user_input"] = True
        return state


class ErrorRecoveryNode:
    """Handle errors and recovery"""
    
    def __init__(self, service_registry: ServiceRegistry):
        self.service_registry = service_registry
        self.logger = get_logger("error_recovery")
    
    async def __call__(self, state: TravelPlanningState) -> TravelPlanningState:
        self.logger.info("Error Recovery: Handling error")
        
        error_info = state.get("error_info", {})
        error_count = error_info.get("error_count", 0)
        
        if error_count > 2:
            response = "I apologize for the technical difficulties. Please try again or contact support."
        else:
            response = "I encountered an issue, but I'm retrying your request."
        
        state["messages"].append({
            "role": "assistant",
            "content": response,
            "agent": "error_recovery"
        })
        
        # Reset error count
        state["error_info"] = {"error_count": 0}
        
        return state


# ============================================================================
# MAIN ORCHESTRATOR
# ============================================================================

class TripSageOrchestrator:
    """Enhanced LangGraph orchestrator for TripSage AI"""

    def __init__(
        self,
        service_registry: Optional[ServiceRegistry] = None,
        checkpointer: Optional[Any] = None,
        config: Optional[Any] = None,
    ):
        """Initialize the orchestrator"""
        self.service_registry = service_registry or ServiceRegistry()
        self.config = config or get_default_config()
        self.checkpointer = checkpointer or MemorySaver()
        self.memory_bridge = get_memory_bridge()
        self.handoff_coordinator = get_handoff_coordinator()
        self.graph = self._build_graph()
        self.compiled_graph = None
        self._initialized = False
        self.session_states = {}  # Store session states

    async def initialize(self) -> None:
        """Async initialization"""
        if self._initialized:
            return

        if self.checkpointer is None or isinstance(self.checkpointer, MemorySaver):
            try:
                checkpoint_manager = get_checkpoint_manager()
                self.checkpointer = await checkpoint_manager.get_async_checkpointer()
                logger.info("Initialized checkpointer")
            except Exception as e:
                logger.warning(f"Using MemorySaver: {e}")
                self.checkpointer = MemorySaver()

        self.compiled_graph = self.graph.compile(checkpointer=self.checkpointer)
        self._initialized = True
        logger.info("TripSage orchestrator initialized successfully")

    def _build_graph(self) -> StateGraph:
        """Construct the main orchestration graph"""
        logger.info("Building LangGraph orchestration graph")

        graph = StateGraph(TravelPlanningState)

        # Add nodes
        router_node = RouterNode(self.service_registry)
        graph.add_node("router", router_node)

        flight_agent_node = FlightAgentNode(self.service_registry)
        accommodation_agent_node = AccommodationAgentNode(self.service_registry)
        budget_agent_node = BudgetAgentNode(self.service_registry)
        destination_research_agent_node = DestinationResearchAgentNode(self.service_registry)
        itinerary_agent_node = ItineraryAgentNode(self.service_registry)

        graph.add_node("flight_agent", flight_agent_node)
        graph.add_node("accommodation_agent", accommodation_agent_node)
        graph.add_node("budget_agent", budget_agent_node)
        graph.add_node("destination_research_agent", destination_research_agent_node)
        graph.add_node("itinerary_agent", itinerary_agent_node)
        graph.add_node("general_agent", self._create_general_agent())

        memory_update_node = MemoryUpdateNode(self.service_registry)
        error_recovery_node = ErrorRecoveryNode(self.service_registry)
        graph.add_node("memory_update", memory_update_node)
        graph.add_node("error_recovery", error_recovery_node)

        # Set entry point
        graph.set_entry_point("router")

        # Add conditional routing
        graph.add_conditional_edges(
            "router",
            self._route_to_agent,
            {
                "flight_agent": "flight_agent",
                "accommodation_agent": "accommodation_agent",
                "budget_agent": "budget_agent",
                "itinerary_agent": "itinerary_agent",
                "destination_research_agent": "destination_research_agent",
                "general_agent": "general_agent",
                "error_recovery": "error_recovery",
                "end": END,
            },
        )

        # CRITICAL FIX: Agent completion flows - REMOVED "continue" edge
        for agent in [
            "flight_agent",
            "accommodation_agent",
            "budget_agent",
            "itinerary_agent",
            "destination_research_agent",
            "general_agent",
        ]:
            graph.add_conditional_edges(
                agent,
                self._determine_next_step,
                {
                    "memory": "memory_update",
                    "error": "error_recovery",
                    "end": END,  # Main path - end after agent responds
                    # REMOVED: "continue": "router"  # This caused the infinite loop!
                },
            )

        # CRITICAL FIX: Memory update goes to END, not back to router
        graph.add_edge("memory_update", END)
        
        graph.add_conditional_edges(
            "error_recovery", 
            self._handle_recovery, 
            {"retry": "router", "end": END}
        )

        logger.info("Graph construction completed")
        return graph

    def _route_to_agent(self, state: TravelPlanningState) -> str:
        """Determine which agent should handle the current state"""
        current_agent = state.get("current_agent")

        if current_agent in [
            "flight_agent",
            "accommodation_agent",
            "budget_agent",
            "itinerary_agent",
            "destination_research_agent",
            "general_agent",
        ]:
            return current_agent

        error_info = state.get("error_info", {})
        error_count = error_info.get("error_count", 0)
        if error_count > 2:
            return "error_recovery"

        return "general_agent"

    def _determine_next_step(self, state: TravelPlanningState) -> str:
        """CRITICAL FIX: Determine the next step after agent completion"""
        
        # Check for errors first
        error_info = state.get("error_info", {})
        if error_info.get("error_count", 0) > 0:
            return "error"
        
        # Get the last message
        last_message = state["messages"][-1] if state["messages"] else {}
        
        # CRITICAL: If the last message is from assistant, END the conversation
        # This prevents the infinite loop back to router
        if last_message.get("role") == "assistant":
            # Check if we should save memory before ending
            if (state.get("flight_info") or 
                state.get("accommodation_info") or 
                state.get("budget_info") or
                state.get("itinerary_info")):
                return "memory"  # Will save memory then END
            
            # Otherwise end immediately
            return "end"
        
        # If somehow we have a user message as last (shouldn't happen), end anyway
        return "end"

    def _handle_recovery(self, state: TravelPlanningState) -> str:
        """Handle error recovery decisions"""
        error_info = state.get("error_info", {})
        error_count = error_info.get("error_count", 0)
        retry_threshold = 3

        if error_count < retry_threshold:
            return "retry"
        else:
            return "end"

    def _create_general_agent(self):
        """Create a general-purpose agent"""
        
        try:
            llm = get_llm(temperature=0.7, max_tokens=500)
            use_llm = True
            logger.info("General Agent initialized with GPT-4o-mini")
        except Exception as e:
            logger.warning(f"General Agent using fallback responses: {e}")
            llm = None
            use_llm = False
        
        async def general_agent(state: TravelPlanningState) -> TravelPlanningState:
            logger.info("Executing general agent")
            
            # Get user message
            user_message = [msg for msg in state["messages"] if msg.get("role") == "user"][-1]["content"]
            
            # Generate response
            if use_llm and llm:
                try:
                    prompt = f"""You are a helpful travel planning assistant. The user said: "{user_message}"

Provide a friendly, helpful response that:
1. Acknowledges their message warmly
2. Explains what you can help with (flights, hotels, budgets, itineraries, destinations)
3. Asks a specific question to help them get started

Keep the response conversational and under 150 words."""
                    
                    messages = [
                        SystemMessage(content="You are TripSage, a friendly AI travel planning assistant."),
                        HumanMessage(content=prompt)
                    ]
                    response = await llm.ainvoke(messages)
                    response_content = response.content
                except Exception as e:
                    logger.error(f"LLM response generation failed: {e}")
                    response_content = _get_fallback_general_response()
            else:
                response_content = _get_fallback_general_response()
            
            response_message = {
                "role": "assistant",
                "content": response_content,
                "agent": "general_agent",
            }

            state["messages"].append(response_message)
            state["current_agent"] = "general_agent"

            return state
        
        def _get_fallback_general_response():
            return (
                "I'm here to help with your travel planning! "
                "I can assist you with:\n\n"
                "✈️ Flight searches and bookings\n"
                "🏨 Hotel and accommodation searches\n"
                "💰 Budget planning and optimization\n"
                "🗺️ Destination research and recommendations\n"
                "📅 Itinerary planning and scheduling\n\n"
                "What would you like help with today? Just let me know your "
                "destination, travel dates, or any specific travel needs!"
            )

        return general_agent

    async def process_message(
        self, user_id: str, message: str, session_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Main entry point for processing user messages"""
        try:
            await self.initialize()

            # Get or create session state
            if session_id and session_id in self.session_states:
                # Append to existing conversation
                existing_state = self.session_states[session_id]
                initial_state = create_initial_state(
                    user_id, message, session_id, existing_state
                )
            else:
                # Create new conversation
                initial_state = create_initial_state(user_id, message, session_id)
                session_id = initial_state["session_id"]

            try:
                initial_state = await self.memory_bridge.hydrate_state(initial_state)
            except Exception as e:
                logger.warning(f"Failed to hydrate state: {e}")

            config = {"configurable": {"thread_id": session_id}}

            # Run the graph
            result = await self.compiled_graph.ainvoke(initial_state, config=config)

            # Store session state
            self.session_states[session_id] = result

            try:
                insights = await self.memory_bridge.extract_and_persist_insights(result)
                logger.debug(f"Persisted insights: {insights}")
            except Exception as e:
                logger.warning(f"Failed to persist insights: {e}")

            # Extract response
            response_content = "I'm ready to help with your travel planning!"
            for msg in reversed(result["messages"]):
                if msg.get("role") == "assistant":
                    response_content = msg["content"]
                    break

            logger.info(f"Successfully processed message for user {user_id}")

            return {
                "response": response_content,
                "session_id": session_id,
                "agent_used": result.get("current_agent", "router"),
                "state": result,
            }

        except Exception as e:
            logger.error(f"Error processing message: {str(e)}")
            logger.exception("Full traceback:")
            return {
                "response": (
                    "I apologize, but I encountered an error processing your request. "
                    "Please try again."
                ),
                "session_id": session_id,
                "error": str(e),
            }

    async def get_session_state(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get the current state for a session"""
        return self.session_states.get(session_id)


# ============================================================================
# DEMO / TEST FUNCTIONS
# ============================================================================

async def demo_conversation():
    """Run a demo conversation to test the orchestrator"""
    print("=" * 70)
    print("TripSage AI - Travel Planning Assistant Demo")
    print("Powered by GPT-4o-mini with Max Tokens Control")
    print("=" * 70)
    print()
    
    orchestrator = TripSageOrchestrator()
    await orchestrator.initialize()
    
    user_id = "demo_user_001"
    session_id = None
    
    test_messages = [
        "Hi! I'm thinking about taking a vacation",
        "I want to visit Paris next month",
        "Can you show me some flights from New York?",
        "Great! Now I need a place to stay in Paris",
        "How much is this trip going to cost me in total?",
        "Can you create a 3-day itinerary for my Paris trip?",
    ]
    
    for i, message in enumerate(test_messages, 1):
        print(f"\n{'─' * 70}")
        print(f"👤 User: {message}")
        print(f"{'─' * 70}")
        
        result = await orchestrator.process_message(user_id, message, session_id)
        session_id = result["session_id"]
        
        agent_used = result['agent_used']
        handoff_context = result['state'].get('handoff_context', {})
        confidence = handoff_context.get('routing_confidence', 'N/A')
        reasoning = handoff_context.get('routing_reasoning', 'N/A')
        
        print(f"\n🤖 Agent: {agent_used}")
        if confidence != 'N/A':
            print(f"📊 Confidence: {confidence:.2f}")
            print(f"💭 Reasoning: {reasoning}")
        print(f"\n💬 Response:")
        print(result['response'])
        print()
        
        await asyncio.sleep(1)
    
    print("=" * 70)
    print("✅ Demo completed successfully!")
    print("=" * 70)
    
    final_state = await orchestrator.get_session_state(session_id)
    if final_state:
        print("\n📊 CONVERSATION SUMMARY:")
        print(f"   Session ID: {session_id}")
        print(f"   Total messages: {len(final_state.get('messages', []))}")
        print(f"   Conversation turns: {final_state.get('conversation_turn', 0)}")
        print(f"   Flight searches: {1 if final_state.get('flight_info') else 0}")
        print(f"   Accommodation searches: {1 if final_state.get('accommodation_info') else 0}")
        print(f"   Budget calculations: {1 if final_state.get('budget_info') else 0}")
        print(f"   Itineraries created: {1 if final_state.get('itinerary_info') else 0}")


async def interactive_demo():
    """Run an interactive demo"""
    print("=" * 70)
    print("TripSage AI - Interactive Demo")
    print("=" * 70)
    print("\n💡 Try asking about flights, hotels, budgets, itineraries, or destinations")
    print("Type 'exit' or 'quit' to end\n")
    
    orchestrator = TripSageOrchestrator()
    await orchestrator.initialize()
    
    user_id = "interactive_user"
    session_id = None
    
    while True:
        try:
            user_input = input("\n👤 You: ").strip()
            
            if user_input.lower() in ['exit', 'quit', 'bye', 'goodbye']:
                print("\n👋 Thanks for using TripSage!")
                break
            
            if not user_input:
                continue
            
            print("\n⏳ Processing...")
            result = await orchestrator.process_message(user_id, user_input, session_id)
            session_id = result["session_id"]
            
            agent_used = result['agent_used']
            handoff_context = result['state'].get('handoff_context', {})
            confidence = handoff_context.get('routing_confidence')
            
            print(f"\n🤖 TripSage ({agent_used}", end="")
            if confidence:
                print(f", confidence: {confidence:.2f}", end="")
            print("):")
            print(result['response'])
            
        except KeyboardInterrupt:
            print("\n\n👋 Thanks for using TripSage!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            logger.exception("Error in interactive demo")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

async def main():
    """Main entry point"""
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        await interactive_demo()
    else:
        await demo_conversation()
        print("\n💡 Run with --interactive for interactive mode:")
        print("   python tripsage_demo.py --interactive")


if __name__ == "__main__":
    asyncio.run(main())