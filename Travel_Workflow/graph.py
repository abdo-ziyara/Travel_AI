
import logging
from typing import Any, Dict, Optional
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from .service_registry import ServiceRegistry
from .tool_registry import ToolRegistry
from .config import get_default_config
from .logging_utils import get_logger
from .state import TravelPlanningState
from .routing import RouterNode
from .nodes.memory_update import MemoryUpdateNode
from .nodes.error_recovery import ErrorRecoveryNode
from .agents.flight import FlightAgentNode
from .agents.accommodation import AccommodationAgentNode
from .agents.budget import BudgetAgentNode
from .agents.destination_research import DestinationResearchAgentNode
from .agents.itinerary import ItineraryAgentNode
from .agents.transport import TransportAgentNode
from .agents.payment import PaymentAgentNode
from .utils import create_initial_state
from .memory import get_memory_bridge
from .handoff import get_handoff_coordinator, HandoffTrigger
from .checkpoint import get_checkpoint_manager
from .tools import flight_search, accommodation_search, destination_research, transport_search, process_payment

logger = get_logger(__name__)

class TripSageOrchestrator:
    def __init__(
        self,
        light: bool = False,
        service_registry: Optional[ServiceRegistry] = None,
        checkpointer: Optional[Any] = None,
        config: Optional[Any] = None,
    ):
        self.light = light
        self.service_registry = service_registry or ServiceRegistry()
        self.config = config or get_default_config()
        self.checkpointer = checkpointer or MemorySaver()
        self.memory_bridge = get_memory_bridge()
        self.handoff_coordinator = get_handoff_coordinator()
        self.graph = self._build_graph()
        self.compiled_graph = None
        self._initialized = False

        tool_registry = ToolRegistry()
        self.service_registry.register("tool_registry", tool_registry)
        if not self.light:
            tool_registry.register_tool("flight_search", flight_search)
            tool_registry.register_tool("accommodation_search", accommodation_search)
            tool_registry.register_tool("destination_research", destination_research)
            tool_registry.register_tool("transport_search", transport_search)
            tool_registry.register_tool("process_payment", process_payment)

    async def initialize(self) -> None:
        if self._initialized:
            return

        if self.checkpointer is None or isinstance(self.checkpointer, MemorySaver):
            try:
                checkpoint_manager = get_checkpoint_manager()
                self.checkpointer = await checkpoint_manager.get_async_checkpointer()
                logger.info("Initialized PostgreSQL checkpointer")
            except Exception as e:
                logger.warning(
                    f"Failed to initialize PostgreSQL checkpointer, using MemorySaver: {e}"
                )
                self.checkpointer = MemorySaver()

        self.compiled_graph = self.graph.compile(checkpointer=self.checkpointer)
        self._initialized = True
        logger.info("TripSage LangGraph orchestrator initialized successfully")

    # def _build_graph(self) -> StateGraph:
    #     logger.info("Building LangGraph orchestration graph")
    #     graph = StateGraph(TravelPlanningState)

    #     router_node = RouterNode(self.service_registry)
    #     graph.add_node("router", router_node)

    #     agent_classes = [
    #         FlightAgentNode,
    #         AccommodationAgentNode,
    #         BudgetAgentNode,
    #         DestinationResearchAgentNode,
    #         ItineraryAgentNode,
    #         TransportAgentNode,
    #         PaymentAgentNode,
    #     ]

    #     if self.light:
    #         for agent_class in agent_classes:
    #             agent_name = agent_class.__name__.lower().replace("node", "")
    #             graph.add_node(agent_name, self._create_stub_node(agent_name))
    #     else:
    #         for agent_class in agent_classes:
    #             agent_node = agent_class(self.service_registry)
    #             graph.add_node(agent_node.name, agent_node)

    #     graph.add_node("general_agent", self._create_general_agent())

    #     memory_update_node = MemoryUpdateNode(self.service_registry)
    #     error_recovery_node = ErrorRecoveryNode(self.service_registry)
    #     graph.add_node("memory_update", memory_update_node)
    #     graph.add_node("error_recovery", error_recovery_node)

    #     graph.set_entry_point("router")

    #     graph.add_conditional_edges(
    #         "router",
    #         self._route_to_agent,
    #         {
    #             "flight_agent": "flight_agent",
    #             "accommodation_agent": "accommodation_agent",
    #             "budget_agent": "budget_agent",
    #             "itinerary_agent": "itinerary_agent",
    #             "destination_research_agent": "destination_research_agent",
    #             "transport_agent": "transport_agent",
    #             "payment_agent": "payment_agent",
    #             "general_agent": "general_agent",
    #             "error_recovery": "error_recovery",
    #             "end": END,
    #         },
    #     )

    #     for agent in [
    #         "flight_agent",
    #         "accommodation_agent",
    #         "budget_agent",
    #         "itinerary_agent",
    #         "destination_research_agent",
    #         "transport_agent",
    #         "payment_agent",
    #         "general_agent",
    #     ]:
    #         graph.add_conditional_edges(
    #             agent,
    #             self._determine_next_step,
    #             {
    #                 "continue": "router",
    #                 "memory": "memory_update",
    #                 "error": "error_recovery",
    #                 "end": END,
    #             },
    #         )

    #     graph.add_edge("memory_update", "router")
    #     graph.add_conditional_edges(
    #         "error_recovery", self._handle_recovery, {"retry": "router", "end": END}
    #     )

    #     logger.info("Graph construction completed")
    #     return graph
    
    def _build_graph(self) -> StateGraph:
        logger.info("Building LangGraph orchestration graph")
        graph = StateGraph(TravelPlanningState)

        # Register nodes
        router_node = RouterNode(self.service_registry)
        graph.add_node("router", router_node)

        agent_classes = [
            FlightAgentNode,
            AccommodationAgentNode,
            BudgetAgentNode,
            DestinationResearchAgentNode,
            ItineraryAgentNode,
            TransportAgentNode,
            PaymentAgentNode,
        ]

        # Register agent nodes
        registered_agents = []
        for agent_class in agent_classes:
            agent_node = agent_class(self.service_registry)
            graph.add_node(agent_node.name, agent_node)
            registered_agents.append(agent_node.name)

        graph.add_node("general_agent", self._create_general_agent())

        memory_update_node = MemoryUpdateNode(self.service_registry)
        error_recovery_node = ErrorRecoveryNode(self.service_registry)
        graph.add_node("memory_update", memory_update_node)
        graph.add_node("error_recovery", error_recovery_node)

        graph.set_entry_point("router")

        # Validate agent nodes for edges
        valid_agents = [
            "flight_agent",
            "accommodation_agent",
            "budget_agent",
            "itinerary_agent",
            "destination_research_agent",
            "transport_agent",
            "payment_agent",
            "general_agent",
        ]
        for agent in valid_agents:
            if agent not in registered_agents and agent != "general_agent":
                logger.error(f"Agent node {agent} not registered in graph")
                raise ValueError(f"Agent node {agent} not registered in graph")

        # Add conditional edges from router
        graph.add_conditional_edges(
            "router",
            self._route_to_agent,
            {
                "flight_agent": "flight_agent",
                "accommodation_agent": "accommodation_agent",
                "budget_agent": "budget_agent",
                "itinerary_agent": "itinerary_agent",
                "destination_research_agent": "destination_research_agent",
                "transport_agent": "transport_agent",
                "payment_agent": "payment_agent",
                "general_agent": "general_agent",
                "error_recovery": "error_recovery",
                "end": END,
            },
        )

        # Add conditional edges for each agent
        for agent in valid_agents:
            graph.add_conditional_edges(
                agent,
                self._determine_next_step,
                {
                    "continue": "router",
                    "memory": "memory_update",
                    "error": "error_recovery",
                    "end": END,
                },
            )

        graph.add_edge("memory_update", "router")
        graph.add_conditional_edges(
            "error_recovery", self._handle_recovery, {"retry": "router", "end": END}
        )

        logger.info("Graph construction completed")
        return graph
    
    def _route_to_agent(self, state: TravelPlanningState) -> str:
        current_agent = state.get("current_agent")
        mapping = {
            "travel_agent": "general_agent",
            "destination_agent": "destination_research_agent",
        }
        if current_agent in mapping:
            current_agent = mapping[current_agent]

        valid_agents = [
            "flight_agent",
            "accommodation_agent",
            "budget_agent",
            "itinerary_agent",
            "destination_research_agent",
            "transport_agent",
            "payment_agent",
            "general_agent",
        ]

        if current_agent in valid_agents:
            return current_agent

        error_info = state.get("error_info", {})
        error_count = error_info.get("error_count", 0)
        if error_count > 2:
            return "error_recovery"
        return "general_agent"

    def _determine_next_step(self, state: TravelPlanningState) -> str:
        error_info = state.get("error_info", {})
        if error_info.get("error_count", 0) > 0:
            return "error"

        current_agent = state.get("current_agent", "general_agent")
        handoff_result = self.handoff_coordinator.determine_next_agent(
            current_agent, state, HandoffTrigger.TASK_COMPLETION
        )

        if handoff_result:
            next_agent, handoff_context = handoff_result
            state["current_agent"] = next_agent
            state["handoff_context"] = handoff_context.model_dump()
            return "continue"

        if (
            state.get("user_preferences")
            or state.get("destination_info")
            or state.get("booking_progress")
        ):
            return "memory"

        last_message = state["messages"][-1] if state["messages"] else {}
        if last_message.get("role") == "assistant":
            keywords = ["escalation", "human support", "technical difficulties"]
            if any(
                keyword in last_message.get("content", "").lower()
                for keyword in keywords
            ):
                return "end"

            content = last_message.get("content", "")
            question_phrases = [
                "Would you like",
                "Do you want",
                "What would you prefer",
            ]
            if any(phrase in content for phrase in question_phrases):
                return "end"

            return "end"

        return "continue"

    def _handle_recovery(self, state: TravelPlanningState) -> str:
        error_info = state.get("error_info", {})
        error_count = error_info.get("error_count", 0)
        retry_threshold = 3
        if error_count < retry_threshold:
            return "retry"
        return "end"

    def _create_stub_node(self, node_name: str):
        async def stub_node(state: TravelPlanningState) -> TravelPlanningState:
            logger.info(f"Executing stub node: {node_name}")
            response_message = {
                "role": "assistant",
                "content": (
                    f"I'm {node_name} and I'm ready to help with your travel planning! "
                    f"(This is a Phase 1 implementation - full functionality coming in Phase 2)"
                ),
                "agent": node_name,
            }
            state["messages"].append(response_message)
            return state
        return stub_node

    def _create_general_agent(self):
        async def general_agent(state: TravelPlanningState) -> TravelPlanningState:
            logger.info("Executing general agent")
            response_message = {
                "role": "assistant",
                "content": (
                    "I'm here to help with your travel planning! "
                    "I can assist you with:\n\n"
                    "🛫 Flight searches and bookings\n"
                    "🏨 Hotel and accommodation searches\n"
                    "💰 Budget planning and optimization\n"
                    "🗺️ Destination research and recommendations\n"
                    "📅 Itinerary planning and scheduling\n"
                    "🚗 Ground transportation options\n"
                    "💳 Payment processing\n\n"
                    "What would you like to help you with today? Just let me know your "
                    "destination, travel dates, or any specific travel needs!"
                ),
                "agent": "general_agent",
            }
            state["messages"].append(response_message)
            state["current_agent"] = "general_agent"
            return state
        return general_agent

    async def process_message(
        self, user_id: str, message: str, session_id: Optional[str] = None
    ) -> Dict[str, Any]:
        try:
            await self.initialize()
            if not session_id:
                initial_state = create_initial_state(user_id, message)
                session_id = initial_state["session_id"]
            else:
                initial_state = create_initial_state(user_id, message, session_id)

            try:
                initial_state = await self.memory_bridge.hydrate_state(initial_state)
                logger.debug(f"Hydrated state with user context for user {user_id}")
            except Exception as e:
                logger.warning(f"Failed to hydrate state from memory: {e}")

            config = {"configurable": {"thread_id": session_id}}
            result = await self.compiled_graph.ainvoke(initial_state, config=config)

            try:
                insights = await self.memory_bridge.extract_and_persist_insights(result)
                logger.debug(f"Persisted conversation insights: {insights}")
            except Exception as e:
                logger.warning(f"Failed to persist insights to memory: {e}")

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
            return {
                "response": (
                    "I apologize, but I encountered an error processing your request. "
                    "Please try again."
                ),
                "session_id": session_id,
                "error": str(e),
            }

    async def get_session_state(self, session_id: str) -> Optional[Dict[str, Any]]:
        try:
            config = {"configurable": {"thread_id": session_id}}
            state = self.compiled_graph.get_state(config)
            return state.values if state else None
        except Exception as e:
            logger.error(f"Error retrieving session state: {str(e)}")
            return None

# File: flights.json
[
    {
        "origin": "NYC",
        "destination": "LAX",
        "departure": "2025-10-01",
        "price": 300,
        "airline": "Delta"
    },
    {
        "origin": "NYC",
        "destination": "SFO",
        "departure": "2025-10-02",
        "price": 350,
        "airline": "United"
    }
]

