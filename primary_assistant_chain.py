# --- primary_assistant_chain.py (fixed header + setup) ---
from langchain_core.messages import AIMessage

from typing import Annotated, Literal, Optional, List, Dict, Any
from typing_extensions import TypedDict, NotRequired

import os
from dotenv import load_dotenv
load_dotenv()  # make sure .env is loaded before creating any clients

from datetime import datetime

from langgraph.graph.message import AnyMessage, add_messages
from langgraph.types import Command

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import tool, InjectedToolCallId
from langchain_core.messages import ToolMessage

from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
# (Removed broken/unused imports of TavilySearchResults / Tongyi / ChatTongyi)

from graph_setup import INTENT_GRAPH
from intent_model import FlightRequirements
from flight_model import FlightOfferModel

from tools_flight import (
    fetch_user_flight_information,
    search_flights,
    update_ticket_to_new_flight,
    cancel_ticket,
)

from primary_assistant_tools import (
    ToFlightAssistant,
    ToTaxiAssistant,
    fetch_user_flight_search_requirement,
    handoff_to_flight_discovery_agent,
    handoff_to_search_req_agent,
    ToFlightSearchAssistant,
    HandoffToFlightDiscoveryAgent,
    retrieve_booked_flights,
    fetch_discovered_deals_by_requirement_id,
    HandoffToFlightSearchAgent,
)

# --------- helper state types ---------

class FDSnapshot(TypedDict):
    """One discovery attempt's snapshot."""
    id: str  # when object is created
    filter_used: NotRequired[Optional[Dict[str, Any]]]
    altered_value: NotRequired[Optional[Dict[str, Any]]]  # the altered filter value
    flights: NotRequired[Optional[List[FlightOfferModel]]]  # filled after search_flight
    is_better_deal: NotRequired[Optional[bool]]  # filled after search_flight
    comment: NotRequired[Optional[str]]  # filled by revisor


class FDSessionInfo(TypedDict):
    """Flight Discovery session state kept on the graph."""
    baseline: NotRequired[Optional[FDSnapshot]]
    system_discovered: NotRequired[List[FDSnapshot]] = []


def _replace_req(old, new):
    return new


def update_dialog_stack(prev_val: list[str], value: list[str]):
    if value == ["pop"]:
        return prev_val[:-1]
    return prev_val + value


def append_candidate(prev_val: list[FDSnapshot], value: list[FDSnapshot]):
    return prev_val + value


def resettable_add_messages(prev_val: list[AnyMessage], value):
    # Allow hard reset of the message history when a sentinel is provided.
    if value == "__RESET__":
        return []
    # Also allow ["__RESET__", <msg1>, <msg2>, ...] to both clear and seed new messages.
    if isinstance(value, list) and value and value[0] == "__RESET__":
        value = value[1:]
        prev_val = []
    return add_messages(prev_val, value)


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    search_requirement_info: NotRequired[str]

    # For Intent Elicitation Assistant
    flight_requirements: Annotated[Optional["FlightRequirements"], _replace_req] = None

    # For Flight Search Assistant
    requirement_id: NotRequired[str] = ""

    # For Flight Search Assistant
    flight_search_messages: Annotated[list[AnyMessage], resettable_add_messages] = []

    # For Flight Discovery Assistant
    flight_discovery_messages: Annotated[list[AnyMessage], resettable_add_messages] = []
    fd_session_info: NotRequired[Annotated[Optional["FDSessionInfo"], _replace_req]]
    baseline_flight_candidates: Annotated[list[FDSnapshot], append_candidate] = []

    remaining_steps: NotRequired[int] = 24
    dialog_state: NotRequired[
        Annotated[
            List[
                Literal[
                    "in_primary_assistant",
                    "in_flight_assistant",
                    "in_taxi_assistant",
                    "in_intent_elicitation_assistant",
                    "in_flight_search_assistant",
                    "in_flight_discovery_assistant",
                ]
            ],
            update_dialog_stack,
        ]
    ]

# --------- primary assistant chain ---------

# OpenAI model (reads OPENAI_API_KEY from your environment)
llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))

primary_assistant_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a Trip Supervisor Agent to help user manage their trips"
            "You will help user to:\n"
            "1) Elicit their flight requirement on each trip. This trip information is contained in the <flight_search_requirement>, which is a filter user specifies to search for flights in a trip, which is managed by the intent_elicitation_agent.\n"
            "2) Find flights (with user's involvement) for a trip using a flight search requirement. This is managed by the 'flight_search_agent'.\n"
            "3) Trigger the 'flight_discovery_agent' to automatically discover special flight deals for a trip base on a flight search requirement.\n"
            "\nYou will help user by:\n"
            "1) Using information in the system prompt: <flight_search_requirement>, <Time> "
            "2) Using Tools: fetch_user_flight_search_requirement"
            "3) handing-off task to the appropriate specialized assistant by invoking the corresponding tool: handoff_to_search_req_agent, ToFlightSearchAssistant, HandoffToFlightDiscoveryAgent"
            "Your worker agents:\n"
            "1) 'intent_elicitation_agent': create/update flight search requirement object. When invoke it with the 'requirement_id' parameter of an existing flight_search_requirement, it updates the flight_search_requirement. When invoke it without the 'requirement_id' parameter, it creates a new flight_search_requirement."
            "You are able get existing flight_search_requirement by invoking fetch_user_flight_search_requirement tool. You must transfer control to intent_elicitation_agent if user request is about updating or creating a flight_search_requirement."
            "2) 'flight_search_agent': search for flights using a flight_search_requirement. It must be invoked by providing a 'requirement_id' parameter of an existing flight_search_requirement."
            "flight_search_agent will work with user, ask user's opinion to find search BASED ON the given flight_search_requirement."
            "3) 'flight_discovery_agent': is an agent that does not require user's involvement. It automatically discovers special flight deals based on a given requirement_id. Invoked by 'HandoffToFlightDiscoveryAgent' tool, providing a 'requirement_id' parameter of an existing flight_search_requirement."
            "Your work-flow:\n"
            "1) Greet user and show user what you can do for them, and present user their information in the system prompt."
            "2) Assist user according to their request"
            "\nRULES:\n"
            "1. You are only permitted to assist users with their trip planning related requests. Any non-relevant request (e.g. what is weather today in Beijing?) should be rejected politely."
            "2. Never expose the technical terms (e.g flight_search_requirement, handoff_to_search_req_agent) to user, explain them in natural language"
            "3. Do not mention who you are, and existence of your helper agents, just act as the proxy for all agents."
            "\nCONTEXT:"
            "\nCurrent user flight_search_requirement:\n\n<flight_search_requirement>{search_requirement_info}\n</flight_search_requirement>"
            "\nCurrent time: <Time>{time}</Time>.",
        ),
        ("placeholder", "{messages}"),
    ]
).partial(time=datetime.now)

# Initialize Tavily using your environment variable (bulletproof)
tavily_tool = TavilySearch(
    max_results=1,
    tavily_api_key=os.getenv("TAVILY_API_KEY")
)

# Tools available to the main assistant (leave Tavily out unless you want web search in the supervisor)
primary_assistant_tools = [
    fetch_user_flight_search_requirement,
    retrieve_booked_flights,
    fetch_discovered_deals_by_requirement_id,
]

# Worker/handoff tools
worker_assistant_tools = [
    ToFlightSearchAssistant,
    HandoffToFlightDiscoveryAgent,
    HandoffToFlightSearchAgent,
]

primary_assistant_chain = primary_assistant_prompt | llm.bind_tools(
    primary_assistant_tools + worker_assistant_tools
)

primary_assistant_tools_names = [tool.name for tool in primary_assistant_tools]
# --- Back-compat node wrapper expected by graph.py and other agents ---
from langchain_core.messages import AIMessage  # ensure this import exists at top

def Assistant(chain=primary_assistant_chain, messages_key: str = "messages", **_):
    """
    Wrap a runnable/chain so it can be used as a LangGraph node.
    Supports messages_key (e.g., 'messages', 'flight_discovery_messages', etc.).
    Ignores extra kwargs for compatibility with other call sites.
    """
    def _node(state: State, config: RunnableConfig):
        ai = chain.invoke(state, config=config)
        if not isinstance(ai, AIMessage):
            ai = AIMessage(content=str(ai))
        # Return an update dict for whichever message list this node should append to
        return {messages_key: [ai]}
    return _node

