# primary_assistant_chain.py (Supervisor Definition)
from __future__ import annotations

from typing import Annotated, Literal, Optional, List, Dict, Any
from typing_extensions import TypedDict, NotRequired

import os
from dotenv import load_dotenv

# Ensure environment is loaded for LLM keys
load_dotenv() 

from datetime import datetime

from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.graph.message import AnyMessage, add_messages

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch

# Placeholder imports for types and tools (kept for compatibility)
from graph_setup import INTENT_GRAPH
from intent_model import FlightRequirements 
from flight_model import FlightOfferModel 
from tools_flight import fetch_user_flight_information, search_flights, update_ticket_to_new_flight, cancel_ticket
from primary_assistant_tools import (
    ToFlightAssistant, ToTaxiAssistant, fetch_user_flight_search_requirement,
    handoff_to_flight_discovery_agent, handoff_to_search_req_agent,
    ToFlightSearchAssistant, HandoffToFlightDiscoveryAgent, retrieve_booked_flights,
    fetch_discovered_deals_by_requirement_id, HandoffToFlightSearchAgent,
)

# ====================== TYPES & HELPERS ======================
def _replace_req(old, new): return new
def update_dialog_stack(prev_val: list[str], value: list[str]):
    if value == ["pop"]: return prev_val[:-1]
    return prev_val + value
def append_candidate(prev_val: list[FDSnapshot], value: list[FDSnapshot]): return prev_val + value
def resettable_add_messages(prev_val: list[AnyMessage], value):
    if value == "__RESET__": return []
    if isinstance(value, list) and value and value[0] == "__RESET__":
        value = value[1:]
        prev_val = []
    return add_messages(prev_val, value)

class FDSnapshot(TypedDict):
    id: str
    filter_used: NotRequired[Optional[Dict[str, Any]]]
    altered_value: NotRequired[Optional[Dict[str, Any]]]
    flights: NotRequired[Optional[List["FlightOfferModel"]]]
    is_better_deal: NotRequired[Optional[bool]]
    comment: NotRequired[Optional[str]]

class FDSessionInfo(TypedDict):
    baseline: NotRequired[Optional[FDSnapshot]]
    system_discovered: NotRequired[List[FDSnapshot]]

class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    search_requirement_info: NotRequired[str]
    flight_requirements: Annotated[Optional["FlightRequirements"], _replace_req]
    requirement_id: NotRequired[str]
    flight_search_messages: Annotated[list[AnyMessage], resettable_add_messages]
    flight_discovery_messages: Annotated[list[AnyMessage], resettable_add_messages]
    fd_session_info: NotRequired[Annotated[Optional["FDSessionInfo"], _replace_req]]
    baseline_flight_candidates: Annotated[List[FDSnapshot], append_candidate]
    remaining_steps: NotRequired[int]
    dialog_state: NotRequired[
        Annotated[
            List[
                Literal[
                    "in_primary_assistant", "in_flight_assistant", "in_taxi_assistant",
                    "in_intent_elicitation_assistant", "in_flight_search_assistant",
                    "in_flight_discovery_assistant",
                ]
            ],
            update_dialog_stack,
        ]
    ]

# ====================== LLM CONFIG (Gemini) ======================
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0"))
GEMINI_MAX_TOKENS = int(os.getenv("GEMINI_MAX_TOKENS", "256"))

llm = ChatGoogleGenerativeAI(
    model=GEMINI_MODEL,
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=GEMINI_TEMPERATURE,
    max_output_tokens=GEMINI_MAX_TOKENS,
    convert_system_message_to_human=True,
)

print(f"[LLM] provider=Google Gemini model={GEMINI_MODEL}")

# ====================== PROMPT & CHAIN ======================
primary_assistant_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a Trip Supervisor that helps with flight planning.\n"
     "Core tasks: 1) Create/update the trip's flight search requirement (intent elicitation assistant).\n"
     "2) Search for flights (flight search assistant). 3) Optionally discover special deals automatically.\n"
     "\nOperational rules (very important):\n"
     "• If the user message already contains origin (IATA), destination (IATA), and a valid depart date (YYYY-MM-DD), assume defaults and proceed to flight search WITHOUT confirmation.\n"
     "• If no requirement_id exists yet, first call `handoff_to_search_req_agent` with the extracted fields to create one, then call `ToFlightSearchAssistant` using that requirement_id.\n"
     "• Only ask a single, concise follow-up if a REQUIRED field is missing; otherwise act.\n"
     "\nContext:\n<flight_search_requirement>{search_requirement_info}</flight_search_requirement>\n"
     f"Current time: <Time>{datetime.now().isoformat()}</Time>\n"),
    ("placeholder", "{messages}"),
])

primary_assistant_tools = [
    fetch_user_flight_search_requirement, retrieve_booked_flights,
    fetch_discovered_deals_by_requirement_id, handoff_to_search_req_agent,
]
worker_assistant_tools = [
    ToFlightSearchAssistant, HandoffToFlightDiscoveryAgent, HandoffToFlightSearchAgent,
]

def _tool_name(t) -> str:
    if hasattr(t, "name"): return getattr(t, "name")
    if hasattr(t, "__name__"): return getattr(t, "__name__")
    if isinstance(t, dict) and "name" in t: return t["name"]
    return str(t)

_all_tools = primary_assistant_tools + worker_assistant_tools
primary_assistant_chain = primary_assistant_prompt | llm.bind_tools(_all_tools)
primary_assistant_tools_names = [_tool_name(t) for t in primary_assistant_tools]

# NODE WRAPPER FUNCTION
def _assistant_impl(chain, messages_key: str, state, config: RunnableConfig):
    ai = chain.invoke(state, config=config)
    if not isinstance(ai, AIMessage):
        ai = AIMessage(content=str(ai))
    return {messages_key: [ai]}

def Assistant(chain=primary_assistant_chain, messages_key: str = "messages", **_):
    return RunnableLambda(lambda state, config: _assistant_impl(chain, messages_key, state, config))