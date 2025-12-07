from __future__ import annotations

import os
import uuid
from typing import Any, Dict, List, Optional
from datetime import datetime

from typing_extensions import TypedDict, NotRequired, Annotated

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import AnyMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig

# ✅ Gemini backend
from langchain_google_genai import ChatGoogleGenerativeAI

from intent_model import FlightRequirements
from intent import load_flight_requirements_from_db
from graph_setup import FLIGHT_SEARCH_ENTRY_NODE, FLIGHT_SEARCH_AGENT
from flight_search_tool import (
    search_flights,
    get_flight_details,
    book_flight,
    flight_search_handoff_tool,
)

# ---------------------------------------------------------------------------
# 0) LLM: Google Gemini
# ---------------------------------------------------------------------------
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=float(os.getenv("GEMINI_TEMPERATURE", "0.1")),
    # Helps Gemini handle system messages correctly in agent flows
    convert_system_message_to_human=True,
)


# ---------------------------------------------------------------------------
# 1) Local State for Flight Search Agent
# ---------------------------------------------------------------------------
class FlightSearchState(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]
    # Optional: may be loaded from DB or be None, but must ALWAYS exist as a key.
    flight_requirements: NotRequired[Optional["FlightRequirements"]]
    requirement_id: NotRequired[Optional[str]]
    handoff: NotRequired[bool]
    handoff_reason: NotRequired[Optional[str]]
    remaining_steps: NotRequired[int]  # default handled by graph/agent if needed


# ---------------------------------------------------------------------------
# 2) DB-fetch entry node
# ---------------------------------------------------------------------------
def flight_search_entry_node(state: FlightSearchState, config: RunnableConfig):
    """
    Load user's FlightRequirements from DB using `requirement_id` in state.

    IMPORTANT: always return a `flight_requirements` key so the ChatPromptTemplate
    has all of its expected variables and doesn't raise KeyError.
    """
    requirement_id: str | None = state.get("requirement_id", None)
    if not requirement_id:
        # No requirement id yet: just make sure the key exists.
        return {"flight_requirements": None}

    req_obj = load_flight_requirements_from_db(requirement_id)
    return {"flight_requirements": req_obj}


# ---------------------------------------------------------------------------
# 3) Prompt
# ---------------------------------------------------------------------------
flight_search_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are the flight search agent. Using the user's FlightRequirements as filter criteria, "
            "find flights that satisfy their needs and help them book a flight.\n"
            "Each search criterion has values labeled with preference levels (smaller number = higher preference).\n\n"
            "Flight Search Process:\n"
            "1) Apply the most-preferred values first.\n"
            "2) If the user isn’t satisfied, ask why, then adjust one criterion to the next preference.\n"
            "3) If still unsatisfied, try combinations likely to meet top preferences.\n\n"
            "Booking Process:\n"
            "1) Once a flight is accepted, call get_flight_details for full info.\n"
            "2) Confirm with the user, then call book_flight to finalize.\n\n"
            "FlightRequirements:\n{flight_requirements}\n"
            "Current time: {time}\n\n"
            "Rules:\n"
            "- Only use criteria from FlightRequirements unless the user explicitly changes them.\n"
            "- When deviating from the top preference, show at least 3 distinct filter options (if available).\n"
            "- Summarize results clearly (route, times, baggage note if present, and price).\n"
            "- Avoid internal terms like 'priority_1'; speak naturally.\n"
            "- Only handle flight tasks; hand off unrelated ones.\n"
            "- To finish or hand off, call `flight_search_handoff_tool` with a short reason.",
        ),
        ("placeholder", "{messages}"),
    ]
).partial(time=datetime.now().isoformat())


# ---------------------------------------------------------------------------
# 4) Tools & Agent
# ---------------------------------------------------------------------------
tools = [search_flights, get_flight_details, book_flight, flight_search_handoff_tool]

flight_search_agent = create_react_agent(
    model=llm,
    tools=tools,
    prompt=flight_search_prompt,
    state_schema=FlightSearchState,
)


# ---------------------------------------------------------------------------
# 5) Graph-registration helper
# ---------------------------------------------------------------------------
def register_flight_search_graph(builder: StateGraph):
    builder.add_node(FLIGHT_SEARCH_ENTRY_NODE, flight_search_entry_node)
    builder.add_node(FLIGHT_SEARCH_AGENT, flight_search_agent)
    builder.add_edge(START, FLIGHT_SEARCH_ENTRY_NODE)
    builder.add_edge(FLIGHT_SEARCH_ENTRY_NODE, FLIGHT_SEARCH_AGENT)
    builder.add_edge(FLIGHT_SEARCH_AGENT, END)


# Precompiled graph (importable)
flight_search_builder = StateGraph(FlightSearchState)
register_flight_search_graph(flight_search_builder)
flight_search_graph = flight_search_builder.compile(checkpointer=InMemorySaver())


# ---------------------------------------------------------------------------
# 6) Demo (optional local run)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    graph_builder = StateGraph(FlightSearchState)
    register_flight_search_graph(graph_builder)
    checkpointer = InMemorySaver()
    demo_graph = graph_builder.compile(checkpointer=checkpointer)

    thread_id = str(uuid.uuid4())
    config = {"configurable": {"passenger_id": "3442 587242", "thread_id": thread_id}}

    # Replace this with a real requirement_id to test the DB-load path,
    # or leave empty to let the agent work off your natural language.
    DEMO_REQUIREMENT_ID = ""

    while True:
        q = input("human input: ")
        if q.lower().strip() == "exit":
            break

        stream = demo_graph.stream(
            {
                "messages": [HumanMessage(content=q)],
                "requirement_id": DEMO_REQUIREMENT_ID,
                # Ensure the key exists even if DB lookup doesn't change it.
                "flight_requirements": None,
            },
            config,
            stream_mode=["values"],
        )
        for event in stream:
            state = event[-1]
            if "messages" in state and state["messages"]:
                state["messages"][-1].pretty_print()
