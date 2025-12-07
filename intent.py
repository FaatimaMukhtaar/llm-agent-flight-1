# intent.py
from __future__ import annotations

from typing import Optional, List
from typing_extensions import Annotated, TypedDict, NotRequired
import os
import uuid
import json
import sqlite3
from datetime import datetime

from langchain_core.messages import AnyMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent

# ✅ Gemini backend
from langchain_google_genai import ChatGoogleGenerativeAI

from intent_model import FlightRequirements
from db_connection import db_file
from intent_tools import IntentElicitCompleteOrEscalate
from graph_setup import INTENT_ENTRY_NODE, INTENT_AGENT
from primary_assistant_chain import State
from intent_tools import (
    add_departure_airport_priority,
    add_arrival_airport_priority,
    add_departure_time_priority,
    add_budget_priority,
    update_departure_airport_priority,
    update_arrival_airport_priority,
    update_departure_time_priority,
    update_budget_priority,
    remove_requirement_priority,
    sync_flight_requirements_to_db,
    discover_nearest_airports_for_city,
)

checkpointer = InMemorySaver()

# -------------------------
# 1) Prompts
# -------------------------
req_creation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful flight search assistant, working with your supervisor 'Primary Assistant'. "
            "You are tasked to elicit a user's requirements for a flight ticket by filling an empty FlightRequirements "
            "object, which will be used to filter and search flights for the user.\n"
            "Each search criterion has values labeled with priority levels (priority_1, priority_2, ...). "
            "Smaller number = higher priority. Fill all priority_1 (most preferred) values first, then lower priorities.\n"
            "Process:\n"
            "1) Guide user to fill all most-preferred (priority_1) fields.\n"
            "2) Ask follow-ups to fill missing fields; finish all priority_1 before moving to lower priorities.\n"
            "3) Ask about less-preferred needs (priority_2+) with examples like: "
            "'Are you flexible leaving 1 day after PRIORITY_1_DEPARTURE_TIME? It may find more options.'\n"
            "4) When complete, read back requirements and ask user to confirm using the keyword 'confirm'.\n\n"
            "Rules:\n"
            "- Call 'IntentElicitCompleteOrEscalate' ONLY after saving to DB (via sync_flight_requirements_to_db) or if the user abandons the task.\n"
            "- <FlightRequirements> is the single source of truth; do not invent values.\n"
            "- Only assist with fields defined in FlightRequirements; politely refuse unrelated topics.\n"
            "- Update FlightRequirements via the tools as soon as the user gives new info; do not waste the user's time.\n"
            "- Proactively confirm airports and IATA/ICAO codes if the user gives only city names.\n"
            "- When you create/update any field, respond with a concise summary of the up-to-date requirements.\n"
            "- Don’t say 'priority_1/2' out loud; use 'most preferred', etc.\n\n"
            "Current FlightRequirements:\n{flight_requirements}\n"
            "Current time: {time}\n"
        ),
        ("placeholder", "{messages}"),
    ]
).partial(time=datetime.now().isoformat())

req_update_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful flight search assistant, working with your supervisor 'Primary Assistant'. "
            "You are tasked to elicit a user's requirements by updating a FlightRequirements object.\n"
            "Smaller priority number = higher preference. Read current requirements, ask what to change, update via tools, "
            "then read back and ask the user to confirm using 'confirm'.\n\n"
            "Rules:\n"
            "- Call 'IntentElicitCompleteOrEscalate' ONLY after saving to DB (sync_flight_requirements_to_db) or if the request is out of scope.\n"
            "- <FlightRequirements> is the only source of truth. Do not invent values.\n"
            "- Only ask/update fields that exist in FlightRequirements.\n"
            "- After any update, summarize the up-to-date requirements.\n"
            "- Avoid saying 'priority_1/2' explicitly; say 'most preferred', etc.\n\n"
            "Current FlightRequirements:\n<FlightRequirements>\n{flight_requirements}\n</FlightRequirements>\n"
            "Current time: {time}\n"
        ),
        ("placeholder", "{messages}"),
    ]
).partial(time=datetime.now().isoformat())

# -------------------------
# 2) DB loader (schema-tolerant)
# -------------------------
def load_flight_requirements_from_db(requirement_id: str) -> Optional[FlightRequirements]:
    """
    Works with both new columns (departure_airport, arrival_airport, departure_time, budget)
    and older ones (departure_city, arrival_city, date, max_budget). Safely parses JSON/ISO.
    """
    conn = sqlite3.connect(db_file)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("PRAGMA table_info(flight_requirements)")
    existing_cols = {row["name"] for row in cur.fetchall()}

    candidates = {
        "departure_airport": ["departure_airport", "from_airport", "origin_airport", "departure_city", "origin", "from_city"],
        "arrival_airport":   ["arrival_airport", "to_airport", "destination_airport", "arrival_city", "destination", "to_city"],
        "departure_time":    ["departure_time", "date", "departure_date", "flight_date", "travel_date"],
        "budget":            ["budget", "max_budget", "price_cap"],
    }

    select_map = {}
    for logical, prefs in candidates.items():
        for col in prefs:
            if col in existing_cols:
                select_map[logical] = col
                break

    req_id_col = "requirement_id" if "requirement_id" in existing_cols else ("id" if "id" in existing_cols else None)
    if not req_id_col or not select_map:
        conn.close()
        return None

    select_clause = ", ".join(f"{col} AS {logical}" for logical, col in select_map.items())
    sql = f"SELECT {select_clause} FROM flight_requirements WHERE {req_id_col} = ? LIMIT 1"
    cur.execute(sql, (requirement_id,))
    row = cur.fetchone()
    cur.close()
    conn.close()

    if not row:
        return None

    # IMPORTANT: sqlite3.Row has no .get(); convert to dict
    row = dict(row)

    def _maybe_json(val):
        if val is None:
            return None
        if isinstance(val, (dict, list)):
            return val
        try:
            return json.loads(val)
        except Exception:
            return val

    dep_air = _maybe_json(row.get("departure_airport"))
    arr_air = _maybe_json(row.get("arrival_airport"))
    if isinstance(dep_air, str):
        dep_air = {"priority_1": [dep_air]}
    if isinstance(arr_air, str):
        arr_air = {"priority_1": [arr_air]}

    dep_time_obj = _maybe_json(row.get("departure_time"))

    def _parse_iso(s):
        try:
            return datetime.fromisoformat(s)
        except Exception:
            return None

    departure_time = None
    if isinstance(dep_time_obj, dict):
        coerced = {}
        for k, v in dep_time_obj.items():
            if isinstance(v, (list, tuple)) and len(v) == 2:
                start = v[0] if isinstance(v[0], datetime) else _parse_iso(str(v[0]))
                end = v[1] if isinstance(v[1], datetime) else _parse_iso(str(v[1]))
                if start and end:
                    coerced[k] = [start, end]
        departure_time = coerced or None
    elif isinstance(dep_time_obj, str):
        d = _parse_iso(dep_time_obj) or _parse_iso(dep_time_obj + "T00:00:00")
        if d:
            start = datetime(d.year, d.month, d.day, 0, 0, 0)
            end = datetime(d.year, d.month, d.day, 23, 59, 59)
            departure_time = {"priority_1": [start, end]}

    budget_obj = _maybe_json(row.get("budget"))
    budget = None
    if isinstance(budget_obj, dict):
        budget = budget_obj
    elif isinstance(budget_obj, (int, float, str)):
        try:
            num = float(budget_obj)
            budget = {"priority_1": num}
        except Exception:
            budget = None

    kwargs = {}
    if dep_air is not None:
        kwargs["departure_airport"] = dep_air
    if arr_air is not None:
        kwargs["arrival_airport"] = arr_air
    if departure_time is not None:
        kwargs["departure_time"] = departure_time
    if budget is not None:
        kwargs["budget"] = budget

    return FlightRequirements(**kwargs) if kwargs else FlightRequirements()

# -------------------------
# 3) Entry node & runtime prompt
# -------------------------
def intent_entry_node(state: State, config: RunnableConfig):
    """Fetch or init FlightRequirements for this thread."""
    requirement_id = state.get("requirement_id", "")
    flight_requirements = state.get("flight_requirements", None)

    if not requirement_id:
        if flight_requirements is None:
            return {"flight_requirements": FlightRequirements()}
        return
    else:
        if flight_requirements is None:
            req_obj = load_flight_requirements_from_db(requirement_id)
            return {"flight_requirements": req_obj}
        return

def runtime_prompt(state: State, config: RunnableConfig) -> list[AnyMessage]:
    requirement_id = state.get("requirement_id", "")
    base = req_creation_prompt if not requirement_id else req_update_prompt
    return base.format_messages(
        flight_requirements=state.get("flight_requirements"),
        messages=state["messages"],
        time=datetime.now().isoformat(),
    )

# -------------------------
# 4) Tools & agent
# -------------------------
tools = [
    add_departure_airport_priority,
    add_arrival_airport_priority,
    add_departure_time_priority,
    add_budget_priority,
    update_departure_airport_priority,
    update_arrival_airport_priority,
    update_departure_time_priority,
    update_budget_priority,
    remove_requirement_priority,
    sync_flight_requirements_to_db,
    IntentElicitCompleteOrEscalate,
    discover_nearest_airports_for_city,
]

# ✅ Gemini LLM for intent eliciation
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=float(os.getenv("GEMINI_TEMPERATURE", "0")),
    convert_system_message_to_human=True,
)

intent_elicitation_agent = create_react_agent(
    model=llm,
    tools=tools,
    prompt=runtime_prompt,
    state_schema=State,
)

# -------------------------
# 5) Register
# -------------------------
def register_intent_graph(builder: StateGraph):
    builder.add_node(INTENT_ENTRY_NODE, intent_entry_node)
    builder.add_node(INTENT_AGENT, intent_elicitation_agent)
    builder.add_edge(INTENT_ENTRY_NODE, INTENT_AGENT)
    builder.add_edge(INTENT_AGENT, END)

# -------------------------
# 6) Local test
# -------------------------
if __name__ == "__main__":
    graph_builder = StateGraph(State)
    graph_builder.add_node(INTENT_ENTRY_NODE, intent_entry_node)
    graph_builder.add_edge(START, INTENT_ENTRY_NODE)
    graph_builder.add_node(INTENT_AGENT, intent_elicitation_agent)
    graph_builder.add_edge(INTENT_ENTRY_NODE, INTENT_AGENT)
    graph_builder.add_edge(INTENT_AGENT, END)

    intent_graph = graph_builder.compile(checkpointer=checkpointer)

    thread_id = str(uuid.uuid4())
    config = {
        "configurable": {
            "passenger_id": "3442 587242",
            "thread_id": thread_id,
        }
    }

    while True:
        q = input("human input: ")
        if q.strip().lower() == "exit":
            break

        stream = intent_graph.stream(
            {
                "messages": [("user", q)],
                "requirement_id": "",
            },
            config,
            stream_mode=["values"],
        )
        for event in stream:
            event[-1]["messages"][-1].pretty_print()

        cur_state = intent_graph.get_state(config)
        if "flight_requirements" in getattr(cur_state, "values", {}):
            print("\n[DEBUG] Current requirements:", cur_state.values["flight_requirements"].to_json())
