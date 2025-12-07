from __future__ import annotations

import os
import json
import uuid
from operator import itemgetter
from typing import Optional, Literal, Annotated
from datetime import datetime

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool, InjectedToolCallId
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

# ✅ Gemini backend
from langchain_google_genai import ChatGoogleGenerativeAI

# ---- Local imports from your project
from fd_baseline_chain import _coerce_dt  # reuse the datetime parsing helper
from primary_assistant_chain import FDSnapshot, State, FDSessionInfo
from amadeus_api import (
    get_amadeus_client,
    normalize_offers_for_tool,
    rank_flights,
)
from graph_setup import FD_DISCOVERY_ENTRY_NODE, FD_RETURN_NODE
from utils import chat_bot_print

# ---------------------------
# LLM: Google Gemini
# ---------------------------
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=float(os.getenv("GEMINI_TEMPERATURE", "0")),
    # Important for agent-style behavior (system → human)
    convert_system_message_to_human=True,
)

# ---------------------------
# Helpers to make snapshots JSON-safe for the prompt
# ---------------------------
def _to_jsonable(value):
    """Recursively convert objects (e.g., Pydantic models, datetimes) to JSON-serializable types."""
    try:
        if hasattr(value, "model_dump"):
            return value.model_dump(mode="json")  # Pydantic v2
    except Exception:
        pass

    if isinstance(value, datetime):
        try:
            return value.isoformat(sep=" ")
        except Exception:
            return str(value)

    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(v) for v in list(value)]

    return value


def extract_baseline_flight_snapshot(state: State) -> str:
    session_info = state.get("fd_session_info") or {}
    baseline = session_info.get("baseline") or {}
    if baseline:
        safe_baseline = _to_jsonable(baseline)
        return json.dumps(safe_baseline, indent=2)
    else:
        return "Error. no baseline snapshot found"


def extract_current_flight_snapshot(state: State) -> str:
    session_info = state.get("fd_session_info") or {}
    system_discovered = session_info.get("system_discovered") or []
    if len(system_discovered) > 0:
        safe_snapshot = _to_jsonable(system_discovered[-1])
        return json.dumps(safe_snapshot, indent=2)
    else:
        return "Error. No current_flight_snapshot found, empty system_discovered list"


fd_prompt_inputs = {
    "flight_discovery_messages": itemgetter("flight_discovery_messages"),
    "baseline_flight_snapshot": RunnableLambda(extract_baseline_flight_snapshot),
    "current_flight_snapshot": RunnableLambda(extract_current_flight_snapshot),
}

# ---------------------------
# Prompt
# ---------------------------
fd_discovery_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a flight Recommendation agent. Your job: take the user's baseline filter and propose "
            "new system-recommended criteria to find cheaper flights.\n"
            "You will iterate: (1) propose and search ('update_filter_and_search_flight'), "
            "(2) reflect ('evaluate_flight'). Do not notify the user; keep working until told to stop.\n\n"
            "CONTEXT:\n"
            "- snapshot: one attempt (filter_used, flights, comment, is_better_deal).\n"
            "- 'baseline_flight_snapshot' is the benchmark; beat its price.\n"
            "- 'current_flight_snapshot' is the latest attempt.\n"
            "Current time: {time}\n\n"
            "<baseline_flight_snapshot>{baseline_flight_snapshot}</baseline_flight_snapshot>\n"
            "<current_flight_snapshot>{current_flight_snapshot}</current_flight_snapshot>\n\n"
            "Process:\n"
            "Step 1: Propose filter and call 'update_filter_and_search_flight'. Use prior attempts' insights.\n"
            "Step 2: Review and call 'evaluate_flight' with concise guidance.\n"
            "Repeat Steps 1–2.\n\n"
            "Rules:\n"
            "- Aim for cheaper than baseline.\n"
            "- Be persistent; expand bounds if empty results.\n"
            "- Try a direction ~3 times before switching; after 2 cheaper wins in a direction, try a new angle.\n"
            "- Start small; broaden if needed.\n"
            "- Use natural language; do not expose internal jargon.\n"
            "- For airport changes, call 'discover_nearest_airports_for_city' to verify IATA codes.",
        ),
        ("placeholder", "{flight_discovery_messages}"),
    ]
).partial(time=datetime.now().isoformat())

# ---------------------------
# Tools
# ---------------------------
@tool
def update_filter_and_search_flight(
    departure_airport: str,
    arrival_airport: str,
    departure_time: list[datetime],
    budget: Optional[int] = None,
    why_this_filter: str = "",
    *,
    tool_call_id: Annotated[str, InjectedToolCallId],
    state: Annotated[State, InjectedState],
):
    """
    Step 1: update the filter_used in current_flight_snapshot, and search for flights with the new filter criteria.

    Parameters:
      departure_airport : str  IATA/ICAO code, e.g. 'YUL'
      arrival_airport   : str  IATA/ICAO code, e.g. 'YVR'
      departure_time    : [start, end] (datetime or ISO strings)
      budget            : Optional[int] max price
      why_this_filter   : str  short reason for proposing this filter
    """
    chat_bot_print(f"Attempt:\n {why_this_filter}", is_human_msg=False)

    session_info = state.get("fd_session_info") or {}
    system_discovered = session_info.get("system_discovered") or []
    if not system_discovered:
        # Ensure at least a current snapshot stub
        system_discovered.append({"id": str(uuid.uuid4())})
        session_info["system_discovered"] = system_discovered
    cur_snapshot = system_discovered[-1]

    try:
        window_start = _coerce_dt(departure_time[0])
        window_end = _coerce_dt(departure_time[1])
    except Exception as e:
        return {"error": f"Invalid departure_time window: {e}"}
    if window_start > window_end:
        window_start, window_end = window_end, window_start

    new_filter = {
        "departure_airport": departure_airport,
        "arrival_airport": arrival_airport,
        "departure_time_window": [
            window_start.isoformat(sep=" "),
            window_end.isoformat(sep=" "),
        ],
        "budget": budget,
    }
    cur_snapshot["filter_used"] = new_filter

    client = get_amadeus_client()
    offers = client.amadeus_search_flights(
        origin=departure_airport,
        destination=arrival_airport,
        departure_time_window=[window_start, window_end],
        adults=1,
        max_results_per_day=50,
    )

    normalized = normalize_offers_for_tool(offers)

    if budget is not None:
        try:
            budget = int(budget)
            normalized = [
                offer
                for offer in normalized
                if getattr(offer, "min_amount", None) is not None
                and getattr(offer, "min_amount", None) <= budget
            ]
        except Exception:
            # ignore budget filter error, keep all normalized offers
            pass

    flight_ranked = rank_flights(new_filter, normalized, 5)
    flights_found = [f["flight"] for f in flight_ranked]
    num_flights_found = len(flights_found)

    baseline_snapshot = session_info.get("baseline") or {}
    baseline_flight = (baseline_snapshot.get("flights") or [None])[0]
    baseline_price = getattr(baseline_flight, "min_amount", None) if baseline_flight else None

    better_flights = [
        f
        for f in flights_found
        if getattr(f, "min_amount", None) is not None
        and (baseline_price is None or f.min_amount < baseline_price)
    ]

    if better_flights:
        cur_snapshot["flights"] = better_flights
        cur_snapshot["is_better_deal"] = True
        tool_message = ToolMessage(
            content=f"{len(better_flights)} flights found that are better than baseline. filter: {new_filter}",
            tool_call_id=tool_call_id,
        )
        return Command(
            update={
                "fd_session_info": session_info,
                "flight_discovery_messages": [tool_message],
            }
        )
    else:
        cur_snapshot["flights"] = flights_found
        cur_snapshot["is_better_deal"] = False
        tool_message = ToolMessage(
            content=f"{num_flights_found} flights found; 0 cheaper than baseline. filter: {new_filter}",
            tool_call_id=tool_call_id,
        )
        return Command(
            update={
                "fd_session_info": session_info,
                "flight_discovery_messages": [tool_message],
            }
        )


@tool
def discover_nearest_airports_for_city(
    city_keyword: str,
    *,
    tool_call_id: Annotated[str, InjectedToolCallId],
):
    """
    Given a city/airport keyword, return:
      1) the most relevant airport,
      2) the top 5 nearest airports around it.
    """
    client = get_amadeus_client()
    airports = client.airport_search(keyword=city_keyword, limit=50)
    if not airports:
        return Command(
            update={
                "flight_discovery_messages": [
                    ToolMessage(
                        content=f"No airports found for: {city_keyword}",
                        tool_call_id=tool_call_id,
                    )
                ]
            }
        )

    def _score(a):
        s = a.get("travelers_score")
        return -int(s) if isinstance(s, (int, float)) else 0

    city_airports = sorted(airports, key=_score)
    base_airport = city_airports[0]

    base_lat = base_airport.get("latitude")
    base_lon = base_airport.get("longitude")
    if base_lat is None or base_lon is None:
        return Command(
            update={
                "flight_discovery_messages": [
                    ToolMessage(
                        content=f"Benchmark airport lacks coordinates: {base_airport}",
                        tool_call_id=tool_call_id,
                    )
                ]
            }
        )

    nearest = client.nearest_airport_search(
        latitude=float(base_lat),
        longitude=float(base_lon),
        limit=5,
        radius_km=150,
    )
    nearest_sorted = sorted(nearest, key=_score)
    nearest_sorted = [
        a for a in nearest_sorted if a.get("iata_code") != base_airport.get("iata_code")
    ]

    payload = {
        "city_keyword": city_keyword,
        "airport_found": base_airport,
        "airports_nearby": nearest_sorted,
    }
    return Command(
        update={
            "flight_discovery_messages": [
                ToolMessage(content=json.dumps(payload), tool_call_id=tool_call_id)
            ]
        }
    )


@tool
def evaluate_flight(
    snapshot_id: str,
    comment: str,
    *,
    tool_call_id: Annotated[str, InjectedToolCallId],
    state: Annotated[State, InjectedState],
    config: RunnableConfig,
):
    """
    Step 2: Evaluate the current_flight_snapshot with a concise comment guiding the next attempt.
    """
    chat_bot_print(f"Reflection: {comment}", is_human_msg=False)

    session_info = state.get("fd_session_info") or {}
    system_discovered = session_info.get("system_discovered") or []
    if not system_discovered:
        return Command(
            update={
                "flight_discovery_messages": [
                    ToolMessage(
                        content="Error: No current snapshot to evaluate.",
                        tool_call_id=tool_call_id,
                    )
                ]
            }
        )

    cur_snapshot = system_discovered[-1]
    if cur_snapshot.get("flights") is not None and cur_snapshot.get("filter_used") is not None:
        cur_snapshot["comment"] = comment
        return Command(
            update={
                "fd_session_info": session_info,
                "flight_discovery_messages": [
                    ToolMessage(
                        content=f"Comment updated for snapshot: {cur_snapshot.get('id', 'unknown')}",
                        tool_call_id=tool_call_id,
                    )
                ],
            }
        )
    else:
        return Command(
            update={
                "flight_discovery_messages": [
                    ToolMessage(
                        content="Error: No flights or filter_used in current snapshot. Re-run update_filter_and_search_flight.",
                        tool_call_id=tool_call_id,
                    )
                ],
            }
        )


# ---------------------------
# Chain
# ---------------------------
fd_discovery_tools = [
    update_filter_and_search_flight,
    discover_nearest_airports_for_city,
    evaluate_flight,
]

# ✅ Gemini: bind tools directly on the Gemini chat model
fd_discovery_chain = fd_prompt_inputs | fd_discovery_prompt | llm.bind_tools(fd_discovery_tools)
