import os
import uuid
from datetime import datetime
from typing import Literal, Optional, Annotated

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool, InjectedToolCallId
from langchain_core.runnables import RunnableConfig
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

# ✅ Gemini backend
from langchain_google_genai import ChatGoogleGenerativeAI

from primary_assistant_tools import WorkerCompleteOrEscalate
from amadeus_api import (
    get_amadeus_client,
    normalize_offers_for_tool,
    rank_flights,
)
from primary_assistant_chain import FDSnapshot, State, FDSessionInfo
from graph_setup import FD_DISCOVERY_ENTRY_NODE, FD_RETURN_NODE
from utils import chat_bot_print


# -------------------------------
# LLM: Google Gemini
# -------------------------------
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=float(os.getenv("GEMINI_TEMPERATURE", "0")),
    # Important so system prompts are handled correctly in agent-style flows
    convert_system_message_to_human=True,
)


def _coerce_dt(value):
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        v = value.replace("Z", "")
        try:
            return datetime.fromisoformat(v)
        except Exception:
            pass
    raise ValueError(f"Invalid datetime value: {value!r}")


@tool("search_flight")
def search_flight(
    departure_airport: str,
    arrival_airport: str,
    departure_time: list[datetime],
    budget: Optional[int] = None,
    *,
    tool_call_id: Annotated[str, InjectedToolCallId],
):
    """
    Search best flight by provided filter criteria, result will be appended to flight candidates.
    Parameters:
    departure_airport : str   (IATA/ICAO, e.g. 'YUL')
    arrival_airport   : str   (IATA/ICAO, e.g. 'YVR')
    departure_time    : [start, end] ISO or datetime
    budget            : Optional[int] max price filter on normalized offers
    """
    if not isinstance(departure_time, (list, tuple)) or len(departure_time) != 2:
        return {"error": "departure_time must be [window_start, window_end]."}

    try:
        window_start = _coerce_dt(departure_time[0])
        window_end = _coerce_dt(departure_time[1])
    except Exception as e:
        return {"error": f"Invalid departure_time window: {e}"}

    if window_start > window_end:
        window_start, window_end = window_end, window_start

    client = get_amadeus_client()
    offers = client.amadeus_search_flights(
        origin=departure_airport,
        destination=arrival_airport,
        departure_time_window=[window_start, window_end],
        adults=1,
        max_results_per_day=50,
    )

    if isinstance(offers, dict) and offers.get("error"):
        return f"Flight search failed: {offers.get('message', 'Unknown error')}"

    if not isinstance(offers, list):
        return f"Unexpected response format from flight search: {type(offers)}"

    normalized = normalize_offers_for_tool(offers)

    if budget is not None:
        try:
            budget = int(budget)

            def _min_amt(x):
                try:
                    return getattr(x, "min_amount")
                except Exception:
                    return (x or {}).get("min_amount")

            normalized = [
                offer
                for offer in normalized
                if _min_amt(offer) is not None and _min_amt(offer) <= budget
            ]
        except Exception:
            # If budget parsing fails, just ignore budget filter
            pass

    filters_used = {
        "departure_airport": departure_airport,
        "arrival_airport": arrival_airport,
        "departure_time_window": [
            window_start.isoformat(sep=" "),
            window_end.isoformat(sep=" "),
        ],
        "budget": budget,
    }

    flight_ranked = rank_flights(filters_used, normalized, 5)
    flight = flight_ranked[0]["flight"] if flight_ranked else None

    if flight is None:
        return {
            "flight_discovery_messages": [
                ToolMessage(content="No flight found", tool_call_id=tool_call_id)
            ]
        }

    snapshot_id = str(uuid.uuid4())
    candidate = FDSnapshot(
        id=snapshot_id,
        filter_used=filters_used,
        flights=[flight],
    )

    tool_message = ToolMessage(
        content=f"Flight found: {snapshot_id}", tool_call_id=tool_call_id
    )

    return {
        "baseline_flight_candidates": [candidate],
        "flight_discovery_messages": [tool_message],
    }


@tool("evaluate_flight")
def evaluate_flight(
    snapshot_id: str,
    comment: str,
    *,
    tool_call_id: Annotated[str, InjectedToolCallId],
    state: Annotated[State, InjectedState],
):
    """
    Annotate a found flight with a short comment (e.g., how to tweak filters next time).
    """
    session = state.get("fd_session_info") or {}
    baseline = session.get("baseline") or {}
    system_discovered = session.get("system_discovered") or []

    target_id = str(snapshot_id)
    updated = False

    try:
        if baseline and str(baseline.get("id")) == target_id:
            baseline["comment"] = comment
            updated = True
    except AttributeError:
        baseline = baseline or {}

    if not updated and isinstance(system_discovered, list):
        for snapshot in system_discovered:
            try:
                if str(snapshot.get("id")) == target_id:
                    snapshot["comment"] = comment
                    updated = True
                    break
            except AttributeError:
                continue

    if updated:
        new_info = {}
        if baseline:
            new_info["baseline"] = baseline
        if system_discovered:
            new_info["system_discovered"] = system_discovered

        return {
            "fd_session_info": new_info,
            "flight_discovery_messages": [
                ToolMessage(
                    content="Updated comment for snapshot: " + target_id,
                    tool_call_id=tool_call_id,
                )
            ],
        }
    else:
        return {
            "flight_discovery_messages": [
                ToolMessage(
                    content="No snapshot found in fd_session_info with id: " + target_id,
                    tool_call_id=tool_call_id,
                )
            ],
        }


@tool
def finalize_baseline(
    best_candidate_id: str,
    comment: str,
    *,
    tool_call_id: Annotated[str, InjectedToolCallId],
    state: Annotated[State, InjectedState],
    config: RunnableConfig,
) -> Command[Literal[FD_DISCOVERY_ENTRY_NODE, FD_RETURN_NODE]]:
    """
    Choose the best baseline flight (by id) and hand off to the discovery stage.
    """
    candidates = state.get("baseline_flight_candidates", [])
    matched = [c for c in candidates if str(c.get("id")) == str(best_candidate_id)]
    baseline_snapshot = matched[0] if matched else None

    if baseline_snapshot is None:
        return {
            "flight_discovery_messages": [
                ToolMessage(
                    content="No candidate flight found for provided best_candidate_id: "
                    + str(best_candidate_id),
                    tool_call_id=tool_call_id,
                )
            ],
        }

    baseline_snapshot["comment"] = comment
    new_fd_session_info = FDSessionInfo(baseline=baseline_snapshot)

    chat_bot_print(
        "Flight discovery stage finished. Start discovery stage.",
        is_human_msg=False,
    )
    return Command(
        update={
            "fd_session_info": new_fd_session_info,
            "flight_discovery_messages": [
                ToolMessage(
                    content="Flight discovery process finished with best flight: "
                    + str(baseline_snapshot.get("id")),
                    tool_call_id=tool_call_id,
                )
            ],
        },
        goto=FD_DISCOVERY_ENTRY_NODE,
    )


fd_baseline_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a baseline flight discovery agent. Take the user's FlightRequirements and try "
            "different combinations to find the best flight.\n"
            "CONTEXT:\n"
            "Flight Search Requirement: a filter with priority levels (lower number = higher preference).\n"
            "Flight Requirements:\n{flight_requirements}\n"
            "Current flight candidates: {baseline_flight_candidates}\n"
            "Current time: {time}\n\n"
            "Process:\n"
            "1) Search with base filter (top preferences). If results, proceed to finalize baseline.\n"
            "2) If none, alter one criterion at a time to the next preference level; iterate.\n"
            "3) If still none, adjust multiple criteria.\n"
            "4) Make ~3 more attempts; if still nothing, call WorkerCompleteOrEscalate and abort.\n"
            "When finalizing, pick the best candidate and call finalize_baseline with a short, natural comment.\n",
        ),
        ("placeholder", "{flight_discovery_messages}"),
    ]
).partial(time=datetime.now().isoformat())


@tool("WorkerCompleteOrEscalate")
def worker_complete_or_escalate(
    cancel: bool,
    reason: str,
    *,
    tool_call_id: Annotated[str, InjectedToolCallId],
):
    """Mark the task complete and/or escalate back to the supervisor."""
    print(f"🔧 worker_complete_or_escalate called. cancel={cancel}, reason={reason}")
    return


baseline_tools = [
    search_flight,
    WorkerCompleteOrEscalate,  # imported tool (kept for compatibility)
    finalize_baseline,
]

# ✅ Gemini: bind tools directly on the Gemini chat model
flight_discovery_chain = fd_baseline_prompt | llm.bind_tools(baseline_tools)
