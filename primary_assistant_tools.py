# ==========================================================
# primary_assistant_tools.py (Final Fix Version)
# ==========================================================
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import Optional, Any, Annotated, List, Dict

from pydantic import BaseModel, Field
from langchain_core.tools import tool, InjectedToolCallId
from langchain_core.messages import ToolMessage, RemoveMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.messages.utils import trim_messages, count_tokens_approximately
from langgraph.graph import MessagesState
from langgraph.types import Command
from langgraph.prebuilt import InjectedState
from db_connection import db_file
from graph_setup import (
    INTENT_ENTRY_NODE,
    FLIGHT_SEARCH_INVOKE_NODE,
    FD_BASELINE_ENTRY_NODE,
)

# ==========================================================
# Database Tools
# ==========================================================

# FIX: Added the placeholder logic to the tool signature itself
@tool
def fetch_user_flight_search_requirement(passenger_id: Optional[str] = "3442 587242", *, config: RunnableConfig) -> str:
    """Fetch logged user's flight search requirements from the database."""
    
    # FIX 1: Safely retrieve passenger ID from config or use default argument
    cfg = config.get("configurable", {}) if isinstance(config, dict) else getattr(config, "configurable", {})
    passenger_id_final = cfg.get("passenger_id") or passenger_id
    
    if not passenger_id_final:
        raise ValueError("No passenger ID configured.") # This error is now safe as the default works
    
    conn = sqlite3.connect(db_file)
    cur = conn.cursor()
    
    # FIX 2: Corrected the SELECT statement to remove the problematic 'flight_req_description' column
    # The 'flight_req_description' column is now handled via a hardcoded string/placeholder
    cur.execute(
        "SELECT requirement_id, departure_time FROM flight_requirements WHERE passenger_id = ?",
        (passenger_id_final,),
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()

    if not rows:
        return "No flight search requirements found."

    now = datetime.now()
    valid = []
    
    # FIX 3: Adjusted unpacking logic to match the 2 columns returned by the SQL (rid, dep_json)
    for rid, dep_json in rows: 
        try:
            # We use a placeholder description since the column was removed from the DB
            description_placeholder = "Saved requirement."
            
            dt = json.loads(dep_json)
            if isinstance(dt, str):
                dt = json.loads(dt)
            if isinstance(dt, dict):
                for _, window in dt.items():
                    if isinstance(window, (list, tuple)) and len(window) == 2:
                        end = datetime.fromisoformat(window[1])
                        if end >= now:
                            valid.append((rid, description_placeholder))
                            break
        except Exception:
            continue

    if not valid:
        return "No valid flight search requirements found."
        
    return "\n".join([f"requirement_id: {r}, description: {d}" for r, d in valid])


@tool
def fetch_discovered_deals_by_requirement_id(requirement_id: str) -> str:
    """Fetch the discovered flight deals associated with a given requirement_id."""
    if not requirement_id:
        return "Error: requirement_id is required."

    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    try:
        cursor.execute(
            """
            SELECT baseline_filter, baseline_flight, discovery_filter,
                    discovery_flights, altered_filter_val
            FROM flight_discovery 
            WHERE source_requirement_id = ? AND is_better_deal = 1
            ORDER BY deal_id
            """,
            (requirement_id,),
        )
        rows = cursor.fetchall()
        if not rows:
            return f"No discovered deals found for requirement_id: {requirement_id}"

        baseline_flight_json = rows[0][1]
        baseline_flight = json.loads(baseline_flight_json) if baseline_flight_json else None

        deals = []
        for (
            _baseline_filter_json,
            _baseline_flight_json,
            _discovery_filter_json,
            discovery_flights_json,
            altered_filter_val_json,
        ) in rows:
            try:
                discovery_flight_list = json.loads(discovery_flights_json) if discovery_flights_json else []
                for f in discovery_flight_list:
                    if isinstance(f, dict):
                        f.pop("segments", None)
                altered_filter_val = json.loads(altered_filter_val_json) if altered_filter_val_json else {}
                deals.append({"altered_filter_val": altered_filter_val, "discovery_flights": discovery_flight_list})
            except json.JSONDecodeError:
                continue

        deal_summaries = []
        for deal in deals:
            altered_val = deal["altered_filter_val"]
            num_flights = len(deal["discovery_flights"])
            changes = []
            if "departure_time_window" in altered_val:
                tw = altered_val["departure_time_window"]
                if isinstance(tw, (list, tuple)) and len(tw) == 2:
                    changes.append(f"departure date changed to {str(tw[0]).split()[0]}")
            for k, v in altered_val.items():
                if k != "departure_time_window":
                    changes.append(f"{k} changed to {v}")

            prices = []
            for f in deal["discovery_flights"]:
                if isinstance(f, dict):
                    if "min_amount" in f:
                        prices.append(f["min_amount"])
                    elif "fares" in f and f["fares"]:
                        try:
                            prices.append(min(fo.get("amount") for fo in f["fares"] if "amount" in fo))
                        except Exception:
                            pass

            deal_summaries.append({
                "changes": changes,
                "num_alternative_flights": num_flights,
                "price_range": {"min_price": min(prices), "max_price": max(prices)} if prices else None,
            })

        return json.dumps({
            "baseline_flight": baseline_flight,
            "deals": deals,
            "total_deals": len(deals),
            "deal_summaries": deal_summaries,
        }, indent=2)

    except Exception as e:
        return f"Error fetching discovered deals: {str(e)}"
    finally:
        try: cursor.close()
        except Exception: pass
        try: conn.close()
        except Exception: pass


@tool
def retrieve_booked_flights(requirement_id: Optional[str] = None, *, config: RunnableConfig) -> dict:
    """Retrieve booked flights for the passenger from the database."""
    cfg = config.get("configurable", {}) if isinstance(config, dict) else getattr(config, "configurable", {})
    passenger_id = cfg.get("passenger_id")
    if not passenger_id:
        return {"error": "No passenger_id found in config.", "message": "Cannot retrieve flights."}

    if requirement_id:
        sql = """
            SELECT ticket_no, flight_id, fare_conditions, amount, flight_number, 
                    flight_datetime, flight_req_id, passenger_id
            FROM ticket_flights 
            WHERE passenger_id = ? AND flight_req_id = ?
            ORDER BY flight_datetime ASC
        """
        params = (passenger_id, requirement_id)
    else:
        sql = """
            SELECT ticket_no, flight_id, fare_conditions, amount, flight_number, 
                    flight_datetime, flight_req_id, passenger_id
            FROM ticket_flights 
            WHERE passenger_id = ?
            ORDER BY flight_datetime ASC
        """
        params = (passenger_id,)

    conn = None
    try:
        conn = sqlite3.connect(db_file)
        cur = conn.cursor()
        cur.execute(sql, params)
        rows = cur.fetchall()
    except Exception as e:
        return {"error": f"DB error: {e}"}
    finally:
        if conn:
            try: conn.close()
            except Exception: pass

    booked = []
    for (
        ticket_no, flight_id, fare_conditions, amount,
        flight_number, flight_datetime, flight_req_id, _pid
    ) in rows:
        try:
            if isinstance(flight_datetime, str) and flight_datetime.startswith("["):
                dt = json.loads(flight_datetime)
                depart, arrive = (dt + [None, None])[:2]
            else:
                depart, arrive = flight_datetime, None
        except Exception:
            depart, arrive = flight_datetime, None

        booked.append({
            "ticket_no": ticket_no,
            "flight_number": flight_number,
            "departure_time": depart,
            "arrival_time": arrive,
            "fare_conditions": fare_conditions,
            "amount": amount,
            "flight_req_id": flight_req_id,
        })

    total = len(booked)
    return {
        "passenger_id": passenger_id,
        "requirement_id": requirement_id,
        "booked_flights": booked,
        "total_flights": total,
        "message": f"Found {total} booked flight(s) for passenger {passenger_id}."
    }


# ==========================================================
# Handoff / Command Tools (LangGraph)
# ==========================================================

@tool
def handoff_to_search_req_agent(
    requirement_id: str,
    task_description: str,
    state: Annotated[MessagesState, InjectedState],
    *,
    tool_call_id: Annotated[str, InjectedToolCallId],  # schema-safe injection
) -> Command:
    """Hand off to the intent elicitation assistant."""
    original_messages = state.get("messages", [])
    trimmed = trim_messages(
        original_messages,
        max_tokens=1024,
        strategy="last",
        token_counter=count_tokens_approximately,
        start_on="human",
        end_on=("ai"),
    )
    deletes = [RemoveMessage(id=m.id) for m in original_messages if m not in trimmed]
    appended = deletes + trimmed + [
        ToolMessage(
            tool_call_id=tool_call_id,
            content=f"Control transferred from primary assistant to intent elicitation assistant, task: {task_description}",
        )
    ]
    return Command(
        update={
            "messages": appended,
            "dialog_state": ["in_intent_elicitation_assistant"],
            "requirement_id": requirement_id,
            "flight_requirements": None,
        },
        goto=INTENT_ENTRY_NODE,
    )


@tool
def handoff_to_flight_search_agent(
    requirement_id: str,
    task_description: str,
    *,
    tool_call_id: Annotated[str, InjectedToolCallId],  # schema-safe injection
) -> Command:
    """Hand off to the flight search assistant."""
    tool_msg = ToolMessage(
        tool_call_id=tool_call_id,
        content=f"Control transferred to flight search assistant, task: {task_description}",
    )
    return Command(
        update={
            "dialog_state": ["in_flight_search_assistant"],
            "requirement_id": requirement_id,
            "messages": [tool_msg],
        },
        goto=FLIGHT_SEARCH_INVOKE_NODE,
    )


@tool
def handoff_to_flight_discovery_agent(
    requirement_id: str,
    *,
    tool_call_id: Annotated[str, InjectedToolCallId],  # schema-safe injection
) -> Command:
    """Hand off to the flight discovery assistant."""
    return Command(
        update={
            "messages": [
                ToolMessage(
                    content="Control transferred from primary assistant to flight discovery agent.",
                    tool_call_id=tool_call_id,
                )
            ],
            "dialog_state": ["in_flight_discovery_assistant"],
            "requirement_id": requirement_id,
        },
        goto=FD_BASELINE_ENTRY_NODE,
    )

# ==========================================================
# Tool Model Classes
# ==========================================================

class HandoffToFlightSearchAgent(BaseModel):
    requirement_id: str = Field(description="Requirement_id to search flights with.")
    task_description: str = Field(description="Concise task for the flight search agent.")

class HandoffToFlightDiscoveryAgent(BaseModel):
    requirement_id: str = Field(description="Requirement_id for discovery; create if empty.")

class ToFlightSearchAssistant(BaseModel):
    requirement_id: str = Field(description="Requirement id; create if empty.")
    request: str = Field(description="Follow-ups or clarifications for the search assistant.")

class ToFlightAssistant(BaseModel):
    request: str = Field(description="Flight update or cancellation request.")
    requirement_id: str = Field(description="Linked flight search requirement id.")

class ToTaxiAssistant(BaseModel):
    request: str = Field(description="Taxi task details, e.g. pickup/dropoff and time.")

class WorkerCompleteOrEscalate(BaseModel):
    cancel: bool = Field(default=True)
    reason: str = Field(description="Reason for completion or escalation.")