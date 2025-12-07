import uuid
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel

from langchain_core.messages import HumanMessage
from flight_search_agent import flight_search_graph  # uses your existing graph

app = FastAPI(title="Flight Search API")


class FlightSearchRequest(BaseModel):
    origin: str
    destination: str
    departure_date: str  # "YYYY-MM-DD"
    adults: int = 1
    cabin: str = "ECONOMY"  # ECONOMY, PREMIUM_ECONOMY, BUSINESS, FIRST


class FlightSearchResponse(BaseModel):
    query: str
    answer: str


def run_flight_search(query: str) -> str:
    """
    Helper that calls the existing flight_search_graph once
    and returns the last AI message content.
    """
    # Fresh thread per request
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"passenger_id": "api-user", "thread_id": thread_id}}

    # Minimal state for the graph: just like your CLI demo
    state = {
        "messages": [HumanMessage(content=query)],
        "requirement_id": None,
        "flight_requirements": None,
    }

    result = flight_search_graph.invoke(state, config)

    messages = result.get("messages", [])
    if not messages:
        return "No response from flight search agent."

    # Last message should be the AI's answer
    last_msg = messages[-1]
    try:
        return last_msg.content
    except AttributeError:
        return str(last_msg)


@app.post("/search-flights", response_model=FlightSearchResponse)
def search_flights(req: FlightSearchRequest):
    # Build the same structured text you used in the CLI:
    # from:YUL to:YVR depart:2025-12-25 adults:1 cabin:ECONOMY
    query = (
        f"from:{req.origin} "
        f"to:{req.destination} "
        f"depart:{req.departure_date} "
        f"adults:{req.adults} "
        f"cabin:{req.cabin}"
    )

    answer = run_flight_search(query)
    return FlightSearchResponse(query=query, answer=answer)


@app.get("/")
def root():
    return {"status": "ok", "message": "Flight Search API is running"}
