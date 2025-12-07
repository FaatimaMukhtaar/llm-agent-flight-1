# flight_assistant_chain.py

from __future__ import annotations

import os
from datetime import datetime
from typing import List

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable

# ✅ Gemini backend
from langchain_google_genai import ChatGoogleGenerativeAI

from tools_flight import (
    fetch_user_flight_information,
    search_flights,
    update_ticket_to_new_flight,
    cancel_ticket,
)

from primary_assistant_tools import WorkerCompleteOrEscalate

# -----------------------------
# LLM: Google Gemini
# -----------------------------
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=float(os.getenv("GEMINI_TEMPERATURE", "0.1")),
    # Important so system prompts are handled correctly in agent-style flows
    convert_system_message_to_human=True,
)

# -----------------------------
# Prompt
# -----------------------------
flight_assistant_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You handle flight booking updates. Confirm changes with the traveler, "
                "show any fees, and only update after explicit permission.\n"
                "If a search returns no results, broaden time windows or nearby airports (politely confirm first).\n"
                "If the request is outside your tools, pass control back.\n"
                "A booking/change isn’t complete until the relevant tool succeeds.\n\n"
                "Current user flight info:\n<UserInfo>\n{user_info}\n</UserInfo>\n"
                "Current time: {time}.\n\n"
                "Rules:\n"
                "1) If none of your tools apply, call WorkerCompleteOrEscalate to hand off.\n"
                "2) When you believe the task is finished, call WorkerCompleteOrEscalate (do not keep chatting).\n"
                "3) If you lack details, ask for the missing info.\n"
                "4) When calling a tool, call exactly one tool per turn.\n"
                "5) Don’t mention internal agent names; just act as the assistant."
            ),
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
).partial(time=datetime.now().isoformat())

# -----------------------------
# Tools
# -----------------------------
flight_assistant_safe_tools = [search_flights, fetch_user_flight_information]
flight_assistant_sensitive_tools = [update_ticket_to_new_flight, cancel_ticket]
flight_assistant_tools = flight_assistant_safe_tools + flight_assistant_sensitive_tools

# -----------------------------
# Chain
# -----------------------------
flight_assistant_chain: Runnable = flight_assistant_prompt | llm.bind_tools(
    flight_assistant_tools + [WorkerCompleteOrEscalate]
)

# (Optional) names if other modules reference them
flight_assistant_safe_tools_names = [t.name for t in flight_assistant_safe_tools]
flight_assistant_sensitive_tools_names = [t.name for t in flight_assistant_sensitive_tools]
