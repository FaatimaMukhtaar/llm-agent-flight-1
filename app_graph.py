# app_graph.py (Final, Complete, Fixed Orchestrator)
from __future__ import annotations

import json
from typing import Annotated

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph, START
from langgraph.prebuilt import ToolNode, InjectedState
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

# --- Imports from other modules ---
from primary_assistant_chain import (
    Assistant, State, primary_assistant_chain, primary_assistant_tools, primary_assistant_tools_names,
)
from primary_assistant_tools import (
    HandoffToFlightDiscoveryAgent, HandoffToFlightSearchAgent, fetch_user_flight_search_requirement,
    handoff_to_search_req_agent,
)
from flight_discovery_agent import register_fd_baseline_graph
from fd_discovery_graph import register_fd_discovery_graph
from intent import register_intent_graph
from graph_setup import (
    FETCH_USER_INFO_NODE, PRIMARY_ASSISTANT, PRIMARY_ASSISTANT_TOOLS_NODE,
    INTENT_ENTRY_NODE, FLIGHT_SEARCH_INVOKE_NODE, FLIGHT_SEARCH_HANDOFF_NODE,
    FD_BASELINE_ENTRY_NODE,
)
from flight_search_agent import flight_search_graph
from primary_assistant_tools import ToFlightSearchAssistant # Added for clean routing reference


# ---- derive tool names safely ----
FD_DISCOVERY_TOOL_NAME = getattr(HandoffToFlightDiscoveryAgent, "name", "HandoffToFlightDiscoveryAgent")
FLIGHT_SEARCH_HANDOFF_TOOL_NAME = getattr(HandoffToFlightSearchAgent, "name", "HandoffToFlightSearchAgent")
HANDOFF_TO_SEARCH_REQ_TOOL_NAME = getattr(handoff_to_search_req_agent, "name", "handoff_to_search_req_agent")


# ---------- helpers ----------
def _extract_flight_requirements(supervisor_state: dict):
    # Logic to extract requirements from state (kept clean)
    sri = supervisor_state.get("search_requirement_info")
    if isinstance(sri, str):
        try:
            data = json.loads(sri)
            if isinstance(data, dict):
                return data.get("flight_requirements") or data.get("requirements")
        except Exception:
            pass
    return supervisor_state.get("flight_requirements")


def to_runnable(node_like):
    if hasattr(node_like, "invoke"): return node_like
    if callable(node_like): return RunnableLambda(lambda state, config: node_like(state, config))
    return node_like


# ---------- nodes ----------
def fetch_user_info_node(state: State, config: RunnableConfig):
    # This node is safe now.
    configuration = {}
    try:
        configuration = config.get("configurable", {}) if isinstance(config, dict) else config.configurable
    except Exception:
        configuration = {}
    
    passenger_id = configuration.get("passenger_id")
    if not passenger_id:
        passenger_id = "3442 587242" # Default fallback

    tool = fetch_user_flight_search_requirement
    result = None

    if hasattr(tool, "invoke"):
        try:
            result = tool.invoke({}, config=config)
        except Exception:
            result = tool.invoke({})
    else:
        try:
            result = tool(config=config)
        except Exception:
            result = tool()

    if not isinstance(result, str):
        try:
            result = json.dumps(result, indent=2)
        except Exception:
            result = str(result)

    return {"search_requirement_info": result}


# ------ graph builder ------
builder = StateGraph(State)

# ------ primary assistant entry ------
builder.add_node(FETCH_USER_INFO_NODE, to_runnable(fetch_user_info_node))
builder.add_edge(START, FETCH_USER_INFO_NODE)


def decision_after_fetch_user_info(state: State, config: RunnableConfig):
    # Logic to decide where to go after fetching user context
    dialog_state_list = state.get("dialog_state")
    if not dialog_state_list:
        return PRIMARY_ASSISTANT
    dialog_state = dialog_state_list[-1]
    if dialog_state == "in_intent_elicitation_assistant": return INTENT_ENTRY_NODE
    elif dialog_state == "in_flight_search_assistant": return FLIGHT_SEARCH_INVOKE_NODE
    elif dialog_state == "in_flight_discovery_assistant": return FD_BASELINE_ENTRY_NODE
    return PRIMARY_ASSISTANT

builder.add_conditional_edges(
    FETCH_USER_INFO_NODE, decision_after_fetch_user_info,
    {
        PRIMARY_ASSISTANT: PRIMARY_ASSISTANT, INTENT_ENTRY_NODE: INTENT_ENTRY_NODE,
        FLIGHT_SEARCH_INVOKE_NODE: FLIGHT_SEARCH_INVOKE_NODE, FD_BASELINE_ENTRY_NODE: FD_BASELINE_ENTRY_NODE,
    },
)

builder.add_node(PRIMARY_ASSISTANT, Assistant(primary_assistant_chain))

# --- Decision Node for Tool Calls ---
def _get_tool_name_from_call(tool_call) -> str | None:
    # Logic to extract tool name (kept clean)
    if tool_call is None: return None
    if isinstance(tool_call, dict): return tool_call.get("name")
    name = getattr(tool_call, "name", None)
    if name: return name
    additional = getattr(tool_call, "additional_kwargs", None)
    if isinstance(additional, dict): return additional.get("name")
    return None

def decision_after_primary_thought(state: State, config: RunnableConfig):
    # Logic to route tool calls or end turn (kept clean)
    last_msg = state["messages"][-1] if state.get("messages") else None
    tool_calls = None
    if last_msg and hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        tool_calls = last_msg.tool_calls
    elif last_msg and hasattr(last_msg, "additional_kwargs"):
        tc = last_msg.additional_kwargs.get("tool_calls")
        if tc: tool_calls = tc

    if tool_calls:
        tool_call = tool_calls[0] or {}
        tool_name = _get_tool_name_from_call(tool_call)

        # CRITICAL FIX: Explicitly route the Pydantic Tool Model to the handoff node
        if tool_name == ToFlightSearchAssistant.__name__: 
            return FLIGHT_SEARCH_HANDOFF_NODE
            
        # 1. IMMEDIATE EXECUTION (Primary Assistant Tools: e.g., fetching info, booking details)
        if (tool_name in primary_assistant_tools_names) or (tool_name == HANDOFF_TO_SEARCH_REQ_TOOL_NAME):
            return PRIMARY_ASSISTANT_TOOLS_NODE
        
        # 2. SUBGRAPH HANDOFFS (Function Tools)
        if tool_name == FD_DISCOVERY_TOOL_NAME: return FD_BASELINE_ENTRY_NODE
        if tool_name == FLIGHT_SEARCH_HANDOFF_TOOL_NAME: return FLIGHT_SEARCH_HANDOFF_NODE

        return PRIMARY_ASSISTANT # Loop back if tool is unknown

    return END # No tool call -> end this turn

builder.add_conditional_edges(
    PRIMARY_ASSISTANT, decision_after_primary_thought,
    {
        PRIMARY_ASSISTANT_TOOLS_NODE: PRIMARY_ASSISTANT_TOOLS_NODE, END: END,
        FLIGHT_SEARCH_HANDOFF_NODE: FLIGHT_SEARCH_HANDOFF_NODE,
        FD_BASELINE_ENTRY_NODE: FD_BASELINE_ENTRY_NODE, PRIMARY_ASSISTANT: PRIMARY_ASSISTANT,
    },
)

builder.add_node(PRIMARY_ASSISTANT_TOOLS_NODE, ToolNode(primary_assistant_tools))
builder.add_edge(PRIMARY_ASSISTANT_TOOLS_NODE, PRIMARY_ASSISTANT)


def flight_search_handoff_node(state: Annotated[State, InjectedState], config: RunnableConfig = None):
    # Fix already applied: Accepts config
    tool_call = state["messages"][-1].tool_calls[0]
    tool_call_id = tool_call.get("id") if isinstance(tool_call, dict) else getattr(tool_call, "id", None)
    tool_args = tool_call.get("args", {}) if isinstance(tool_call, dict) else (getattr(tool_call, "args", {}) or {})
    
    task_description = tool_args.get("task_description")
    requirement_id = tool_args.get("requirement_id")
    flight_requirements = tool_args.get("flight_requirements")

    updates = {
        "dialog_state": ["in_flight_search_assistant"],
        "requirement_id": requirement_id,
    }
    if isinstance(flight_requirements, dict): updates["flight_requirements"] = flight_requirements

    if tool_call_id:
        tool_msg = ToolMessage(
            tool_call_id=tool_call_id,
            content=(
                "Control transferred from primary assistant to flight search assistant. "
                f"task_description={task_description}"
            ),
        )
        updates["messages"] = [tool_msg]

    return updates


def _find_last_param_message(messages):
    for m in reversed(messages or []):
        if getattr(m, "type", None) == "human":
            text = (m.content or "").lower()
            if ("from:" in text) and ("to:" in text) and ("depart:" in text): return m
    return None


def flight_search_invoke_node(supervisor_state: State, config: RunnableConfig = None):
    # Fix applied: Removed BAD filter. Now it accepts "yes".
    flight_search_messages = supervisor_state.get("flight_search_messages", []).copy()
    messages = supervisor_state.get("messages", [])
    
    last_user_msg = None
    for m in reversed(messages):
        if getattr(m, "type", None) == "human":
            last_user_msg = m
            break
            
    if not last_user_msg: last_user_msg = _find_last_param_message(messages)

    if last_user_msg and (
        not flight_search_messages or flight_search_messages[-1].content != last_user_msg.content
    ):
        flight_search_messages.append(last_user_msg)

    flight_requirements = _extract_flight_requirements(supervisor_state)

    if not last_user_msg and isinstance(flight_requirements, dict):
        origin = flight_requirements.get("origin") or flight_requirements.get("from") or "???"
        dest = flight_requirements.get("destination") or flight_requirements.get("to") or "???"
        depart = (
            flight_requirements.get("departure_date") or flight_requirements.get("depart")
            or "????-??-??"
        )
        adults = flight_requirements.get("adults", 1)
        cabin = (flight_requirements.get("cabin") or "ECONOMY").lower()
        synthesized = HumanMessage(content=f"from:{origin} to:{dest} depart:{depart} adults:{adults} cabin:{cabin}")
        flight_search_messages.append(synthesized)

    worker_input = {
        "messages": flight_search_messages, "requirement_id": supervisor_state.get("requirement_id"),
        "flight_requirements": flight_requirements, "handoff": False, "handoff_reason": None,
        "remaining_steps": 24,
    }

    res = flight_search_graph.invoke(worker_input, config)

    worker_msgs = res.get("messages") or []
    last_ai_msg = None
    for m in reversed(worker_msgs):
        msg_type = getattr(m, "type", None)
        if msg_type == "ai" or isinstance(m, AIMessage):
            last_ai_msg = m
            break

    updates: dict = {"flight_search_messages": worker_msgs}

    if res.get("handoff"):
        reason = res.get("handoff_reason") or "Task completed. Returning control to supervisor."
        handoff_msg = AIMessage(content=f"[Flight Search Agent] Handoff: {reason}")
        updates["messages"] = [handoff_msg]
        updates["dialog_state"] = ["pop"]
        return updates
    else:
        if last_ai_msg is not None:
            updates["messages"] = [AIMessage(content=last_ai_msg.content)]
        return updates


builder.add_node(FLIGHT_SEARCH_HANDOFF_NODE, to_runnable(flight_search_handoff_node))
builder.add_edge(FLIGHT_SEARCH_HANDOFF_NODE, FLIGHT_SEARCH_INVOKE_NODE)
builder.add_node(FLIGHT_SEARCH_INVOKE_NODE, to_runnable(flight_search_invoke_node))
builder.add_edge(FLIGHT_SEARCH_INVOKE_NODE, END)

# Register subgraphs
register_intent_graph(builder)
register_fd_baseline_graph(builder)
register_fd_discovery_graph(builder)


def build_graph(draw_png: bool = False, output_file: str = "graph.png"):
    checkpointer = MemorySaver()
    graph = builder.compile(checkpointer=checkpointer)
    if draw_png:
        try:
            graph.get_graph().draw_mermaid_png(output_file_path=output_file)
        except Exception as exc:
            print(f"graph.py: warning - failed to draw mermaid png: {exc}")
    for name, node in builder.nodes.items():
        print(f"[NodeCheck] {name}: has_invoke={hasattr(node, 'invoke')} type={type(node)}")
    return graph


if __name__ == "__main__":
    build_graph(draw_png=True)