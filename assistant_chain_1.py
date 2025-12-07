from typing import Annotated, Literal, List, Optional
from typing_extensions import TypedDict
import os
from datetime import datetime

from langgraph.graph.message import AnyMessage, add_messages

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_community.chat_models import ChatOllama  # ✅ use Ollama backend
from langchain_tavily import TavilySearch

from tools_flight import (
    fetch_user_flight_information,
    search_flights,
    update_ticket_to_new_flight,
    cancel_ticket,
)

# -----------------------------
# Dialog state helpers & schema
# -----------------------------
def update_dialog_stack(prev_val: List[str], value: List[str]):
    # push/pop semantics for dialog state stack
    if value == ["pop"]:
        return prev_val[:-1]
    return prev_val + value


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user_info: str
    dialog_state: Annotated[
        List[
            Literal[
                "primary_assistant",
                "flight_assistant",
            ]
        ],
        update_dialog_stack,
    ]


# ---------------------------------------
# Chain wrapper with basic response guard
# ---------------------------------------
class Assistant:
    def __init__(self, runnable: Runnable):
        self.runnable = runnable

    def __call__(self, state: State, config: RunnableConfig):
        # retry once if the model outputs nothing
        while True:
            result = self.runnable.invoke(state, config=config)
            content_ok = bool(getattr(result, "content", None))
            tool_calls = getattr(result, "tool_calls", None)

            if not tool_calls and (not content_ok or (isinstance(result.content, list)
                and not (result.content and result.content[0].get("text")))):
                messages = state["messages"] + [("user", "Respond with a real output.")]
                state = {**state, "messages": messages}
                continue
            break
        return {"messages": [result]}


# -----------------------------
# LLM setup (Ollama local)
# -----------------------------
# Ollama runs locally; no API key or base_url needed.
MODEL_NAME = os.getenv("OPENAI_MODEL", "qwen2.5:7b-instruct")
TEMPERATURE = float(os.getenv("OPENAI_TEMPERATURE", "0.2"))

llm = ChatOllama(
    model=MODEL_NAME,
    temperature=TEMPERATURE,
)

# -----------------------------
# Prompt
# -----------------------------
primary_assistant_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a helpful customer support assistant for Swiss Airlines. "
                "Use the provided tools to search for flights, company policies, and other information to assist the user's queries. "
                "When searching, be persistent—expand your query bounds if the first search returns no results. "
                "If a search comes up empty, expand your search before giving up.\n\n"
                "Current user:\n<User>\n{user_info}\n</User>\n"
                "Current time: {time}."
            ),
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
).partial(time=datetime.now().isoformat())

# -----------------------------
# Tools
# -----------------------------
tavily_tool = TavilySearch(
    max_results=1,
    tavily_api_key=os.getenv("TAVILY_API_KEY"),
)

safe_tools = [tavily_tool, fetch_user_flight_information, search_flights]
sensitive_tools = [update_ticket_to_new_flight, cancel_ticket]

# ❗ Ollama doesn’t support OpenAI-style tool calls yet,
# so disable automatic tool binding for now.
part_1_assistant_chain = primary_assistant_prompt | llm  # no .bind_tools()

# optional: manual tool lists for later use
safe_tools_names = [tool.name for tool in safe_tools]
sensitive_tools_names = [tool.name for tool in sensitive_tools]
