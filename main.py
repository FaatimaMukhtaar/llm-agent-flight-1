# main.py
from __future__ import annotations

import uuid
import json
import sqlite3
import warnings
import os
from datetime import datetime, timezone

warnings.filterwarnings("ignore", category=SyntaxWarning)

# ⛔️ DO NOT import app_graph yet — we import it AFTER monkey-patching
from langgraph.types import Command
from utils import chat_bot_print

# Robust parsing & validation
from parsers import parse_user_line, missing_slots
from schemas import validate_request_from_parsed, FlightSearchRequest

DB_PATH = "app.db"


# ------------------------------------
# Minimal requirement persistence (DB)
# ------------------------------------
def _db():
    return sqlite3.connect(DB_PATH)


def _ensure_tables():
    with _db() as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS flight_search_requirements (
                id TEXT PRIMARY KEY,
                passenger_id TEXT,
                origin TEXT,
                destination TEXT,
                departure_date TEXT,
                return_date TEXT,
                adults INTEGER,
                cabin TEXT,
                created_at TEXT
            )
            """
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_req_passenger ON flight_search_requirements(passenger_id)"
        )


def save_requirement_for_passenger(obj: FlightSearchRequest, passenger_id: str) -> str:
    """Insert a saved requirement and return its id."""
    _ensure_tables()
    req_id = str(uuid.uuid4())
    with _db() as con:
        con.execute(
            """
            INSERT INTO flight_search_requirements
            (id, passenger_id, origin, destination, departure_date, return_date, adults, cabin, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                req_id,
                passenger_id,
                obj.origin,
                obj.destination,
                obj.departure_date,
                obj.return_date or "",
                int(obj.adults),
                obj.cabin,
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
            ),
        )
    return req_id


# -------------------------------
# Pretty printer for graph output
# -------------------------------
def _print_new_messages_from_state(state, prev_counts):
    TRACKED = ("messages", "flight_search_messages", "flight_discovery_messages")

    def _fmt_tool_args(tc):
        try:
            if hasattr(tc, "name"):
                name = tc.name
                args = getattr(tc, "args", {}) or {}
            elif isinstance(tc, dict):
                name = tc.get("name", "tool")
                args = tc.get("args", {}) or {}
            else:
                name, args = "tool", {}
            s = str(args)
            return name or "tool", (s[:300] + "...") if len(s) > 300 else s
        except Exception:
            return "tool", "<args>"

    for key in TRACKED:
        cur = state.get(key)
        if not isinstance(cur, list):
            continue

        prev_len = prev_counts.get(key, 0)
        cur_len = len(cur)
        if cur_len == prev_len:
            continue

        new_items = cur[prev_len:]
        for msg in new_items:
            try:
                mtype = getattr(msg, "type", None)

                # HUMAN MESSAGES
                if mtype == "human":
                    # Hide internal JSON payloads (requirement blobs) from the CLI
                    content = getattr(msg, "content", "")
                    if isinstance(content, str):
                        stripped = content.strip()
                        if stripped.startswith("{") and stripped.endswith("}"):
                            # Internal structured message → skip printing
                            continue
                    chat_bot_print(msg, is_human_msg=True)
                    continue

                # TOOL RESULT MESSAGES
                if mtype == "tool":
                    tool_name = getattr(msg, "name", "tool")
                    content = getattr(msg, "content", "")
                    if isinstance(content, (list, dict)):
                        content = str(content)
                    if len(content) > 300:
                        content = content[:300] + "..."
                    chat_bot_print(f"↩️  {tool_name} → {content}", is_human_msg=False)
                    continue

                # AI MESSAGES
                if mtype == "ai":
                    tool_calls = []
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        tool_calls = msg.tool_calls
                    elif hasattr(msg, "additional_kwargs"):
                        tc = msg.additional_kwargs.get("tool_calls")
                        if tc:
                            tool_calls = tc
                    if tool_calls:
                        for tc in tool_calls:
                            name, args_str = _fmt_tool_args(tc)
                            chat_bot_print(f"🛠️  calling {name} with {args_str}", is_human_msg=False)

                    content = getattr(msg, "content", "")
                    if content:
                        chat_bot_print(msg, is_human_msg=False)
                    continue

                # FALLBACK
                chat_bot_print(str(msg), is_human_msg=False)

            except Exception as e:
                print(f"[Error displaying message]: {e} :: {repr(msg)}")

        prev_counts[key] = cur_len


# -------------------------------
# LangGraph state access helper
# -------------------------------
def get_state_safe(graph, run_config):
    thread_id = run_config.get("thread_id")
    configurable = run_config.get("configurable", {})
    recursion_limit = run_config.get("recursion_limit", 20)

    candidates = [
        run_config,
        {"config": run_config},
        {"configurable": configurable, "thread_id": thread_id},
        {
            "config": {
                "thread_id": thread_id,
                "configurable": configurable,
                "checkpoint_ns": "",
                "recursion_limit": recursion_limit,
            }
        },
        {"configurable": {"thread_id": thread_id, **configurable}},
    ]

    last_err = None
    for cfg in candidates:
        try:
            return graph.get_state(cfg)
        except Exception as e:
            last_err = e
    raise last_err


# -------------------------------
# Helpers for the confirmation gate
# -------------------------------
def _canonicalize(parsed: dict) -> dict:
    req = {
        "from": (parsed.get("from") or "").upper(),
        "to": (parsed.get("to") or "").upper(),
        "depart": parsed.get("depart") or "",
        "return": parsed.get("return") or "",
        "adults": int(parsed.get("adults") or 1),
        "cabin": (parsed.get("cabin") or "ECONOMY").upper(),
    }
    req_str = (
        f"from:{req['from']} to:{req['to']} "
        f"depart:{req['depart']}"
        + (f" return:{req['return']}" if req['return'] else "")
        + f" adults:{req['adults']} cabin:{req['cabin']}"
    )
    return {"dict": req, "str": req_str}


def _pretty_confirm(req: dict) -> str:
    parts = [
        f"{req['from']} → {req['to']}",
        f"depart {req['depart']}",
        *([f"return {req['return']}"] if req.get("return") else []),
        f"{req['adults']} adult(s)",
        req["cabin"],
    ]
    return "Please confirm: " + ", ".join(parts) + "  (yes/no)"


# ===============================
# Main
# ===============================
if __name__ == "__main__":
    print("=" * 60)
    print("FLIGHT DISCOVERY CHAT ASSISTANT")
    print("=" * 60)

    chat_bot_print(
        "Welcome! I'm your Flight Assistant.\n"
        "Type 'exit' to quit the chat session.\n",
        is_human_msg=False,
    )

    # --- Show which LLM config is active (Gemini vs OpenAI/other) ---
    llm_model = (
        os.getenv("GEMINI_MODEL")
        or os.getenv("OPENAI_MODEL")
        or os.getenv("LLM_MODEL")
        or "gpt-4o-mini"
    )
    llm_base = (
        os.getenv("OPENAI_BASE_URL")
        or os.getenv("OPENAI_API_BASE")
        or os.getenv("GOOGLE_API_BASE")
        or ""
    )
    provider = "Google Gemini" if llm_model.lower().startswith("gemini") else "OpenAI/compatible"
    print(f"[LLM] provider={provider} base={llm_base} model={llm_model}")

    # --- monkey-patch fetch_user_flight_search_requirement to read from app.db ---
    try:
        import primary_assistant_tools as _pat
        from db_requirement_proxy import fetch_user_flight_search_requirement as _db_fetch

        _pat.fetch_user_flight_search_requirement = _db_fetch
        try:
            import primary_assistant_chain as _pac

            _pac.fetch_user_flight_search_requirement = _db_fetch
        except Exception:
            pass
        print("[Patch] Using DB-backed fetch_user_flight_search_requirement")
    except Exception as e:
        print(f"[Patch skipped] {e}")

    # ✅ NOW import app_graph so it sees the patched function
    from app_graph import build_graph

    graph = build_graph(draw_png=False)

    # Runtime config
    thread_id = str(uuid.uuid4())
    passenger_id = "3442 587242"  # replace if needed
    config = {
        "configurable": {"passenger_id": passenger_id},
        "thread_id": thread_id,
        "recursion_limit": 20,
    }

    AUTO_CONFIRM = True
    MAX_RESUMES = 3

    awaiting_confirm = False
    staged_request = None  # {"dict": ..., "str": ...}

    import re

    while True:
        try:
            q = input("human input: ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        text = q.strip()
        if text.lower() == "exit":
            break

        # --- ignore stray approvals when NOT awaiting a confirmation ---
        if (not awaiting_confirm) and text.lower() in {"y", "yes", "ok", "confirm"}:
            print(
                "Already confirmed the last request. Enter a new request "
                "(e.g., from:YUL to:YVR depart:2025-12-25) or just wait for results."
            )
            continue

        # --- normalize: tighten tokens like 'from: YUL' -> 'from:YUL' ---
        text = re.sub(r"\bfrom:\s+([A-Za-z]{3})\b", r"from:\1", text, flags=re.IGNORECASE)
        text = re.sub(r"\bto:\s+([A-Za-z]{3})\b", r"to:\1", text, flags=re.IGNORECASE)
        text = re.sub(r"\bdepart:\s+(\d{4}-\d{2}-\d{2})\b", r"depart:\1", text, flags=re.IGNORECASE)

        # 1) If awaiting local confirmation, handle yes/no
        if awaiting_confirm:
            ans = text.lower()
            if ans in {"y", "yes", "ok", "confirm"}:
                parsed_for_validation = staged_request["dict"]
                obj, err = validate_request_from_parsed(parsed_for_validation)
                if err:
                    print(f"Validation error: {err}")
                    print("Please re-enter your details with correct IATA codes and YYYY-MM-DD dates.")
                    awaiting_confirm = False
                    staged_request = None
                    continue

                requirement_id = save_requirement_for_passenger(obj, passenger_id)
                payload = {
                    "origin": obj.origin,
                    "destination": obj.destination,
                    "departure_date": obj.departure_date,
                    "return_date": obj.return_date or "",
                    "adults": obj.adults,
                    "cabin": obj.cabin,
                    "requirement_id": requirement_id,
                    # legacy keys
                    "from": obj.origin,
                    "to": obj.destination,
                    "depart": obj.departure_date,
                    "return": obj.return_date or "",
                }
                config["configurable"]["requirement_id"] = requirement_id

                awaiting_confirm = False
                staged_request = None
                text = json.dumps(payload, separators=(",", ":"))

            elif ans in {"n", "no"}:
                awaiting_confirm = False
                staged_request = None
                print("Okay—please re-enter your details. Example:")
                print("from:YUL to:YVR depart:2025-12-25 adults:1 cabin:ECONOMY")
                continue
            else:
                print("Please reply 'yes' or 'no'.")
                continue

        else:
            # 2) Not awaiting confirm
            #    a) If it's already a JSON payload, skip parsing
            #    b) If we ALREADY have a requirement_id in config, treat this as follow-up chat
            #       (do NOT re-parse for from:/to:/depart:)
            if text.startswith("{") and text.endswith("}"):
                # Treat as structured payload for the graph
                pass
            elif config["configurable"].get("requirement_id"):
                # We already saved a requirement for this passenger.
                # Let the graph (primary assistant + agents) decide how to use it.
                # Don't force the user to re-enter from:/to:/depart: again.
                pass
            else:
                # No requirement yet → parse the structured line and ask for confirmation
                parsed = parse_user_line(text)
                miss = missing_slots(parsed)
                if miss:
                    print(
                        f"I’m missing: {', '.join(miss)}. "
                        f"Please provide them (e.g., from:YUL to:YVR depart:2025-12-25)."
                    )
                    continue
                staged_request = _canonicalize(parsed)
                print(_pretty_confirm(staged_request["dict"]))
                awaiting_confirm = True
                continue  # wait for yes/no

        # ---- GRAPH EXECUTION (only after a local 'yes' produced JSON,
        #      OR once we have a requirement_id and are in chat mode) ----
        pre_state = get_state_safe(graph, config)
        prev_counts = {
            "messages": (
                len(pre_state.values.get("messages", []))
                if hasattr(pre_state, "values")
                else len(pre_state.get("messages", []))
            ),
            "flight_search_messages": (
                len(pre_state.values.get("flight_search_messages", []))
                if hasattr(pre_state, "values")
                else len(pre_state.get("flight_search_messages", []))
            ),
            "flight_discovery_messages": (
                len(pre_state.values.get("flight_discovery_messages", []))
                if hasattr(pre_state, "values")
                else len(pre_state.get("flight_discovery_messages", []))
            ),
        }

        try:
            stream = graph.stream({"messages": ("user", text)}, config=config, stream_mode=["values"])
            for event in stream:
                state = event[-1]
                _print_new_messages_from_state(state, prev_counts)
        except Exception as e:
            name = type(e).__name__
            if "GraphRecursionError" in name or "Recursion" in str(e):
                print(
                    "\n[Hint] The graph took too many steps (recursion). "
                    "Try a more specific request (IATA codes + ISO dates), or reduce confirmations in routing.\n"
                )
            else:
                print(f"\n[Error] {e}\n")
        finally:
            cur_state = get_state_safe(graph, config)

        # Handle "interrupted / needs approval" flows, but do not loop forever
        resumes = 0
        while getattr(cur_state, "next", None):
            resumes += 1
            if resumes > MAX_RESUMES:
                print("\n[Stopped] Too many approval cycles without reaching END.\n")
                break

            if AUTO_CONFIRM:
                user_input = "y"
                print("\n[Auto-approve] Resuming pending actions…\n")
            else:
                try:
                    user_input = input(
                        "Do you approve of the above actions? Type 'y' to continue; "
                        "otherwise, explain your requested change.\n\n"
                    )
                except Exception:
                    user_input = "y"

            pre_state = get_state_safe(graph, config)
            prev_counts = {
                "messages": (
                    len(pre_state.values.get("messages", []))
                    if hasattr(pre_state, "values")
                    else len(pre_state.get("messages", []))
                ),
                "flight_search_messages": (
                    len(pre_state.values.get("flight_search_messages", []))
                    if hasattr(pre_state, "values")
                    else len(pre_state.get("flight_search_messages", []))
                ),
                "flight_discovery_messages": (
                    len(pre_state.values.get("flight_discovery_messages", []))
                    if hasattr(pre_state, "values")
                    else len(pre_state.get("flight_discovery_messages", []))
                ),
            }

            try:
                if user_input.strip().lower() == "y":
                    result = graph.invoke(Command(resume=True), config=config, stream_mode=["values"])
                else:
                    result = graph.invoke(Command(resume=user_input), config=config, stream_mode=["values"])

                for event in result:
                    state = event[-1]
                    _print_new_messages_from_state(state, prev_counts)

            except Exception as e:
                print(f"\n[Error resuming] {e}\n")

            cur_state = get_state_safe(graph, config)
