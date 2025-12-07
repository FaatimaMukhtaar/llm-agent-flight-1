import streamlit as st
import uuid
import os
import pandas as pd
import sqlite3
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from app_graph import build_graph

# Load environment explicitly
load_dotenv(override=True)

st.set_page_config(page_title="Flight Agent DEBUG", page_icon="🐞", layout="wide")
st.title("🐞 Flight Agent (Debug Mode)")

# --- SIDEBAR: SYSTEM STATUS ---
with st.sidebar:
    st.header("🔍 System Internals")
    
    # 1. Key Check
    st.subheader("1. API Key Check")
    keys = {
        "Google": os.getenv("GOOGLE_API_KEY"),
        "Amadeus Key": os.getenv("AMADEUS_API_KEY"),
        "Amadeus Secret": os.getenv("AMADEUS_API_SECRET")
    }
    for name, val in keys.items():
        if val and len(val) > 5:
            st.success(f"✅ {name} Loaded")
        else:
            st.error(f"❌ {name} MISSING")

    # 2. Database Check
    st.subheader("2. Database Check")
    if st.button("Refresh Table"):
        st.rerun()
    try:
        conn = sqlite3.connect("travel2.sqlite")
        df = pd.read_sql_query("SELECT * FROM ticket_flights", conn)
        conn.close()
        st.dataframe(df)
    except Exception as e:
        st.warning(f"DB Error: {e}")

    # 3. Live Log
    st.subheader("3. Live Agent Log")
    log_placeholder = st.empty()

# --- CHAT LOGIC ---
if "graph" not in st.session_state:
    st.session_state.graph = build_graph(draw_png=False)
    # FIX: Add the passenger_id to the configurable object
    st.session_state.config = {
        "configurable": {
            "thread_id": str(uuid.uuid4()),
            "passenger_id": "3442 587242" # DEFAULT ID FOR DEMO
        }
    }
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display Chat
for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

# Input
if prompt := st.chat_input("Ask for flights..."):
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        logs = []

        try:
            # STREAM EVERYTHING
            events = st.session_state.graph.stream(
                {"messages": st.session_state.messages}, # CRITICAL FIX: Send the complete history
                st.session_state.config,
                stream_mode="values"
            )

            for event in events:
                # DEBUG: Print raw event to sidebar
                logs.append(str(event))
                log_placeholder.code("\n\n".join(logs[-10:])) # Show last 10 events

                if "messages" in event:
                    last_msg = event["messages"][-1]
                    
                    # Case 1: It's a Tool Call (Agent trying to search)
                    if hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
                        tool_name = last_msg.tool_calls[0]['name']
                        args = last_msg.tool_calls[0]['args']
                        message_placeholder.info(f"🛠️ CALLING TOOL: {tool_name}\nArgs: {args}")
                    
                    # Case 2: It's text (Agent talking)
                    if isinstance(last_msg, AIMessage) and last_msg.content:
                        full_response = last_msg.content
                        message_placeholder.markdown(full_response)

        except Exception as e:
            st.error(f"CRITICAL ERROR: {e}")
        
        if full_response:
            st.session_state.messages.append(AIMessage(content=full_response))