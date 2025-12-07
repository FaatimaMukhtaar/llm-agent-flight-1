from dotenv import load_dotenv
load_dotenv()

from app_graph import build_graph
from langchain_core.messages import HumanMessage
import uuid

print("🚀 Starting Backend Test...")

# 1. Build Graph
try:
    graph = build_graph()
    print("✅ Graph built successfully.")
except Exception as e:
    print(f"❌ Graph Build Error: {e}")
    exit()

# 2. Run Query
config = {"configurable": {"thread_id": str(uuid.uuid4())}}
print("⏳ Sending query...")

try:
    events = graph.stream(
        {"messages": [HumanMessage(content="Find flights from Montreal to Vancouver on Jan 25 2026.")]},
        config,
        stream_mode="values"
    )
    
    for event in events:
        if "messages" in event:
            last_msg = event["messages"][-1]
            print(f"📨 Message Type: {type(last_msg).__name__}")
            print(f"   Content: {last_msg.content[:50]}...")
            
    print("✅ Test Completed.")

except Exception as e:
    print(f"❌ Execution Error: {e}")