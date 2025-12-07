
# ✈️ Gemini Flight Agent Runner

A multi-agent flight search & booking system powered by **Gemini**, **LangGraph**, **Streamlit**, and **Amadeus** — supporting multi-turn conversations, database persistence, and both CLI and Web UI modes.

---

## 📁 Project Files

| File                             | Description                             |
| -------------------------------- | --------------------------------------- |
| `app_ui.py`                      | Streamlit web UI (recommended)          |
| `app_graph.py`                   | Full LangGraph multi-agent orchestrator |
| `simple_flight_search_runner.py` | Lightweight CLI runner                  |
| `primary_assistant_tools.py`     | Amadeus + database tool functions       |
| `setup_final.py`                 | Builds the corrected SQLite schema      |
| `travel2.sqlite`                 | Auto-generated database (after setup)   |

---

## ⚙️ Prerequisites

### Install dependencies

```bash
pip install -r requirement.txt
pip install streamlit pandas
```

### Configure API keys

Create a `.env` file in the project root:

```ini
GOOGLE_API_KEY=your-gemini-key
AMADEUS_API_KEY=your-amadeus-client-id
AMADEUS_API_SECRET=your-amadeus-client-secret
AMADEUS_ENV=test
```

### Initialize the database

```bash
Remove-Item travel2.sqlite -Force
python setup_final.py
```

---

# 🚀 Usage

## **Option 1 — Streamlit Web App (Recommended)**

Start the full-featured UI:

```bash
streamlit run app_ui.py
```

### ⭐ Features

* Modern browser interface
* Gemini reasoning (intent extraction, refinement, confirmation)
* Real-time Amadeus flight search
* Booking confirmation + DB persistence
* Saved bookings shown in sidebar

---

## **Option 2 — Simple CLI Runner (For quick testing)**

Run:

```bash
python simple_flight_search_runner.py
```

### ⭐ Features

* Direct Gemini conversation
* Sample requirement loading
* No graph setup required
* Perfect for debugging

### Commands

```
help          Show available commands
requirements  Display current flight requirements
clear         Clear conversation history
sample        Load sample flight requirements
exit          Quit
```

---

## **Option 3 — Full Graph Runner (Advanced)**

```bash
python app_graph.py
```

### ⭐ Features

* Complete LangGraph multi-agent workflow
* Supervisor + search/booking workers
* Amadeus API integration
* Persistent search & booking logs

---

# 💬 Sample Conversation (Simple Runner)

```
🎯 Gemini Flight Agent
==================================================
Choose an option:
1. Start with sample requirements
2. Start with empty requirements

Enter your choice (1-2): 1
```

```
🚀 Gemini Flight Agent started!
💬 You can now have a conversation with the agent.
📝 Type 'exit' to quit, 'help' for commands.
==================================================
📋 Current Flight Requirements:
{
  "from": "YUL",
  "to": "YYZ",
  "date": "2026-01-15",
  "budget": 500
}
```

```
👤 You: Can you find flights from Montreal to Toronto?

🤖 Agent: Searching flights from YUL → YYZ on 2026-01-15…

🔧 Using tools: ['amadeus_flight_search']
```

```
🤖 Agent:
Here are the flights I found:

- AC123 — Dep 08:30 → Arr 10:15 — $450
- AC456 — Dep 14:00 → Arr 15:45 — $380

Would you like to book a flight or modify your criteria?
```

---

# 🧩 Flight Requirements Structure

The agent uses a simple structured format internally:

```json
{
  "from": "YUL",
  "to": "YYZ",
  "date": "2026-01-15",
  "budget": 500
}
```

Requirements can be set using natural language, CLI commands, or the Web UI.

---

# ⚙️ How It Works

### 🔹 Gemini

* Intent extraction
* Reasoning
* Clarification prompts
* Multi-step conversation handling

### 🔹 LangGraph Multi-Agent Architecture

* Supervisor agent
* Search worker (Amadeus queries)
* Booking worker (DB write)
* Fixed “yes loop” logic
* Clean state transitions

### 🔹 SQLite Database

Stores:

* Flight search logs
* Confirmed bookings
* Flight segments
* Passenger details

---

# 🛠️ Troubleshooting

### Common Issues

* **Missing API Keys** → Ensure `.env` is correctly set
* **No flight results** → Amadeus Test Mode has limited sample data
* **Schema errors** → Rebuild DB with `setup_final.py`
* **Streamlit not launching** → Make sure venv is activated

### Error Messages

* ❌ *Missing Gemini/Amadeus key*
* ❌ *Database schema mismatch*
* ❌ *Amadeus authentication failed*
* 🤔 *Agent is thinking…* (normal processing)

---

# 👨‍💻 Development Guide

Modify these files to change system behavior:

| File                             | Purpose                      |
| -------------------------------- | ---------------------------- |
| `app_graph.py`                   | Main multi-agent logic       |
| `primary_assistant_tools.py`     | Database + Amadeus tools     |
| `simple_flight_search_runner.py` | Quick CLI development runner |
| `app_ui.py`                      | Streamlit app                |
| `setup_final.py`                 | Database builder             |

---

# 🗄️ Database Setup

If using the graph runner or UI, ensure:

* `travel2.sqlite` exists
* Correct tables are created by `setup_final.py`
* Streamlit loads and displays saved bookings automatically

The **simple runner does NOT require** any database.

---
