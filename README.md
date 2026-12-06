# 🔎 AI Research Agent

An autonomous AI agent that **researches any topic on the web and writes a structured, sourced report**, powered by **Google Gemini** with tool calling and **Tavily** web search.

Ask a question, and the agent plans its own searches, reads the results, decides when it knows enough, and saves a markdown report with an executive summary, key findings and sources.

> 📹 **Demo:** _add your demo GIF or video link here_

---

## ✨ Features

- **Autonomous tool-calling loop:** Gemini decides *what* to search, *how many times*, and *when* to write the report
- **Live web search:** Tavily API (built for AI agents), with automatic fallbacks to Google Search via Gemini and DuckDuckGo
- **Date-aware:** the agent knows today's date, so it looks for current information
- **Structured reports:** executive summary, key findings, analysis and source URLs
- **Saved automatically:** each report is written to `reports/` as a timestamped markdown file
- **Fault-tolerant:** automatic retries with backoff and a backup model when Gemini is busy, and tool errors are sent back to the model so it can try a different query
- **Verbose mode:** `-v` shows every tool call and result, so you can watch the agent think

## 💬 Chat App

A clean, ChatGPT-style web interface: ask in plain language and get a well-formatted answer with sources.

- Replies in **your language**: English, Urdu, Roman Urdu, Arabic and more
- Remembers the conversation, so you can ask **follow-up questions**
- **Chat history sidebar**: past conversations are saved, and you can reopen, continue or delete them
- **Streams answers word by word**, like ChatGPT
- Live progress ("Searching the web for…") instead of technical logs
- Copy or download any answer as markdown
- Light and dark mode, works on mobile
- Built with plain HTML/CSS/JS and Python's standard-library HTTP server, with no web framework

```bash
python server.py
# opens http://localhost:8000
```

> _Add a screenshot of the chat app here._

## 🧠 How It Works

```
User question
     ↓
Gemini plans 1–3 focused searches ──► web_search (Tavily)
     ↑                                        │
     └────────── reads results ◄──────────────┘   (loops until it has enough)
     ↓
Gemini writes the report ──► save_report ──► reports/<title>.md
```

This is the core pattern behind real-world AI agents: **LLM + tools + a loop until the task is done.**

## 🛠️ Tech Stack

| Area | Tools |
|---|---|
| Language | Python 3.11+ |
| LLM | Google Gemini (`google-genai`), function calling |
| Web search | Tavily API (fallbacks: Gemini Google Search, DuckDuckGo) |
| Chat UI | HTML, CSS, JavaScript (streams progress from the server) |
| Server | Python `http.server` (no framework) |
| CLI | `rich` |
| Config | `python-dotenv` |

## 📁 Project Structure

```
research-agent/
├── src/
│   ├── agent.py            # Gemini agent + tool-calling loop (report mode)
│   ├── chat_agent.py       # conversational agent with memory (chat mode)
│   ├── main.py             # command-line interface
│   └── tools/
│       ├── web_search.py   # Tavily / Google / DuckDuckGo search
│       └── save_report.py  # saves markdown reports
├── web/
│   └── index.html          # chat interface
├── server.py               # web server for the chat app
├── chats/                  # saved conversations (git-ignored)
├── reports/                # generated reports (git-ignored)
├── requirements.txt
└── .env.example
```

## 🚀 Setup

```bash
git clone https://github.com/Zulaikha955/research-agent.git
cd research-agent
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your keys:

```
GEMINI_API_KEY=your-gemini-key        # free: https://aistudio.google.com/app/apikey
GEMINI_MODEL=gemini-3.8-flash
TAVILY_API_KEY=tvly-your-key          # free tier: https://tavily.com
```

> The Tavily key is optional. Without it, the agent searches through Gemini's Google Search tool.

## ▶️ Usage

**Chat app:** `python server.py`

**Command line:**

```bash
# Ask a question
python -m src.main "What are the latest trends in renewable energy?"

# Verbose: watch every search and result
python -m src.main -v "Compare Python web frameworks for beginners"

# Interactive mode
python -m src.main
```

Reports are saved in `reports/`.

## 📄 Sample Output

<img width="959" height="476" alt="Screenshot 2026-12-06 181433" src="https://github.com/user-attachments/assets/a615d6da-753d-40f0-87c9-373204a67422" />
<img width="959" height="393" alt="Screenshot 2026-12-06 181456" src="https://github.com/user-attachments/assets/0e701609-17c5-4096-8498-e010f5cfbbc6" />


## 🔮 Future Improvements

- Fetch and read full web pages, not just search snippets
- PDF and research-paper reading tool
- Memory of past research sessions
- Deploy the chat app online
- Export reports to PDF

## 👩‍💻 Author

**Zulaikha**, BS Artificial Intelligence, COMSATS University Islamabad
[GitHub](https://github.com/Zulaikha955) · [LinkedIn](https://linkedin.com/in/<your-profile>)
