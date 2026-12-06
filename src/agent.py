"""Research agent powered by Google Gemini with a tool-calling loop."""

import json
import os
from datetime import date
from typing import Any, Callable

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.tools import save_report, web_search

load_dotenv()

DEFAULT_MODEL = "gemini-3.8-flash"

SYSTEM_PROMPT = """You are a research agent. Your job is to investigate topics thoroughly and produce clear, well-sourced reports.

Workflow:
1. Break the user's question into 1-3 focused web searches.
2. Use web_search to gather current information from multiple angles.
3. Synthesize findings into a structured markdown report with:
   - Executive summary (2-3 sentences)
   - Key findings (bullet points)
   - Details / analysis
   - Sources (list URLs you relied on)
4. Call save_report with a short title and the full report body.

Rules:
- Prefer recent, credible sources when available.
- Cite URLs inline or in a Sources section.
- If search results are thin, say what's uncertain instead of inventing facts.
- Always save the final report before finishing.
"""

TOOLS: list[dict[str, Any]] = [
    {
        "name": "web_search",
        "description": "Search the web for information on a topic. Returns titles, URLs, and snippets.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query."},
                "max_results": {
                    "type": "integer",
                    "description": "Number of results to return (default 5).",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "save_report",
        "description": "Save the final research report as a markdown file.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Short title for the report file."},
                "content": {"type": "string", "description": "Full markdown report content."},
            },
            "required": ["title", "content"],
        },
    },
]

TOOL_HANDLERS: dict[str, Callable[[dict[str, Any]], str]] = {
    "web_search": lambda args: web_search(args["query"], args.get("max_results", 5)),
    "save_report": lambda args: save_report(args["title"], args["content"]),
}


def _to_dict(arguments: Any) -> dict[str, Any]:
    if arguments is None:
        return {}
    if isinstance(arguments, str):
        return json.loads(arguments or "{}")
    try:
        return dict(arguments)
    except (TypeError, ValueError):
        return json.loads(json.dumps(arguments, default=str))


def _run_tool(name: str, args: dict[str, Any]) -> str:
    handler = TOOL_HANDLERS.get(name)
    if not handler:
        return f"Unknown tool: {name}"
    try:
        return handler(args)
    except KeyError as exc:
        return f"Tool {name} failed: missing argument {exc}. Got: {args}"
    except Exception as exc:
        return f"Tool {name} failed: {exc}"


def _text_of(content: Any) -> str:
    """Join the text parts of a response (avoids the 'non-text parts' warning)."""
    parts = getattr(content, "parts", None) or []
    return "".join(p.text for p in parts if getattr(p, "text", None)).strip()


class ResearchAgent:
    """Gemini agent that searches the web and writes a markdown report."""

    def __init__(self, model: str | None = None, max_turns: int = 12):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "Set GEMINI_API_KEY in .env. Get a free key at https://aistudio.google.com/app/apikey"
            )

        self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
        self.max_turns = max_turns
        self.client = genai.Client(api_key=api_key)
        today = date.today().strftime("%B %d, %Y")
        self.config = types.GenerateContentConfig(
            system_instruction=f"Today's date is {today}. Use it when searching for recent information.\n\n"
            + SYSTEM_PROMPT,
            tools=[
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t["name"],
                            description=t["description"],
                            parameters_json_schema=t["parameters"],
                        )
                        for t in TOOLS
                    ]
                )
            ],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

    def run(self, query: str, on_event: Callable[[str, str], None] | None = None) -> str:
        def emit(kind: str, text: str) -> None:
            if on_event:
                on_event(kind, text)

        contents: list[Any] = [types.Content(role="user", parts=[types.Part.from_text(text=query)])]

        for _ in range(self.max_turns):
            response = self.client.models.generate_content(
                model=self.model, contents=contents, config=self.config
            )
            if not response.candidates:
                return "No response from Gemini."

            model_content = response.candidates[0].content
            text = _text_of(model_content)
            if text:
                emit("assistant", text)

            calls = response.function_calls or []
            if not calls:
                return text or "Research complete."

            contents.append(model_content)

            result_parts: list[types.Part] = []
            for call in calls:
                args = _to_dict(call.args)
                emit("tool_call", f"{call.name}({json.dumps(args)})")

                result = _run_tool(call.name, args)
                emit("tool_result", result[:200] + "..." if len(result) > 200 else result)

                result_parts.append(
                    types.Part.from_function_response(
                        name=call.name, response={"result": result}
                    )
                )

            contents.append(types.Content(role="user", parts=result_parts))

        return "Stopped after max turns. Try a narrower question or increase max_turns."
