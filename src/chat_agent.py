"""Conversational research assistant (Gemini + web search) with chat memory.

Used by server.py for the web chat interface. Reuses the tools defined in agent.py.
"""

import json
import os
import time
from datetime import date
from typing import Any, Callable

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.agent import DEFAULT_MODEL, TOOLS, _run_tool, _text_of, _to_dict

load_dotenv()

CHAT_PROMPT = """You are a friendly, expert AI research assistant in a chat app.

How to answer:
- Reply in the SAME language the user writes in (English, Urdu, Roman Urdu, Arabic, etc.).
  Search queries may be in English for better results, but your reply follows the user's language.
- For greetings or simple questions, just answer naturally. Do not search.
- For anything that needs facts, recent events, numbers, prices or comparisons, use web_search first
  (1-3 focused searches), then answer from what you found.
- Write clean, easy-to-read answers: a short direct answer first, then details with headings or
  bullet points when useful. No raw JSON, no code unless the user asks for code.
- When you used web results, end with a "Sources" section of markdown links: [Site or title](URL).
- If results are thin or conflicting, say so honestly instead of guessing.
- Only call save_report if the user asks to save or export a report.
- Remember the earlier conversation and handle follow-up questions.
"""

MAX_TURNS = 8          # tool-calling rounds per user message
MAX_HISTORY = 40       # Content items kept in memory


class ChatSession:
    """One user's conversation with the assistant."""

    def __init__(self, model: str | None = None):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")
        self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
        # 120 s limit per Gemini call: long enough for big answers; stuck calls are retried sooner
        self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=120_000))
        self.history: list[types.Content] = []
        # Gemini 3 models "think" before answering; minimal thinking makes replies much faster.
        # Set GEMINI_THINKING=low / medium / high in .env for deeper (slower) answers.
        first = os.getenv("GEMINI_THINKING", "minimal").strip().lower()
        # If the model rejects a setting, step down to the next one instead of
        # falling back to the model's default (full, slow) thinking.
        chain = ["minimal", "low", "budget0", "off"]
        self.thinking_options = chain[chain.index(first):] if first in chain else [first, "off"]
        self.thinking_level = self.thinking_options[0]

    def load_messages(self, messages: list[dict]) -> None:
        """Rebuild memory from a saved conversation (text only, tool steps are not needed)."""
        self.history = []
        for m in messages:
            text = (m.get("text") or "").strip()
            if not text:
                continue
            role = "user" if m.get("role") == "user" else "model"
            self.history.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))
        self._trim_history()

    def _next_thinking_level(self) -> None:
        i = self.thinking_options.index(self.thinking_level) if self.thinking_level in self.thinking_options else -1
        self.thinking_level = self.thinking_options[i + 1] if i + 1 < len(self.thinking_options) else "off"

    def _config(self) -> types.GenerateContentConfig:
        today = date.today().strftime("%B %d, %Y")
        extra = {}
        while self.thinking_level != "off":
            try:
                if self.thinking_level == "budget0":
                    extra["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                else:
                    extra["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking_level)
                break
            except Exception:  # this SDK version doesn't know the setting
                self._next_thinking_level()
        return types.GenerateContentConfig(
            **extra,
            system_instruction=f"Today's date is {today}.\n\n{CHAT_PROMPT}",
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

    def _trim_history(self) -> None:
        """Keep memory bounded; always start on a plain user message."""
        if len(self.history) <= MAX_HISTORY:
            return
        trimmed = self.history[-MAX_HISTORY:]
        while trimmed and not (
            trimmed[0].role == "user"
            and any(getattr(p, "text", None) for p in (trimmed[0].parts or []))
        ):
            trimmed.pop(0)
        self.history = trimmed

    def _stream_step(self, config_ref: list, emit: Callable[[str, str], None]) -> tuple[Any, list]:
        """Stream one Gemini step, sending text to the UI word by word.

        Returns (model_content, function_calls). Retries busy/overloaded/timeout errors
        3 times with backoff, then switches to the backup model.
        """
        models = [self.model]
        backup = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.7-flash").strip()
        if backup and backup != self.model:
            models.append(backup)

        last_exc: Exception | None = None
        for model in models:
            for attempt in range(3):
                parts: list[Any] = []
                calls: list[Any] = []
                streamed_text = False
                try:
                    stream = self.client.models.generate_content_stream(
                        model=model, contents=self.history, config=config_ref[0]
                    )
                    for chunk in stream:
                        cand = chunk.candidates[0] if chunk.candidates else None
                        if not cand or not cand.content or not cand.content.parts:
                            continue
                        for part in cand.content.parts:
                            parts.append(part)  # keep every part (incl. thought signatures) for history
                            if getattr(part, "function_call", None):
                                calls.append(part.function_call)
                            elif getattr(part, "text", None) and not getattr(part, "thought", False):
                                emit("token", part.text)
                                streamed_text = True
                    return types.Content(role="model", parts=parts), calls
                except Exception as exc:
                    if streamed_text:
                        emit("reset", "")  # clear the half-written answer before retrying
                    text = str(exc)
                    low = text.lower()
                    # Model doesn't accept the thinking setting: drop it and retry.
                    if "thinking" in low and self.thinking_level != "off":
                        old = self.thinking_level
                        self._next_thinking_level()
                        print(f"  [gemini] thinking '{old}' not supported, trying '{self.thinking_level}'")
                        config_ref[0] = self._config()
                        continue
                    busy = (
                        any(k in text for k in ("503", "500", "504", "UNAVAILABLE", "INTERNAL", "DEADLINE_EXCEEDED"))
                        or "overloaded" in low
                        or "timed out" in low
                    )
                    if not busy:
                        raise
                    last_exc = exc
                    wait = 2 ** (attempt + 1)  # 2s, 4s, 8s
                    print(f"  [gemini] {model} busy, retrying in {wait}s ({attempt + 1}/3)")
                    time.sleep(wait)
            if len(models) > 1 and model == models[0]:
                print(f"  [gemini] switching to backup model {models[1]}")
        raise last_exc or RuntimeError("Gemini is unavailable.")

    def ask(self, message: str, on_event: Callable[[str, str], None] | None = None) -> str:
        def emit(kind: str, text: str) -> None:
            if on_event:
                on_event(kind, text)

        start_len = len(self.history)
        self.history.append(types.Content(role="user", parts=[types.Part.from_text(text=message)]))
        config_ref = [self._config()]

        try:
            for step in range(1, MAX_TURNS + 1):
                t0 = time.time()
                model_content, calls = self._stream_step(config_ref, emit)
                print(f"  [gemini] step {step}: {time.time() - t0:.1f}s")
                if not model_content.parts:
                    raise RuntimeError("Gemini returned an empty response. Please try again.")
                self.history.append(model_content)

                if not calls:
                    answer = "".join(
                        p.text for p in model_content.parts
                        if getattr(p, "text", None) and not getattr(p, "thought", False)
                    ).strip() or "Sorry, I couldn't produce an answer."
                    self._trim_history()
                    return answer

                parts: list[types.Part] = []
                for call in calls:
                    args = _to_dict(call.args)
                    emit("tool_call", json.dumps({"name": call.name, "args": args}))
                    t0 = time.time()
                    result = _run_tool(call.name, args)
                    print(f"  [tool] {call.name}({args.get('query', args.get('title', ''))!r}): {time.time() - t0:.1f}s")
                    parts.append(
                        types.Part.from_function_response(name=call.name, response={"result": result})
                    )
                self.history.append(types.Content(role="user", parts=parts))
                emit("thinking", "")

            raise RuntimeError("The research took too many steps. Try a more specific question.")
        except Exception:
            # Roll back this turn so the conversation stays valid for the next message.
            self.history = self.history[:start_len]
            raise