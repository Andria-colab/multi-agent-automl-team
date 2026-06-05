"""The agentic core: a provider-agnostic tool-calling loop.

An :class:`Agent` is a system prompt + a set of :class:`ToolSpec` tools + a
"brain". The brain decides, at each step, whether to call tools or to stop and
emit a final summary. Two brains implement the same interface:

* :class:`GeminiBrain` — the real LLM. It uses Google Gemini function calling
  so the *model* chooses which tool to run and with what arguments. This is the
  graded "creative control" path.
* :class:`FakeBrain` — an offline, deterministic stand-in used when no API key
  is present. It reacts to real tool outputs (it is not hardcoded blindly) so
  the whole pipeline — including Agent 3's feedback loop — can be exercised and
  demonstrated without network access.

The conversation is stored as a provider-neutral ``history`` list so both
brains see the same structure. ``GeminiBrain`` translates that history into
``google.genai`` ``Content`` objects on each turn.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .logging_utils import RunLogger


# --- neutral message / call data structures --------------------------------
@dataclass
class ToolCall:
    name: str
    args: dict


@dataclass
class LLMResponse:
    """What a brain returns each turn: optional narration + zero or more calls."""

    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)


@dataclass
class ToolSpec:
    """A single callable tool exposed to an agent.

    ``declaration`` is a ``google.genai`` ``FunctionDeclaration`` describing the
    tool to the model; ``func`` is the Python implementation invoked with the
    model-supplied keyword arguments.
    """

    name: str
    declaration: Any
    func: Callable[..., Any]


# --- brains -----------------------------------------------------------------
class GeminiBrain:
    """Real LLM brain backed by Google Gemini function calling."""

    def __init__(self, client, model_name: str, temperature: float):
        from google.genai import types  # local import keeps offline mode clean

        self._types = types
        self.client = client
        self.model_name = model_name
        self.temperature = temperature

    def _to_contents(self, system_instruction: str, history: list[dict]):
        types = self._types
        contents = []
        for event in history:
            role = event["role"]
            if role == "user":
                contents.append(
                    types.Content(role="user", parts=[types.Part(text=event["text"])])
                )
            elif role == "model":
                parts = []
                if event.get("text"):
                    parts.append(types.Part(text=event["text"]))
                for call in event.get("calls", []):
                    parts.append(
                        types.Part(
                            function_call=types.FunctionCall(
                                name=call["name"], args=call["args"]
                            )
                        )
                    )
                contents.append(types.Content(role="model", parts=parts))
            elif role == "tool":
                parts = [
                    types.Part.from_function_response(
                        name=r["name"], response={"result": r["result"]}
                    )
                    for r in event["results"]
                ]
                contents.append(types.Content(role="user", parts=parts))
        return contents

    def decide(
        self, system_instruction: str, declarations: list, history: list[dict]
    ) -> LLMResponse:
        types = self._types
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[types.Tool(function_declarations=declarations)],
            temperature=self.temperature,
        )
        resp = self.client.models.generate_content(
            model=self.model_name,
            contents=self._to_contents(system_instruction, history),
            config=config,
        )
        text_parts: list[str] = []
        calls: list[ToolCall] = []
        candidate = resp.candidates[0] if resp.candidates else None
        if candidate and candidate.content and candidate.content.parts:
            for part in candidate.content.parts:
                if getattr(part, "text", None):
                    text_parts.append(part.text)
                if getattr(part, "function_call", None):
                    fc = part.function_call
                    calls.append(ToolCall(name=fc.name, args=dict(fc.args or {})))
        return LLMResponse(text="".join(text_parts).strip(), calls=calls)


class FakeBrain:
    """Offline deterministic brain driven by a policy function.

    The policy receives the running ``history`` and returns the next
    :class:`LLMResponse`. Policies branch on *real* tool outputs already in the
    history, so the offline run reacts to the data instead of replaying a fixed
    script blindly.
    """

    def __init__(self, policy: Callable[[list[dict]], LLMResponse]):
        self.policy = policy

    def decide(
        self, system_instruction: str, declarations: list, history: list[dict]
    ) -> LLMResponse:
        return self.policy(history)


# --- the agent loop ---------------------------------------------------------
class Agent:
    def __init__(
        self,
        name: str,
        role: str,
        system_instruction: str,
        tools: list[ToolSpec],
        brain,
        logger: RunLogger,
        max_steps: int,
    ):
        self.name = name
        self.role = role
        self.system_instruction = system_instruction
        self.tools = {t.name: t for t in tools}
        self.declarations = [t.declaration for t in tools]
        self.brain = brain
        self.logger = logger
        self.max_steps = max_steps

    def run(self, user_prompt: str) -> str:
        """Drive the tool-calling loop until the brain stops. Returns the final
        text summary, which becomes the structured handoff to the next agent."""
        self.logger.banner(self.name, self.role)
        history: list[dict] = [{"role": "user", "text": user_prompt}]

        for step in range(self.max_steps):
            response = self.brain.decide(
                self.system_instruction, self.declarations, history
            )

            if response.text:
                self.logger.thought(self.name, response.text)

            if not response.calls:
                # No tool calls => the agent is done and this text is its report.
                summary = response.text or "(no summary produced)"
                self.logger.final(self.name, summary)
                return summary

            # Record the model turn (text + the calls it requested).
            history.append(
                {
                    "role": "model",
                    "text": response.text,
                    "calls": [{"name": c.name, "args": c.args} for c in response.calls],
                }
            )

            # Execute every requested call and collect the responses.
            results = []
            for call in response.calls:
                self.logger.tool_call(self.name, call.name, call.args)
                result = self._dispatch(call)
                self.logger.tool_result(self.name, call.name, result)
                results.append({"name": call.name, "result": result})

            history.append({"role": "tool", "results": results})

        self.logger.error(
            f"{self.name} hit max steps ({self.max_steps}) without a final summary."
        )
        return f"{self.name} stopped after reaching the step limit."

    def _dispatch(self, call: ToolCall) -> Any:
        tool = self.tools.get(call.name)
        if tool is None:
            return {"error": f"unknown tool '{call.name}'"}
        try:
            return tool.func(**call.args)
        except Exception as exc:  # surface errors back to the model to recover
            return {"error": f"{type(exc).__name__}: {exc}"}
