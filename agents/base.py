"""
agents/base.py
───────────────
Base class for all specialist agents.

Each agent:
  - Receives a task (natural language + data context)
  - Uses Claude API (via Anthropic) to reason and generate a response
  - Returns an AgentResult with output, code, and explanation

The agents use the Anthropic Claude API. Set your API key in a
.env file or as an environment variable:
    ANTHROPIC_API_KEY=sk-ant-...
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import os
import json


@dataclass
class AgentResult:
    """Unified result from any specialist agent."""
    success:     bool
    agent_name:  str
    task:        str
    output:      Optional[str]         = None   # main text / explanation
    code:        Optional[str]         = None   # generated code (if any)
    data:        Optional[object]      = None   # DataFrame or dict result
    steps:       list[str]             = field(default_factory=list)
    warnings:    list[str]             = field(default_factory=list)
    error:       Optional[str]         = None
    token_usage: Optional[dict]        = None


class BaseAgent:
    """
    Base class for all specialist agents.

    Subclasses implement `run()` and call `self._ask_claude()`
    to get AI-generated responses.
    """

    MODEL    = "claude-sonnet-4-20250514"
    MAX_TOKENS = 2000

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self.name    = "base"

    def run(self, **kwargs) -> AgentResult:
        raise NotImplementedError

    # ── Claude API call ───────────────────────────────────────────────────────

    def _ask_claude(
        self,
        system_prompt: str,
        user_message:  str,
        max_tokens:    int | None = None,
    ) -> tuple[str, dict]:
        """
        Call Claude API and return (response_text, token_usage).
        Falls back to a rule-based response if no API key is set.
        """
        if not self.api_key or self.api_key == "your-api-key-here":
            return self._fallback_response(user_message), {}

        try:
            import anthropic
            client   = anthropic.Anthropic(api_key=self.api_key)
            message  = client.messages.create(
                model      = self.MODEL,
                max_tokens = max_tokens or self.MAX_TOKENS,
                system     = system_prompt,
                messages   = [{"role": "user", "content": user_message}],
            )
            text  = message.content[0].text
            usage = {
                "input_tokens":  message.usage.input_tokens,
                "output_tokens": message.usage.output_tokens,
            }
            return text, usage

        except ImportError:
            return self._fallback_response(user_message), {}
        except Exception as exc:
            raise RuntimeError(f"Claude API error: {exc}") from exc

    def _fallback_response(self, message: str) -> str:
        """Used when no API key is available (demo mode)."""
        return f"[Demo mode — no API key set]\nTask received: {message[:200]}"

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _make_ok(self, task: str, **kwargs) -> AgentResult:
        return AgentResult(success=True, agent_name=self.name, task=task, **kwargs)

    def _make_err(self, task: str, error: str) -> AgentResult:
        return AgentResult(success=False, agent_name=self.name, task=task, error=error)

    def _df_summary(self, df, max_rows: int = 5) -> str:
        """Compact DataFrame summary for prompts."""
        shape  = f"Shape: {df.shape[0]} rows × {df.shape[1]} columns"
        dtypes = "Columns: " + ", ".join(f"{c} ({df[c].dtype})" for c in df.columns[:15])
        sample = df.head(max_rows).to_string(index=False)
        nulls  = df.isna().sum()
        null_s = ", ".join(f"{c}:{v}" for c, v in nulls.items() if v > 0)
        null_s = f"Nulls: {null_s}" if null_s else "No nulls"
        return f"{shape}\n{dtypes}\n{null_s}\n\nSample:\n{sample}"

    def _extract_code_block(self, text: str, lang: str = "python") -> str:
        """Extract code from a markdown code block."""
        import re
        pattern = rf"```{lang}?\s*\n?(.*?)```"
        match   = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        return match.group(1).strip() if match else text.strip()

    def _extract_json(self, text: str) -> dict:
        """Extract JSON from a response."""
        import re
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except Exception:
                pass
        return {}