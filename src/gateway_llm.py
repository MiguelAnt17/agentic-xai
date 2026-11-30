#  The copyright of this file belongs to Feedzai. The file cannot be
#  reproduced in whole or in part, stored in a retrieval system,
#  transmitted in any form, or by any means electronic, mechanical,
#  photocopying, or otherwise, without the prior permission of the owner.
#
#  © 2025 Feedzai, Strictly Confidential

"""Custom BaseLLM implementation that calls the Feedzai LLM Gateway directly.

This module bypasses crewAI's built-in LiteLLM routing and sends requests
straight to the LLM Gateway's /chat_completion endpoint.
"""

import logging
import os
from typing import Any

import requests
from crewai.events.types.llm_events import LLMCallType
from crewai.llms.base_llm import BaseLLM, llm_call_context
from crewai.utilities.exceptions.context_window_exceeding_exception import (
    LLMContextLengthExceededError,
)
from pydantic import Field

from src import zai_token

logger = logging.getLogger(__name__)

_DEFAULT_CONTEXT_WINDOW = 200000


class LLMGatewayClient(BaseLLM):
    """CrewAI-compatible LLM that calls the Feedzai LLM Gateway directly.

    The gateway exposes a POST /chat_completion endpoint that accepts:
    - messages: list of {role, content} dicts (multi-turn), or a single prompt string
    - model: the model identifier (e.g. "claude_3_haiku")
    - temperature, top_p, stop, max_completion_tokens, response_format
    - drop_params: silently ignore unsupported params (default True)
    - predict_id, account_id, environment_type (gateway metadata)

    Usage in YAML config:
        model_config:
            model: "claude_3_sonnet"
            gateway_url: "https://llm-gateway.llm-gateway-stag.eu-01.feedzai.org"
            temperature: 0.0
    """

    # Gateway-specific fields
    # Read at instantiation (after load_dotenv), not at import time.
    gateway_url: str = Field(default_factory=lambda: os.environ["LLM_GATEWAY_URL"])
    drop_params: bool = True
    max_completion_tokens: int | None = None
    reasoning_effort: str | None = None
    predict_id: str | None = None
    guardrails: list[str] = Field(
        default_factory=lambda: [
            g.strip()
            for g in os.environ.get("LLM_GATEWAY_GUARDRAILS", "").split(",")
            if g.strip()
        ]
    )

    def _get_access_token(self) -> str:
        """Return a valid gateway token from the zai session."""
        return zai_token.get_token()

    def _build_request_body(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Build the request body for the gateway's /chat_completion endpoint."""
        body: dict[str, Any] = {
            "messages": messages,
            "model": self.model,
            "drop_params": self.drop_params,
        }

        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
            # Ask provider for at most one tool call per turn (OpenAI-style
            # flag; LiteLLM maps it to Anthropic's disable_parallel_tool_use).
            body["parallel_tool_calls"] = False

        if self.max_completion_tokens is not None:
            body["max_completion_tokens"] = self.max_completion_tokens
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        if self.predict_id is not None:
            body["predict_id"] = self.predict_id
        if self.stop:
            body["stop"] = self.stop[0] if len(self.stop) == 1 else self.stop
        if self.guardrails:
            body["guardrails"] = self.guardrails

        return body

    def call(
        self,
        messages,
        tools=None,
        callbacks=None,
        available_functions=None,
        from_task=None,
        from_agent=None,
        response_model=None,
    ) -> str | Any:
        """Call the LLM Gateway synchronously.

        Args:
            messages: Input messages (string or list of message dicts).
            tools: Optional tool schemas for function calling.
            callbacks: Optional callbacks (unused, kept for interface compat).
            available_functions: Dict mapping function names to callables.
            from_task: Optional task context.
            from_agent: Optional agent context.
            response_model: Optional pydantic model for structured output.

        Returns:
            Text response or tool execution result.
        """
        # Format messages
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]

        with llm_call_context():
            self._emit_call_started_event(
                messages=messages,
                tools=tools,
                callbacks=callbacks,
                available_functions=available_functions,
                from_task=from_task,
                from_agent=from_agent,
            )

            if not self._invoke_before_llm_call_hooks(messages, from_agent):
                raise ValueError("LLM call blocked by before_llm_call hook")

            try:
                message, usage = self._post(messages, tools)

                tool_calls = message.get("tool_calls") or []
                if tool_calls:
                    # Hard guarantee of one tool per iteration, even if the
                    # provider ignores/drops parallel_tool_calls. crewAI then
                    # takes its sequential path and executes only this call.
                    if len(tool_calls) > 1:
                        logger.debug(
                            f"Dropping {len(tool_calls) - 1} extra tool call(s)"
                        )
                    return tool_calls[:1]

                text_response = message.get("content", "") or ""
                self._emit_call_completed_event(
                    response=text_response,
                    call_type=LLMCallType.LLM_CALL,
                    from_task=from_task,
                    from_agent=from_agent,
                    messages=messages,
                    usage=usage,
                )
                text_response = self._apply_stop_words(text_response)
                if isinstance(text_response, str):
                    text_response = self._invoke_after_llm_call_hooks(
                        messages, text_response, from_agent
                    )
                return text_response

            except LLMContextLengthExceededError:
                raise
            except Exception as e:
                self._emit_call_failed_event(
                    error=str(e), from_task=from_task, from_agent=from_agent
                )
                raise

    def _post(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """POST one /chat_completion request and return (message, usage)."""
        body = self._build_request_body(messages, tools)
        token = self._get_access_token()
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        url = f"{self.gateway_url}/chat_completion"
        response = requests.post(url, json=body, headers=headers, timeout=600)

        if response.status_code >= 400:
            error_msg = response.text
            if LLMContextLengthExceededError._is_context_limit_error(error_msg):
                raise LLMContextLengthExceededError(error_msg)
            raise RuntimeError(
                f"LLM Gateway returned {response.status_code}: {error_msg}"
            )

        response_json = response.json()

        usage = response_json.get("usage", {})
        if usage:
            self._track_token_usage_internal(usage)

        choices = response_json.get("choices", [])
        if not choices:
            raise RuntimeError("LLM Gateway returned empty choices in response")

        return choices[0].get("message", {}), usage

    def supports_function_calling(self) -> bool:
        """Whether this LLM supports native function/tool calling."""
        return True

    def get_context_window_size(self) -> int:
        return _DEFAULT_CONTEXT_WINDOW
