"""Base agent class with Anthropic client wrapper.

All AI agents inherit from this class. It provides:
- Common Anthropic client initialization
- Rate limit handling with exponential backoff
- Structured JSON output parsing with validation
- Token usage logging
"""

import json
import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Optional, Type, TypeVar

import anthropic

from pkbo.core.entry import KnowledgeEntry
from pkbo.utils.hashing import estimate_tokens

logger = logging.getLogger(__name__)

T = TypeVar("T")

MAX_RETRIES = 3
BASE_DELAY = 2.0


class AgentError(Exception):
    """Base exception for agent errors."""


class RateLimitError(AgentError):
    """Raised when rate limit is hit and retries exhausted."""


class ParseError(AgentError):
    """Raised when the LLM response cannot be parsed as expected JSON."""


class BaseAgent(ABC):
    """Abstract base for all AI-powered pipeline stages."""

    name: str = "base"

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-6",
        max_tokens: int = 4096,
        temperature: float = 0.3,
    ):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    @abstractmethod
    async def run(self, entries: list[KnowledgeEntry], ctx: Any, **kwargs: Any) -> list[KnowledgeEntry]:
        """Process entries and return them (possibly modified)."""

    def ask_claude(
        self,
        system_prompt: str,
        user_content: str,
        response_schema: Optional[Type[T]] = None,
    ) -> str:
        """Send a request to Claude with retry logic.

        Args:
            system_prompt: The system prompt for Claude.
            user_content: The user message content.
            response_schema: Optional pydantic model to validate JSON response.

        Returns:
            The text response from Claude.

        Raises:
            RateLimitError: If rate limit is hit and retries exhausted.
            ParseError: If response_schema is provided and response fails validation.
        """
        last_error = None

        for attempt in range(MAX_RETRIES):
            try:
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_content}],
                )

                text = response.content[0].text

                logger.debug(
                    "Claude API call: model=%s input_tokens=%d output_tokens=%d",
                    response.model,
                    response.usage.input_tokens,
                    response.usage.output_tokens,
                )

                # Validate JSON if schema provided
                if response_schema is not None:
                    self._validate_json_response(text, response_schema)

                return text

            except anthropic.RateLimitError as e:
                last_error = e
                delay = BASE_DELAY ** (attempt + 1)
                logger.warning(
                    "Rate limited (attempt %d/%d), waiting %.1fs",
                    attempt + 1, MAX_RETRIES, delay,
                )
                if attempt < MAX_RETRIES - 1:
                    time.sleep(delay)

            except anthropic.APIError as e:
                logger.error("API error: %s", e)
                raise AgentError(f"Claude API error: {e}") from e

        raise RateLimitError(f"Rate limit exceeded after {MAX_RETRIES} retries")

    def _validate_json_response(self, text: str, schema: Type[T]) -> T:
        """Parse and validate JSON from Claude's response."""
        json_text = self._extract_json(text)

        try:
            data = json.loads(json_text)
            if hasattr(schema, "model_validate"):
                return schema.model_validate(data)
            return data
        except json.JSONDecodeError as e:
            logger.warning("Failed to parse JSON response: %s", e)
            logger.debug("Raw response: %s", text[:500])
            raise ParseError(f"Invalid JSON in Claude response: {e}") from e
        except Exception as e:
            logger.warning("Schema validation failed: %s", e)
            raise ParseError(f"Response validation error: {e}") from e

    @staticmethod
    def _extract_json(text: str) -> str:
        """Extract JSON string from Claude's response, handling markdown code blocks."""
        import re

        text = text.strip()
        match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        return text

    def count_tokens(self, text: str) -> int:
        """Estimate token count for a given text."""
        return estimate_tokens(text)
