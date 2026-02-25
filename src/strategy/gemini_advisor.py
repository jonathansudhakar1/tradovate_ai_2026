"""Gemini AI advisor implementation using structured outputs."""

from __future__ import annotations

import asyncio

from google import genai
from google.genai import types

from src.config import GeminiConfig
from src.data.database import Database
from src.data.models import MarketContext, TradeRecommendation
from src.strategy.base_advisor import (
    BaseAIAdvisor,
    TradeRecommendationSchema,
    log,
)


class GeminiAdvisor(BaseAIAdvisor):
    """Gemini-based AI trade advisor."""

    def __init__(
        self,
        config: GeminiConfig,
        db: Database,
        data_dir: str = "./app/data",
        search_provider: object | None = None,
    ) -> None:
        super().__init__(db, data_dir=data_dir, search_provider=search_provider)
        self._config = config
        self._client = genai.Client(api_key=config.api_key.get_secret_value())

    @property
    def model_name(self) -> str:
        return self._config.model

    async def get_trade_recommendation(
        self, context: MarketContext
    ) -> TradeRecommendation:
        """Get a trade recommendation from Gemini using structured outputs."""
        prompt = self._build_market_summary(context)
        prompt = await self._enrich_prompt_with_news(prompt, context.symbol)

        try:
            # google-genai is synchronous; wrap in executor to avoid blocking
            loop = asyncio.get_running_loop()

            response = await loop.run_in_executor(
                None,
                lambda: self._client.models.generate_content(
                    model=self._config.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=self._system_prompt,
                        temperature=self._config.temperature,
                        max_output_tokens=self._config.max_tokens,
                        response_mime_type="application/json",
                        response_json_schema=TradeRecommendationSchema.model_json_schema(),
                    ),
                ),
            )

            response_text = response.text
            tokens_used = 0
            if response.usage_metadata:
                tokens_used = (
                    (response.usage_metadata.prompt_token_count or 0)
                    + (response.usage_metadata.candidates_token_count or 0)
                )

            parsed = TradeRecommendationSchema.model_validate_json(response_text)

            rec = TradeRecommendation(
                action=parsed.action,
                confidence=parsed.confidence,
                reasoning=parsed.reasoning,
                entry_price=parsed.entry_price,
                target_price=parsed.target_price,
                stop_price=parsed.stop_price,
            )

            await self._log_to_db(context.symbol, prompt, response_text, rec, tokens_used)
            self._log_to_jsonl(context.symbol, rec, tokens_used, context.current_price)

            log.info(
                "ai_recommendation",
                provider="gemini",
                symbol=context.symbol,
                action=rec.action,
                confidence=rec.confidence,
                reasoning=rec.reasoning[:100],
            )
            return rec

        except Exception as e:
            log.error("gemini_error", symbol=context.symbol, error=str(e))
            return await self._fallback_recommendation(context, prompt, e)

    async def _fallback_recommendation(
        self, context: MarketContext, prompt: str, original_error: Exception
    ) -> TradeRecommendation:
        """Fallback: retry without structured output, parse JSON manually."""
        try:
            loop = asyncio.get_running_loop()

            response = await loop.run_in_executor(
                None,
                lambda: self._client.models.generate_content(
                    model=self._config.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=(
                            self._system_prompt
                            + '\n\nRespond with valid JSON only: '
                            '{"action": "buy"|"sell"|"hold"|"close_position", '
                            '"confidence": 0-1, "reasoning": "..."}'
                        ),
                        temperature=self._config.temperature,
                        max_output_tokens=self._config.max_tokens,
                    ),
                ),
            )
            return self._parse_response(response.text)
        except Exception:
            return TradeRecommendation(
                action="hold",
                confidence=0.0,
                reasoning=f"Gemini error: {original_error}",
            )
