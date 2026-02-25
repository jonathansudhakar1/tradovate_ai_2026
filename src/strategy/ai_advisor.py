"""Claude AI advisor implementation using structured outputs."""

from __future__ import annotations

import anthropic

from src.config import ClaudeConfig
from src.data.database import Database
from src.data.models import MarketContext, TradeRecommendation
from src.strategy.base_advisor import (
    BaseAIAdvisor,
    TradeRecommendationSchema,
    log,
)

# Re-export for backward compatibility
__all__ = ["AIAdvisor", "TradeRecommendationSchema"]


class AIAdvisor(BaseAIAdvisor):
    """Claude-based AI trade advisor."""

    def __init__(
        self,
        config: ClaudeConfig,
        db: Database,
        data_dir: str = "./app/data",
        search_provider: object | None = None,
    ) -> None:
        super().__init__(db, data_dir=data_dir, search_provider=search_provider)
        self._config = config
        self._client = anthropic.AsyncAnthropic(
            api_key=config.api_key.get_secret_value()
        )

    @property
    def model_name(self) -> str:
        return self._config.model

    async def get_trade_recommendation(
        self, context: MarketContext
    ) -> TradeRecommendation:
        """Get a trade recommendation from Claude using structured outputs."""
        prompt = self._build_market_summary(context)
        prompt = await self._enrich_prompt_with_news(prompt, context.symbol)

        try:
            response = await self._client.messages.parse(
                model=self._config.model,
                max_tokens=self._config.max_tokens,
                temperature=self._config.temperature,
                system=self._system_prompt,
                thinking={
                    "type": "adaptive",
                },
                messages=[{"role": "user", "content": prompt}],
                output_format=TradeRecommendationSchema,
            )

            tokens_used = response.usage.input_tokens + response.usage.output_tokens
            response_text = response.content[0].text
            parsed: TradeRecommendationSchema = response.parsed_output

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
                provider="claude",
                symbol=context.symbol,
                action=rec.action,
                confidence=rec.confidence,
                reasoning=rec.reasoning[:100],
            )
            return rec

        except anthropic.RateLimitError:
            log.warning("ai_rate_limited", symbol=context.symbol)
            return TradeRecommendation(
                action="hold", confidence=0.0, reasoning="AI rate limited"
            )
        except Exception as e:
            log.error("ai_error", symbol=context.symbol, error=str(e))
            return await self._fallback_recommendation(context, prompt, e)

    async def _fallback_recommendation(
        self, context: MarketContext, prompt: str, original_error: Exception
    ) -> TradeRecommendation:
        """Fallback to unstructured output if structured fails."""
        try:
            response = await self._client.messages.create(
                model=self._config.model,
                max_tokens=self._config.max_tokens,
                temperature=self._config.temperature,
                system=self._system_prompt + "\n\nRespond with valid JSON only: {\"action\": \"buy\"|\"sell\"|\"hold\"|\"close_position\", \"confidence\": 0-1, \"reasoning\": \"...\"}",
                messages=[{"role": "user", "content": prompt}],
            )
            return self._parse_response(response.content[0].text)
        except Exception:
            return TradeRecommendation(
                action="hold",
                confidence=0.0,
                reasoning=f"AI error: {original_error}",
            )
