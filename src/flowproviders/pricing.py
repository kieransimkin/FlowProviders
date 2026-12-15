"""Advisory token prices. Unknown rates are never interpreted as free inference."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from .errors import InvalidInputError

PriceSource = Literal["provider_catalog", "rate_card"]


def _rate(value: int | None) -> int | None:
    if value is not None and (type(value) is not int or not 0 <= value <= 10**12):
        raise InvalidInputError("Token rates must be bounded nonnegative integer micro-USD.")
    return value


@dataclass(frozen=True, slots=True)
class ModelPrice:
    """USD micro-units per million text tokens, not an invoice or budget grant."""

    input_microunits_per_million: int | None
    output_microunits_per_million: int | None
    source: PriceSource
    observed_at: str
    source_url: str
    cached_input_microunits_per_million: int | None = None
    cache_creation_microunits_per_million: int | None = None
    long_context_threshold: int | None = None
    long_context_input_microunits_per_million: int | None = None
    long_context_output_microunits_per_million: int | None = None
    long_context_cached_input_microunits_per_million: int | None = None

    def __post_init__(self) -> None:
        for key, value in asdict(self).items():
            if key.endswith("_per_million"):
                _rate(value)
        if self.source not in {"provider_catalog", "rate_card"}:
            raise InvalidInputError("Unknown price provenance.")
        try:
            if datetime.fromisoformat(self.observed_at).tzinfo is None:
                raise ValueError
        except (TypeError, ValueError):
            raise InvalidInputError("Price observation requires a timezone-aware date.") from None
        from urllib.parse import urlsplit

        try:
            url = urlsplit(self.source_url)
            if (
                url.scheme != "https"
                or not url.hostname
                or url.username is not None
                or url.password is not None
                or url.query
                or url.fragment
            ):
                raise ValueError
        except (TypeError, ValueError):
            raise InvalidInputError("Price provenance must be a public HTTPS URL.") from None
        if self.long_context_threshold is not None and (
            type(self.long_context_threshold) is not int or self.long_context_threshold <= 0
        ):
            raise InvalidInputError("Long-context threshold must be positive or unknown.")

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "currency": "USD", "unit": "microunits_per_million_text_tokens"}

    def estimate(self, input_tokens: int, output_tokens: int) -> int | None:
        """Estimate ordinary text tokens; excludes tools, media, taxes and cache fees."""
        if any(type(n) is not int or n < 0 for n in (input_tokens, output_tokens)):
            raise InvalidInputError("Token quantities must be nonnegative integers.")
        i, o = self.input_microunits_per_million, self.output_microunits_per_million
        if self.long_context_threshold is not None and input_tokens >= self.long_context_threshold:
            i = self.long_context_input_microunits_per_million
            o = self.long_context_output_microunits_per_million
        if i is None or o is None:
            return None
        return (input_tokens * i + output_tokens * o + 999_999) // 1_000_000


class PriceBook:
    """Exact-model rate cards supplied by the host; no wildcard or guessed rates."""

    def __init__(self, records: Mapping[tuple[str, str], ModelPrice] | None = None) -> None:
        from .contracts import OLLAMA_CPU_PROVIDER, model_name, provider_name

        self._records: dict[tuple[str, str], ModelPrice] = {}
        for (provider, model), price in (records or {}).items():
            if (
                provider_name(provider) == OLLAMA_CPU_PROVIDER
                or not model_name(model)
                or not isinstance(price, ModelPrice)
                or price.source != "rate_card"
            ):
                raise InvalidInputError("Rate cards require an exact hosted model and provenance.")
            self._records[provider, model] = price

    def get(self, provider: str, model: str) -> ModelPrice | None:
        return self._records.get((provider, model))

    @classmethod
    def from_records(cls, records: object) -> PriceBook:
        if not isinstance(records, list) or len(records) > 10_000:
            raise InvalidInputError("Price book must be a bounded list of exact model records.")
        result: dict[tuple[str, str], ModelPrice] = {}
        for row in records:
            try:
                if not isinstance(row, dict) or set(row) != {"provider", "model", "price"}:
                    raise ValueError
                key = (row["provider"], row["model"])
                if key in result or not isinstance(row["price"], dict):
                    raise ValueError
                result[key] = ModelPrice(**row["price"])
            except (TypeError, ValueError, KeyError):
                raise InvalidInputError("Invalid or duplicate price record.") from None
        return cls(result)


def xai_catalog_price(record: Mapping[str, Any]) -> ModelPrice | None:
    """xAI documents text-token rates in USD cents per 100 million tokens.

    One such unit equals 100 micro-USD per million tokens. Nulls stay unknown.
    Zero long-context overrides mean the standard price applies.
    """

    def convert(key: str) -> int | None:
        value = record.get(key)
        if type(value) is not int or not 0 <= value <= 10**10:
            return None
        return value * 100

    i = convert("prompt_text_token_price")
    o = convert("completion_text_token_price")
    if i is None and o is None:
        return None
    cached = convert("cached_prompt_text_token_price")
    threshold = record.get("long_context_threshold")
    threshold = threshold if type(threshold) is int and threshold > 0 else None

    def long_rate(key: str, base: int | None) -> int | None:
        value = convert(key)
        return base if value == 0 else value

    return ModelPrice(
        i,
        o,
        "provider_catalog",
        datetime.now(UTC).isoformat(),
        "https://docs.grok.com/developers/rest-api-reference/inference/models",
        cached_input_microunits_per_million=cached,
        long_context_threshold=threshold,
        long_context_input_microunits_per_million=(
            long_rate("prompt_text_token_price_long_context", i) if threshold else None
        ),
        long_context_output_microunits_per_million=(
            long_rate("completion_text_token_price_long_context", o) if threshold else None
        ),
        long_context_cached_input_microunits_per_million=(
            long_rate("cached_prompt_text_token_price_long_context", cached) if threshold else None
        ),
    )
