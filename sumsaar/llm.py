import logging
import re
import threading
from typing import List, Type

from openai import OpenAI
from pydantic import BaseModel

from sumsaar.runtime_config import get_runtime_config
from sumsaar.settings import (
    LLM_NUM_CTX,
    LLM_REASONING_LEVEL,
    LLM_ROLE_OVERRIDES,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    SUMMARY_LLM,
)
from sumsaar.telemetry import init_llm_telemetry

logger = logging.getLogger(__name__)
_client_lock = threading.Lock()
_client_pool: dict[tuple[str, str], OpenAI] = {}


def _get_pooled_client(base_url: str, api_key: str) -> OpenAI:
    """Reuse OpenAI HTTP clients across LLM instances sharing the same endpoint/key."""
    init_llm_telemetry()
    key = (base_url, api_key)
    with _client_lock:
        client = _client_pool.get(key)
        if client is None:
            client = OpenAI(base_url=base_url, api_key=api_key, timeout=300, max_retries=0)
            _client_pool[key] = client
        return client


class FactItem(BaseModel):
    entity: str
    value: str
    timestamp: str = ''
    source: str = ''
    conflict_resolved: bool = False


class FactExtractorOutput(BaseModel):
    tldr: str = ''
    facts: List[FactItem] = []
    primary_countries: List[str] = []


class TldrOutput(BaseModel):
    tldr: str


class DailyBriefBullet(BaseModel):
    text: str
    cluster_ids: List[int] = []


class DailyBriefOutput(BaseModel):
    headline: str
    overview_bullets: List[DailyBriefBullet] = []


class LLMArticle(BaseModel):
    title: str
    tldr: str = ''
    content: str
    keywords: List[str] = []
    primary_countries: List[str] = []
    facts_timeline: List[FactItem] = []


class LLM:
    """Base OpenAI-SDK client with per-role endpoint overrides and structured JSON output."""

    role_name: str = 'Default'
    max_tokens: int | None = None

    def __init__(self, base_url=None, api_key=None, model=None, reasoning_level=None):
        role_overrides = get_runtime_config('LLM_ROLE_OVERRIDES', LLM_ROLE_OVERRIDES)
        if not isinstance(role_overrides, dict):
            role_overrides = {}
        override = role_overrides.get(self.role_name, {})
        default_url = get_runtime_config('OPENAI_BASE_URL', OPENAI_BASE_URL)
        resolved_url = base_url or override.get('base_url') or default_url
        if not resolved_url.rstrip('/').endswith('/v1'):
            resolved_url = f"{resolved_url.rstrip('/')}/v1"

        default_model = get_runtime_config('SUMMARY_LLM', SUMMARY_LLM)
        default_reasoning = get_runtime_config('LLM_REASONING_LEVEL', LLM_REASONING_LEVEL)
        self.num_ctx = int(get_runtime_config('LLM_NUM_CTX', LLM_NUM_CTX))
        override_max = override.get('max_tokens')
        self.max_tokens = int(override_max) if override_max else self.max_tokens
        self.model = model or override.get('model') or default_model
        self.reasoning_level = str(
            reasoning_level or override.get('reasoning') or default_reasoning
        ).lower()
        resolved_key = api_key or override.get('api_key') or OPENAI_API_KEY
        self.base_url = resolved_url
        self._is_ollama = (
            ':11434' in resolved_url
            or 'ollama' in resolved_url.lower()
            or str(resolved_key).lower() == 'ollama'
        )
        self.client = _get_pooled_client(resolved_url, resolved_key)
        self.system_prompt = ''

    @staticmethod
    def clean_control_chars(text: str) -> str:
        return re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text or '')

    def _build_extra_body(self) -> dict:
        extra = {
            'keep_alive': '10m',
            'options': {
                'num_ctx': self.num_ctx,
                'repeat_last_n': 128,
                'repeat_penalty': 1.12,
            },
        }
        # Ollama / Qwen3.5 thinking toggle: disable thinking when reasoning is off
        if self.reasoning_level == 'off':
            extra['think'] = False
        elif self.reasoning_level == 'low':
            extra['think'] = True
        return extra

    def generate(
        self,
        prompt: str,
        schema_model: Type[BaseModel] | None = LLMArticle,
    ):
        """Invoke the LLM and validate structured JSON output; raises on failure."""
        kwargs = {
            'model': self.model,
            'messages': [
                {'role': 'system', 'content': self.system_prompt},
                {'role': 'user', 'content': prompt},
            ],
            'temperature': 0.2,
            'top_p': 0.85,
            'seed': 0,
            'stream': True,
        }
        if self.max_tokens is not None:
            kwargs['max_tokens'] = self.max_tokens
        if self._is_ollama:
            kwargs['extra_body'] = self._build_extra_body()

        if self.reasoning_level in ('low', 'medium'):
            kwargs['reasoning_effort'] = self.reasoning_level
        elif self.reasoning_level == 'off':
            kwargs['reasoning_effort'] = 'none'

        if schema_model is not None:
            kwargs['response_format'] = {
                'type': 'json_schema',
                'json_schema': {
                    'name': schema_model.__name__,
                    'strict': True,
                    'schema': schema_model.model_json_schema(),
                },
            }

        response = self.client.chat.completions.create(**kwargs)
        finish_reason = None
        refusal = None
        if hasattr(response, 'choices'):
            choice = response.choices[0]
            raw_content = choice.message.content
            finish_reason = choice.finish_reason
            refusal = getattr(choice.message, 'refusal', None)
        else:
            chunks = []
            for chunk in response:
                if getattr(chunk, 'choices', None):
                    ch0 = chunk.choices[0]
                    if ch0.finish_reason:
                        finish_reason = ch0.finish_reason
                    delta = getattr(ch0, 'delta', None)
                    if delta is not None:
                        if getattr(delta, 'refusal', None):
                            refusal = delta.refusal
                        if getattr(delta, 'content', None):
                            chunks.append(delta.content)
            raw_content = ''.join(chunks) if chunks else None

        if raw_content is None:
            logger.error(
                'LLM %s returned None content (finish_reason=%s, refusal=%s)',
                self.role_name,
                finish_reason,
                refusal,
            )
            raise ValueError(
                f'LLM {self.role_name} returned empty content (finish_reason={finish_reason})'
            )
        raw_content = self.clean_control_chars(raw_content)
        if not raw_content.strip():
            logger.error(
                'LLM %s returned blank content (finish_reason=%s, usage=%s)',
                self.role_name,
                finish_reason,
                getattr(response, 'usage', None),
            )
        if schema_model is not None:
            return schema_model.model_validate_json(raw_content)
        return raw_content


class FactExtractor(LLM):
    role_name = 'FactExtractor'

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.system_prompt = (
            'Extract key atomic facts, figures, dates, and distinct events from the text. '
            'Return strict JSON matching the schema with a list of facts '
            '(entity, value, timestamp, source, conflict_resolved=false). '
            'For dated events, populate timestamp (e.g. "YYYY-MM-DD", "Month YYYY", or "Month DD, YYYY") '
            'and anchor relative phrases like "yesterday" or "Monday" using the provided Published Date. '
            'For timeless background/context facts (e.g. treaties, capacity, attribution), set timestamp="". '
            'Never emit meta-dates like article publication date, and keep value as a complete statement. '
            'Also populate tldr with a crisp 1-2 sentence factual summary (omitting datelines, bylines, or Published On boilerplate), '
            'and primary_countries with ISO-3166 alpha-2 codes or country names (e.g. ["IL"], ["IN"]) '
            'only for the country/countries the story is primarily about (inferring from leaders/institutions/regions '
            'like Netanyahu -> IL or Kerala -> IN, and ignoring passing-mention comparisons).'
        )


class TimelineReconciler(LLM):
    role_name = 'TimelineReconciler'

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.system_prompt = (
            'You are a meticulous news fact-checker reconciling an existing story timeline with new facts. '
            'Merge duplicate facts, preserve accurate timestamps on dated events (and timestamp="" on timeless context), '
            'and NEVER drop or invent the source URL on any fact. '
            'If a new fact updates or contradicts an older figure/status, keep the latest truth and set conflict_resolved=true.'
        )


class StoryUpdater(LLM):
    role_name = 'StoryUpdater'

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.system_prompt = (
            'You are a news editor maintaining a developing story. '
            'Given Current Story, Numbered Sources ([1], [2], ...), Reconciled Chronological Timeline, '
            'and Background & Context Facts (each tagged with [n] source numbers), '
            'produce an updated headline, a concise 1-2 sentence tldr augmenting the headline with key facts/outcomes, '
            'and a comprehensive, well-structured narrative '
            'that preserves inline [1], [2] citations matching the Numbered Sources list. '
            'Incorporate both dated timeline milestones and undated background context, '
            'reflecting any conflict_resolved=true updates without losing relevant historical context.'
        )


class TldrGenerator(LLM):
    role_name = 'TldrGenerator'
    max_tokens = 128

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.system_prompt = (
            'Write a crisp 1-2 sentence factual TL;DR that augments the headline with the key outcome, '
            'numbers, or actors. Never include datelines, bylines, "Edited by", "Published On", or '
            'markdown headings. Return strict JSON matching the schema.'
        )


class Summarizer(LLM):
    role_name = 'Summarizer'

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.system_prompt = (
            'Write a clear, factual news synthesis based on the provided Numbered Sources ([1], [2], ...). '
            'Cite facts inline in content using bracketed source numbers like [1] or [2] matching the Numbered Sources list. '
            'Return strict JSON with title, tldr (a concise 1-2 sentence summary augmenting the headline with key details), '
            'content, keywords, primary_countries (ISO-3166 alpha-2 codes or '
            'country names for the primary focus countries only, inferring from leaders/institutions/regions '
            'and ignoring passing mentions), and a chronologically ordered facts_timeline '
            'with populated timestamps (YYYY-MM-DD or Month YYYY) for each milestone.'
        )


class DailyBriefGenerator(LLM):
    role_name = 'DailyBriefGenerator'
    max_tokens = 768

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.system_prompt = (
            'You are an executive news editor creating a calm, bird\'s-eye Daily Brief from the provided '
            'corroborated stories. Produce a crisp edition headline and 3 to 5 concise overview bullets '
            'summarizing the most consequential global and regional developments. '
            'Each bullet must include cluster_ids referencing the exact cluster IDs provided. '
            'Stay strictly factual and balanced without sensationalism.'
        )
