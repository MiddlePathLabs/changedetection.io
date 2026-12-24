"""
LLM evaluation orchestration.

Public entry point:
  - evaluate_change(watch, datastore, diff, current_snapshot) — per-change evaluation

Intent resolution: watch.llm_intent → first tag with llm_intent whose AI switch is "on"
                   (see tag_llm_applies_to_watches) → None (no evaluation)
Cache: each complete effective evaluation request is evaluated once for live watches;
non-persisting replay requests bypass live cache and watch state.

Environment variable overrides (take priority over datastore settings):
  LLM_MODEL    — model string (e.g. "gpt-4o-mini", "ollama/llama3.2")
  LLM_API_KEY  — API key for cloud providers
  LLM_API_BASE — base URL for local/custom endpoints (e.g. http://localhost:11434)
  LLM_TIMEOUT       — per-request timeout in seconds (default 300). When set, it
                      applies to every endpoint (a single hard ceiling).
  LLM_LOCAL_TIMEOUT — timeout in seconds for local/self-hosted endpoints (api_base
                      on a private/LAN address); default 1800. Applied automatically
                      unless LLM_TIMEOUT is set. See resolve_llm_timeout().
  LLM_FALLBACK_MODELS   — comma-separated models tried in order when the primary fails
  LLM_FALLBACK_API_KEY  — key for the fallback models (blank: the primary's)
  LLM_FALLBACK_API_BASE — base URL for the fallback models (blank: the primary's)
  LLM_FALLBACK_COOLDOWN — seconds a failed model is skipped before it is tried again (default 300)
"""

import hashlib
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from time import monotonic
from loguru import logger

from changedetectionio.strtobool import strtobool

from . import client as llm_client
from .bm25_trim import trim_to_relevant
from .prompt_builder import (
    build_change_summary_prompt, build_change_summary_system_prompt,
    build_eval_prompt, build_eval_system_prompt,
    build_preview_prompt, build_preview_system_prompt,
    PROMPT_VERSION,
)
from .response_parser import parse_eval_response, parse_preview_response

from changedetectionio.model.LLMSettings import (
    LLMSettings,
    LLM_DEFAULT_MAX_INPUT_CHARS as _DEFAULT_MAX_INPUT_CHARS,
    LLM_DEFAULT_MAX_SUMMARY_TOKENS,
    LLM_DEFAULT_THINKING_BUDGET,  # noqa: F401
)


LLM_OPERATIONS = ('evaluation', 'summary', 'preview', 'restock', 'setup', 'connection_test', 'replay')
WATCH_BUDGET_OPERATIONS = frozenset(('evaluation', 'summary'))
_METRIC_FIELDS = (
    'dispatched_calls', 'input_tokens', 'output_tokens', 'tokens',
    'estimated_cost_usd', 'unknown_usage', 'unknown_cost',
    'cache_lookups', 'cache_hits', 'fail_open', 'budget_skips', 'incomplete',
    'execution_calls', 'execution_seconds', 'execution_max_seconds',
    'provider_attempts', 'retries', 'retried_calls', 'queue_saturation',
)
_FLOAT_METRIC_FIELDS = frozenset(('estimated_cost_usd', 'execution_seconds', 'execution_max_seconds'))
_METRICS_LOCK = Lock()


def _empty_metric_bucket() -> dict:
    return {field: 0.0 if field in _FLOAT_METRIC_FIELDS else 0 for field in _METRIC_FIELDS}


def _normalise_metrics(raw) -> dict:
    metrics = {}
    raw = raw if isinstance(raw, dict) else {}
    for operation in LLM_OPERATIONS:
        bucket = raw.get(operation) if isinstance(raw.get(operation), dict) else {}
        clean = _empty_metric_bucket()
        for field in _METRIC_FIELDS:
            value = bucket.get(field, 0)
            try:
                clean[field] = float(value) if field in _FLOAT_METRIC_FIELDS else int(value)
            except (TypeError, ValueError):
                clean[field] = 0.0 if field in _FLOAT_METRIC_FIELDS else 0
        metrics[operation] = clean
    return metrics


def normalise_llm_metrics(raw) -> dict:
    """Return the bounded, known-operation metric shape for UI consumers."""
    return _normalise_metrics(raw)


def _record_metrics(datastore, operation: str, amounts: dict, watch=None) -> None:
    if operation not in LLM_OPERATIONS or any(field not in _METRIC_FIELDS for field in amounts):
        raise ValueError(f'Unknown LLM metrics: {operation}.{tuple(amounts)}')
    with _METRICS_LOCK:
        with datastore.lock:
            settings = get_llm_settings(datastore)
            metrics = _normalise_metrics(settings.operation_metrics)
            buckets = [metrics[operation]]
            if watch is not None:
                watch_metrics = _normalise_metrics(watch.get('llm_metrics'))
                buckets.append(watch_metrics[operation])
            for bucket in buckets:
                for field, amount in amounts.items():
                    if field == 'execution_max_seconds':
                        bucket[field] = max(bucket[field], amount)
                    else:
                        bucket[field] += amount
            settings.operation_metrics = metrics
            datastore.data['settings']['application']['llm'] = settings.model_dump()
            if watch is not None:
                watch['llm_metrics'] = watch_metrics
            datastore.commit()
        # Watch.commit takes the datastore lock itself; serialize metric saves outside it.
        commit_watch = getattr(watch, 'commit', None)
        if callable(commit_watch):
            commit_watch()


def _record_metric(datastore, operation: str, field: str, amount=1, watch=None) -> None:
    _record_metrics(datastore, operation, {field: amount}, watch=watch)


# Models that failed recently: (model, api_base) -> monotonic() time until which they are skipped while a
# fallback is available. A primary that is down, or whose model is not loaded, would otherwise cost every
# check its full retries / timeout (up to 30 minutes for a local endpoint) before the fallback is reached.
_failed_until: dict = {}
_failed_lock = Lock()


def _fallback_cooldown_seconds() -> int:
    try:
        return max(0, int(os.getenv('LLM_FALLBACK_COOLDOWN', '300')))
    except ValueError:
        return 300


def _cfg_key(cfg: dict) -> tuple:
    return (cfg.get('model') or '', cfg.get('api_base') or '')


# Exceptions that say the model or its server is not available right now (litellm class names, matched along
# the MRO so it works without importing litellm, plus the stdlib ones). Only these put a model on cooldown: a bad
# request (prompt too long for one watch, a parameter it rejects) still falls back for that call, but must not
# divert every other watch away from a primary that is working.
_UNAVAILABLE_ERROR_NAMES = frozenset((
    'APIConnectionError', 'Timeout', 'InternalServerError', 'ServiceUnavailableError', 'RateLimitError',
    'NotFoundError', 'BadGatewayError',
))


def _is_unavailable_error(exc: Exception) -> bool:
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    return any(cls.__name__ in _UNAVAILABLE_ERROR_NAMES for cls in type(exc).__mro__)


def _mark_failed(cfg: dict) -> None:
    cooldown = _fallback_cooldown_seconds()
    if cooldown:
        with _failed_lock:
            _failed_until[_cfg_key(cfg)] = monotonic() + cooldown


def _recently_failed(cfg: dict) -> bool:
    with _failed_lock:
        until = _failed_until.get(_cfg_key(cfg))
        if until is None:
            return False
        if until <= monotonic():
            _failed_until.pop(_cfg_key(cfg), None)
            return False
        return True


def _completion_candidates(llm_cfg: dict, datastore) -> list:
    """The primary config then its fallbacks, with models that failed recently moved to the back (still tried
    last rather than dropped, so a call never fails just because everything was marked down)."""
    candidates = [llm_cfg] + get_llm_fallback_configs(datastore, llm_cfg)
    if len(candidates) == 1:
        return candidates
    healthy = [c for c in candidates if not _recently_failed(c)]
    return healthy + [c for c in candidates if c not in healthy]


def measured_completion(operation: str, datastore, watch=None, isolated: bool = False,
                        llm_cfg: dict | None = None, build=None,
                        **kwargs) -> llm_client.CompletionResult:
    """Measure dispatched completions, including failed calls and retry backoff.

    isolated=True runs the call via completion_isolated() (one-off calls such as the
    settings connection test, which shouldn't leave litellm resident).

    With llm_cfg and build (a function of a config returning the completion() arguments
    that depend on it: model, messages, api_key, api_base, timeout, max_tokens, extra_body),
    a failed call to the primary is tried again on each fallback model in turn (see
    get_llm_fallback_configs). The result's .model says which one answered. The error of
    the last one tried is raised when none did.
    """
    execution = llm_client.CompletionExecution()
    started = monotonic()
    _completion = llm_client.completion_isolated if isolated else llm_client.completion
    try:
        if llm_cfg is None or build is None:
            return _completion(execution=execution, **kwargs)
        candidates = _completion_candidates(llm_cfg, datastore)
        last_error = None
        for i, cfg in enumerate(candidates):
            if i:
                logger.warning(
                    f"LLM {operation}: model {candidates[i - 1].get('model')!r} failed ({last_error}), "
                    f"trying {'fallback' if cfg is not llm_cfg else 'primary'} model {cfg.get('model')!r}"
                )
            elif cfg is not llm_cfg:
                logger.info(f"LLM {operation}: primary model {llm_cfg.get('model')!r} failed recently, "
                            f"going straight to fallback model {cfg.get('model')!r}")
            try:
                result = _completion(execution=execution, **{**kwargs, **build(cfg)})
            except Exception as e:
                last_error = e
                if len(candidates) > 1 and _is_unavailable_error(e):
                    _mark_failed(cfg)
                continue
            if i and cfg is not llm_cfg:
                logger.info(f"LLM {operation}: answered by fallback model {cfg.get('model')!r}")
            with _failed_lock:
                _failed_until.pop(_cfg_key(cfg), None)
            if not result.model:
                from dataclasses import replace
                result = replace(result, model=cfg.get('model') or '')
            return result
        raise last_error
    finally:
        elapsed = monotonic() - started
        if execution.attempts:
            retries = execution.attempts - 1
            _record_metrics(datastore, operation, {
                'execution_calls': 1,
                'execution_seconds': elapsed,
                'execution_max_seconds': elapsed,
                'provider_attempts': execution.attempts,
                'retries': retries,
                'retried_calls': int(retries > 0),
            }, watch=watch)


def record_outcome(operation: str, datastore, watch=None, status: str = '') -> None:
    """Record bounded outcome counters without creating an event ledger."""
    field = {
        'cached': 'cache_hits',
        'fail_open': 'fail_open',
        'budget_exceeded': 'budget_skips',
        'incomplete': 'incomplete',
        'queue_full': 'queue_saturation',
    }.get(status)
    if field:
        _record_metric(datastore, operation, field, watch=watch)


def record_usage(operation: str, datastore, watch, completion_result, model: str = '', cfg: dict = None) -> None:
    """Record one admitted provider call, including providers that omit usage."""
    total = int(getattr(completion_result, 'total_tokens', 0) or 0)
    input_tokens = int(getattr(completion_result, 'input_tokens', 0) or 0)
    output_tokens = int(getattr(completion_result, 'output_tokens', 0) or 0)
    usage_reported = bool(getattr(completion_result, 'usage_reported', False))
    if watch is not None and operation in WATCH_BUDGET_OPERATIONS:
        _check_token_budget(watch, cfg or {}, total)
    if watch is not None:
        watch['llm_last_tokens_used'] = total
    if total > 0:
        accumulate_global_tokens(
            datastore, total, input_tokens=input_tokens,
            output_tokens=output_tokens, model=model,
        )
    amounts = {
        'input_tokens': input_tokens, 'output_tokens': output_tokens, 'tokens': total,
    }
    if not usage_reported:
        amounts['unknown_usage'] = 1
    estimated_cost = estimate_cost_usd(model, input_tokens, output_tokens)
    if not usage_reported or estimated_cost is None:
        amounts['unknown_cost'] = 1
    elif estimated_cost:
        amounts['estimated_cost_usd'] = estimated_cost
    _record_metrics(datastore, operation, amounts, watch=watch)


def admit(operation: str, watch, datastore, cfg: dict = None) -> bool:
    """Atomically apply the shared soft-budget policy before a paid dispatch."""
    if operation not in LLM_OPERATIONS:
        raise ValueError(f'Unknown LLM operation: {operation}')
    cfg = cfg or get_llm_config(datastore) or {}
    if is_global_token_budget_exceeded(datastore):
        _record_metric(datastore, operation, 'budget_skips', watch=watch)
        return False
    if operation in WATCH_BUDGET_OPERATIONS and watch is not None and not _check_token_budget(watch, cfg):
        _record_metric(datastore, operation, 'budget_skips', watch=watch)
        return False
    _record_metric(datastore, operation, 'dispatched_calls', watch=watch)
    return True


def is_llm_features_disabled() -> bool:
    """True when the LLM_FEATURES_DISABLED env var is set to a truthy value."""
    return bool(strtobool(os.getenv('LLM_FEATURES_DISABLED', '')))


def get_llm_settings(datastore) -> LLMSettings:
    """Hydrate the LLM config dict at settings.application.llm into a validated model.

    Returns a default-constructed LLMSettings when the dict is missing or empty —
    callers never have to None-check the result. The storage layer remains a plain
    dict; this is only the validation/typing layer for reads.
    """
    cfg = datastore.data.get('settings', {}).get('application', {}).get('llm') or {}
    return LLMSettings.model_validate(cfg)


def _get_max_input_chars(datastore) -> int:
    """Max input characters to send to the LLM. Resolution: env var → datastore → 100,000.
    Always returns at least 1 — unlimited is not permitted.
    """
    env_val = os.getenv('LLM_MAX_INPUT_CHARS', '').strip()
    if env_val.isdigit() and int(env_val) > 0:
        return int(env_val)
    stored = get_llm_settings(datastore).max_input_chars
    if stored and stored > 0:
        return stored
    return _DEFAULT_MAX_INPUT_CHARS


class LLMInputTooLargeError(Exception):
    pass


def _check_input_size(text: str, max_chars: int) -> None:
    """Raise LLMInputTooLargeError if text exceeds max_chars."""
    if len(text) > max_chars:
        raise LLMInputTooLargeError(
            f"Change too large for AI summary ({len(text):,} chars, limit {max_chars:,})"
        )


# Gemini models whose thinking cannot be switched off (thinkingBudget=0 is rejected).
_GEMINI_CANNOT_DISABLE_THINKING = ('gemini-2.5-pro', 'gemini-3')


_DIFF_TRIM_MARKER = '\n[... diff truncated to fit the AI input limit ...]'


def fit_diff_to_budget(diff: str, max_chars: int) -> str:
    """Shrink a diff to max_chars instead of refusing it.

    Refusing (LLMInputTooLargeError) meant the very changes most worth a second look - big
    page rewrites - silently skipped intent filtering and got no summary at all. Unchanged
    context lines go first since they carry the least signal; if the +/- lines alone still
    don't fit, the tail is cut and marked so the model knows it is looking at a partial diff.
    """
    if len(diff) <= max_chars:
        return diff
    changed = [ln for ln in diff.splitlines() if ln.startswith(('+', '-', '~', '@@', '==='))]
    trimmed = '\n'.join(changed)
    if len(trimmed) <= max_chars:
        return trimmed
    keep = max(0, max_chars - len(_DIFF_TRIM_MARKER))
    cut = trimmed.rfind('\n', 0, keep)
    return trimmed[:cut if cut > 0 else keep] + _DIFF_TRIM_MARKER


def fit_diff_to_budget_with_coverage(diff: str, max_chars: int) -> tuple[str, bool]:
    """Return the fitted diff plus whether any source content was omitted."""
    fitted = fit_diff_to_budget(diff, max_chars)
    return fitted, fitted != diff


def _thinking_extra_body(model: str, budget: int, llm_cfg: dict | None = None) -> dict | None:
    """Return litellm extra_body to control thinking for models that support it.

    Self-hosted servers (Ollama, OpenAI-compatible: llama.cpp, vLLM, LM Studio) take no per-request budget, only
    on/off, so that's its own opt-in (local_thinking_off, #4638). Not the budget: it defaults to Off, following it
    would switch thinking off for every existing self-hosted user.

    The `thinkingConfig.thinkingBudget` payload is Gemini-specific (Anthropic and
    OpenAI reasoning models use different parameters), so we gate on the gemini/
    provider prefix first, then defer to litellm's model registry for the actual
    "does this model think?" decision. That picks up new Gemini variants and
    rolling aliases (`gemini-flash-latest`, etc.) as litellm's registry tracks
    them, without us hardcoding model names here.

    Gemini 3 and newer take a level instead of a budget. reasoning_effort is litellm's name for it, it picks the
    nearest level that the model has ('none' is 'minimal' or 'low', these can't be switched off completely).

    Claude 5.x thinks by default and has no token budget any more (budget_tokens is a 400), so for Anthropic
    only Off (0) does anything: thinking={'type': 'disabled'} on Haiku/Sonnet 5.x, or 'between_tools' on
    Sonnet 5.5 which rejects 'disabled'. Left alone: Opus 5 (with thinking disabled it can leak <thinking>
    tags into the answer), Opus 5.5 / Fable (thinking can't be switched off) and 4.x (no thinking unless asked).
    client.completion() lifts 'thinking' and 'reasoning_effort' out of extra_body, they are not body fields.
    """
    llm_cfg = llm_cfg or {}
    if llm_cfg.get('local_thinking_off'):
        if llm_cfg.get('provider_kind') == 'ollama':
            return {'think': False}
        if llm_cfg.get('provider_kind') == 'openai_compatible':
            return {'chat_template_kwargs': {'enable_thinking': False}}
    if model.startswith('claude') or model.startswith('anthropic/'):
        if budget or not any(k in model.lower() for k in ('haiku-5', 'sonnet-5')):
            return None
        # litellm's registry has no flag for which models take 'between_tools'
        if 'sonnet-5-5' in model.lower():
            return {'thinking': {'type': 'between_tools'}}
        try:
            import litellm
            info = litellm.get_model_info(model)
            if not info.get('supports_adaptive_thinking') or info.get('thinking_always_on'):
                return None
        except Exception:
            return None
        return {'thinking': {'type': 'disabled'}}
    if not model.startswith('gemini/'):
        return None
    if llm_client.is_gemini_3_or_newer(model):
        if not budget:
            return {'reasoning_effort': 'none'}
        return {'reasoning_effort': 'low' if budget <= 1024 else 'medium'}
    if 'flash-lite' in model.lower():
        return None
    if budget <= 0 and any(k in model.lower() for k in _GEMINI_CANNOT_DISABLE_THINKING):
        # These reject thinkingBudget=0 with a 400. The client would strip it and retry,
        # so skip the wasted round trip; they get reasoning headroom via _is_reasoning_model.
        return None
    try:
        import litellm
        if not litellm.get_model_info(model).get('supports_reasoning'):
            return None
    except Exception:
        # Unknown model or registry lookup failed — skip the thinking config
        # rather than guess. Worst case: thinking stays at the provider default.
        return None
    return {'generationConfig': {'thinkingConfig': {'thinkingBudget': budget}}}


def _cached_system(text: str, model: str = '') -> dict:
    """Wrap a system prompt, adding Anthropic prompt-caching headers only for Anthropic models.
    Gemini and other providers have their own caching APIs that break when they receive
    cache_control, so we only apply it where it's supported.
    """
    is_anthropic = model.startswith('claude') or model.startswith('anthropic/')
    if is_anthropic:
        return {'role': 'system', 'content': [{'type': 'text', 'text': text, 'cache_control': {'type': 'ephemeral'}}]}
    return {'role': 'system', 'content': text}


def chat_completion_args(system_prompt: str, user_prompt: str, base_max_tokens: int, thinking_budget: int):
    """build= for measured_completion(): the completion() arguments of a system + user prompt call that
    depend on which model config answers it (prompt caching, thinking switch, token multiplier, timeout).
    Called once per config, so a fallback model gets its own rather than the primary's."""
    def build(cfg: dict) -> dict:
        return dict(
            model=cfg['model'],
            messages=[
                _cached_system(system_prompt, model=cfg['model']),
                {'role': 'user', 'content': user_prompt},
            ],
            api_key=cfg.get('api_key'),
            api_base=cfg.get('api_base'),
            timeout=resolve_llm_timeout(cfg),
            max_tokens=apply_local_token_multiplier(base_max_tokens, cfg),
            extra_body=_thinking_extra_body(cfg['model'], thinking_budget, cfg),
        )
    return build


# Output-token cap for the JSON-returning calls (intent eval, preview).
# Mirrors client.py's _MAX_COMPLETION_TOKENS so the multiplier helper has a base value
# to scale; cloud-LLM users hit this default unmodified, preserving prior cost defaults.
JSON_RESPONSE_MAX_TOKENS = 400

# Default prompt used when the user hasn't configured llm_change_summary.
# This owns the OUTPUT FORMAT (structure, sections, style, language). The system prompt
# in prompt_builder.build_change_summary_system_prompt() only covers how to READ the diff.
# Users can replace this entirely (e.g. "Just tell me the new timestamp.") without
# fighting hard-coded structure rules from the system prompt.
DEFAULT_CHANGE_SUMMARY_PROMPT = (
    "Describe what changed in plain English using these sections, in this fixed order — "
    "omit a section entirely if there is nothing to report for it:\n"
    "  Added: ...\n"
    "  Changed: ...\n"
    "  Removed: ...\n"
    "The Removed section MUST always be last. Never place removals before additions or changes.\n\n"
    "List items as bullet points with key details for each one. Be considerate of the style "
    "of content you are summarising and adjust your report accordingly.\n"
    "Do not list standalone timestamps like '3 hours ago', 'Yesterday', '2 minutes ago' as added "
    "or removed items — they are not meaningful content changes.\n"
    "For content-heavy pages (news, listings, feeds): quote or paraphrase the specific new "
    "headlines, items, or entries that were added — do not collapse them into vague phrases "
    "like 'new articles were added' or 'section was expanded'.\n"
    "For large blocks of new text (full articles, documents, long paragraphs): briefly summarise "
    "the substance in 1-2 sentences capturing the key point — do not just repeat the title.\n\n"
    "Do not quote non-English text verbatim; translate and summarise all content into English. "
    "Do not give partial listings such as 'Examples include:', always be thorough."
)

# How a watch's or tag's llm_change_summary combines with the prompt it inherits.
# 'replace' is the default and the historical behaviour; 'append' lets a watch add a line
# or two to the inherited prompt instead of holding a full private copy of it, so later
# edits to the global prompt still reach that watch. Re #4251.
LLM_PROMPT_MODE_REPLACE = 'replace'
LLM_PROMPT_MODE_APPEND = 'append'


def _summary_max_tokens(diff: str, max_cap: int = LLM_DEFAULT_MAX_SUMMARY_TOKENS) -> int:
    """Scale completion tokens to diff size: floor 400, ~1 token per 4 chars, ceiling max_cap."""
    return max(400, min(len(diff) // 4, max_cap))


# Models that emit chain-of-thought before the answer, on any provider. Reasoning tokens are
# billed and counted against max_tokens, so these need headroom or the answer never lands.
# Kept in step with client._NO_TEMPERATURE_MODEL_KEYWORDS - reasoning is what drives both.
REASONING_MODEL_KEYWORDS = (
    'o1', 'o3', 'o4', 'gpt-5', 'thinking-exp',
    # Reasoning-by-default families on other providers / aggregators (OpenRouter, DeepSeek,
    # Groq, xAI, Mistral...). Their answer lands after the chain-of-thought, same problem.
    'deepseek-r1', 'deepseek-reasoner', 'qwq', 'qwen3', 'magistral', 'grok-3-mini', 'grok-4',
    'gpt-oss', 'gemini-2.5-pro', 'gemini-3',
    'haiku-5', 'sonnet-5', 'opus-5', 'fable-5',
)

# Older Claude families only reason when extended thinking is requested.
# Claude 5.x and Fable are handled by the keywords above.
_REASONING_OPT_IN_ONLY_PREFIXES = ('claude', 'anthropic/', 'bedrock/anthropic', 'vertex_ai/claude')


def _is_reasoning_model(model: str) -> bool:
    """Does this model spend output tokens on reasoning before answering?

    Keyword list first (fast, covers aliases litellm doesn't know), then litellm's model
    registry so newly released reasoning models are picked up without a code change. The
    registry is read directly rather than via litellm.supports_reasoning(), which prints a
    provider-list banner to stdout for every model it can't place (Ollama, custom endpoints).
    """
    m = (model or '').lower()
    if not m:
        return False
    if any(k in m for k in REASONING_MODEL_KEYWORDS):
        return True
    # Gemini 3 and newer think even at their lowest level, also under the names without a number (gemini-flash-latest)
    if llm_client.is_gemini_3_or_newer(m):
        return True
    if m.startswith(_REASONING_OPT_IN_ONLY_PREFIXES):
        return False
    try:
        import litellm
        registry = getattr(litellm, 'model_cost', None) or {}
        candidates = [model, m]
        if '/' in m:
            candidates.append(m.split('/', 1)[1])
        for name in candidates:
            info = registry.get(name)
            if isinstance(info, dict) and info.get('supports_reasoning'):
                return True
    except Exception:
        pass
    return False


def _is_self_hosted_config(llm_cfg: dict) -> bool:
    """Ollama / OpenAI-compatible / anything on a LAN address.

    provider_kind is only set by the settings UI. When the model comes from LLM_MODEL /
    LLM_API_BASE env vars there is no provider_kind, so an env-configured Ollama used to get
    none of the headroom its reasoning models need - fall back to the model prefix and the
    api_base host.
    """
    if llm_cfg.get('provider_kind') in ('ollama', 'openai_compatible'):
        return True
    if (llm_cfg.get('model') or '').lower().startswith(('ollama/', 'ollama_chat/')):
        return True
    return _is_local_llm_endpoint(llm_cfg)


def apply_local_token_multiplier(base_max_tokens: int, llm_cfg: dict) -> int:
    """
    Scale max_tokens for endpoints that commonly serve reasoning models
    (Ollama — self-hosted or ollama.com cloud — and OpenAI-compatible servers like
    vLLM, LM Studio, llama.cpp).

    Reasoning models (Qwen3, DeepSeek-R1, Gemma 3, etc.) emit chain-of-thought into
    `message.reasoning_content` BEFORE the final answer lands in `message.content`.
    Without enough headroom the request truncates mid-thought (`finish_reason='length'`
    or `'stop'` with empty content) and the answer never lands — callers see an empty
    string and silently fall through to safe defaults, hiding the problem.

    Cloud providers with stable, non-reasoning defaults (OpenAI, Anthropic, Gemini 2.x,
    OpenRouter) keep their original tight caps so existing users see no behavior or
    cost change. Ollama / OpenAI-compatible users can dial the multiplier down to 1x
    in Settings → AI → Provider if they want to keep costs tight on a paid endpoint.

    Activated when `llm_cfg['provider_kind']` is `'ollama'` or `'openai_compatible'`, OR
    when the model itself is a known reasoning model on any provider.

    That second case was missing and it broke gpt-5 completely. The "cloud providers have
    non-reasoning defaults" assumption above held for gpt-4o and friends, but gpt-5 reasons
    by default: with the tight 400 cap it spent all 400 tokens on reasoning
    (`completion_tokens_details.reasoning_tokens == 400`), returned content='' with
    finish_reason='length', and still billed for the call. Every summary was empty and every
    summary cost money. What decides whether headroom is needed is whether the MODEL reasons,
    not whether the ENDPOINT is local.

    Multiplier defaults to 5x and is user-configurable in Settings → AI → Provider.
    """
    llm_cfg = llm_cfg or {}
    if not _is_self_hosted_config(llm_cfg) and not _is_reasoning_model(llm_cfg.get('model')):
        return base_max_tokens
    try:
        multiplier = int(llm_cfg.get('local_token_multiplier') or 5)
    except (TypeError, ValueError):
        multiplier = 5
    # Clamp to the same 1-20 range the form enforces. Defense-in-depth against
    # corrupted datastore values that bypassed form validation (manual JSON edits,
    # future migrations, plugins): a runaway multiplier could otherwise produce
    # absurdly large max_tokens caps and exhaust local-endpoint memory.
    multiplier = max(1, min(multiplier, 20))
    return base_max_tokens * multiplier


def _is_local_llm_endpoint(llm_cfg: dict) -> bool:
    """
    True when the configured `api_base` points at an IANA-restricted host
    (private / loopback / link-local / reserved) — i.e. a local or LAN
    self-hosted LLM (Ollama, vLLM, LM Studio, llama.cpp, ...).

    Detection is purely by the api_base host, reusing the same IANA check the
    SSRF guard uses (is_private_hostname). Because it resolves DNS, docker
    service names (`http://ollama:11434`), `host.docker.internal`, and bare LAN
    IPs are all recognised. No api_base (cloud providers) → False.
    """
    return llm_client.is_local_llm_endpoint((llm_cfg or {}).get('api_base') or '')


def resolve_llm_timeout(llm_cfg: dict) -> int:
    """
    Per-request timeout (seconds) for an LLM call.

    Cloud providers get client.DEFAULT_TIMEOUT (300s, tunable via LLM_TIMEOUT).
    Local / self-hosted endpoints run on modest hardware and can spend many minutes
    on prompt prefill before the first token, so a 300s cap trips prematurely
    (issue #4225). When the api_base host is IANA-restricted (see
    _is_local_llm_endpoint) we grant client.DEFAULT_LOCAL_TIMEOUT (1800s, tunable
    via LLM_LOCAL_TIMEOUT) — mirroring how Hermes relaxes its timeouts for local
    endpoints. An explicit LLM_TIMEOUT always wins, even for local endpoints, for
    operators who want a single hard ceiling regardless.
    """
    if os.getenv('LLM_TIMEOUT', '').strip():
        return llm_client.DEFAULT_TIMEOUT
    if _is_local_llm_endpoint(llm_cfg):
        return llm_client.DEFAULT_LOCAL_TIMEOUT
    return llm_client.DEFAULT_TIMEOUT


# ---------------------------------------------------------------------------
# Intent resolution
# ---------------------------------------------------------------------------

# A group/tag has exactly one AI control (`llm_backend_profile`), and it is ternary:
#
#   True  — AI on for every watch in the group, using the group's AI settings
#           (llm_intent / llm_change_summary cascade down to the watches)
#   False — AI off for every watch in the group; its prompts are stored but never used
#   None  — the group has no opinion: each watch's own AI switch and prompts apply
#
# On a *watch* the same key is a plain bool (on/off, default on). One control per level, so
# there is nothing to reconcile between an "override?" flag and an "enabled?" flag.
def tag_llm_decision(tag):
    """This group's AI decision: True (on, use its settings), False (off), or None (no opinion)."""
    if not tag:
        return None
    value = tag.get('llm_backend_profile')
    return None if value is None else bool(value)


def tag_llm_applies_to_watches(tag) -> bool:
    """True when this group hands its AI settings down to its watches.

    Only the "on" state does that: a group set to "off" suppresses AI for its watches rather
    than lending them prompts, and a group with no opinion leaves them alone entirely. This is
    the single gate behind both the evaluator cascade and the watch edit page's
    "From group ..." placeholder.
    """
    return tag_llm_decision(tag) is True


def _watch_tags(watch, datastore):
    """Yield this watch's tag dicts, in the watch's own tag order, skipping unknown UUIDs."""
    for tag_uuid in watch.get('tags', []):
        tag = datastore.data['settings']['application'].get('tags', {}).get(tag_uuid)
        if tag:
            yield tag


def _tags_applying_llm(watch, datastore):
    """Yield this watch's groups, in order, that hand their AI settings to their watches."""
    for tag in _watch_tags(watch, datastore):
        if tag_llm_applies_to_watches(tag):
            yield tag


def llm_enabled_for_watch(watch, datastore) -> tuple[bool, str]:
    """Is automatic AI evaluation switched on for this watch? Returns (enabled, source).

    See #4204 — users with hundreds of watches want AI on only a select few.

    A group with an opinion decides for all of its watches ("the group setting overrides any
    watch on/off"), so the first such group wins over the watch's own switch; groups set to
    "leave it to each watch" are skipped. With no group deciding, the watch decides — and a
    missing key means on, so watches predating this switch keep working.

    Only gates *automatic* spend (the worker's intent/summary passes and the restock AI
    plugin). Explicit user actions — the diff page "Summary" button, the intent preview —
    stay available, since those cost tokens only when someone deliberately clicks.
    """
    for tag in _watch_tags(watch, datastore):
        decision = tag_llm_decision(tag)
        if decision is not None:
            return decision, tag.get('title', 'tag')
    return bool(watch.get('llm_backend_profile', True)), 'watch'


def resolve_llm_field(watch, datastore, field: str) -> tuple[str, str]:
    """
    Generic cascade resolver for any LLM per-watch field.
    Returns (value, source) where source is 'watch' or tag title.
    Returns ('', '') if not set anywhere.
    """
    value = (watch.get(field) or '').strip()
    if value:
        return value, 'watch'

    for tag in _tags_applying_llm(watch, datastore):
        tag_value = (tag.get(field) or '').strip()
        if tag_value:
            return tag_value, tag.get('title', 'tag')

    return '', ''


def resolve_intent(watch, datastore) -> tuple[str, str]:
    """
    Return (intent, source) where source is 'watch' or tag title.
    Returns ('', '') if no intent is configured anywhere.
    """
    intent = (watch.get('llm_intent') or '').strip()
    if intent:
        return intent, 'watch'

    for tag in _tags_applying_llm(watch, datastore):
        tag_intent = (tag.get('llm_intent') or '').strip()
        if tag_intent:
            return tag_intent, tag.get('title', 'tag')

    return '', ''


# ---------------------------------------------------------------------------
# LLM config helper
# ---------------------------------------------------------------------------

def get_llm_config(datastore) -> dict | None:
    """
    Return LLM config dict or None if not configured.

    Resolution order (first non-empty model wins):
      1. Environment variables: LLM_MODEL, LLM_API_KEY, LLM_API_BASE
      2. Datastore settings (set via UI)
    """
    if is_llm_features_disabled():
        return None
    # 1. Environment variable override
    env_model = os.getenv('LLM_MODEL', '').strip()
    if env_model:
        return {
            'model': env_model,
            'api_key': os.getenv('LLM_API_KEY', '').strip(),
            'api_base': os.getenv('LLM_API_BASE', '').strip(),
        }

    # 2. Datastore settings
    cfg = datastore.data['settings']['application'].get('llm') or {}
    if not cfg.get('model'):
        return None
    return cfg


def _parse_fallback_models(value) -> list:
    """Fallback model names from a list, or a comma / newline separated string. Blanks and repeats dropped."""
    if isinstance(value, str):
        value = value.replace('\n', ',').split(',')
    models = []
    for name in value or []:
        name = (name or '').strip()
        if name and name not in models:
            models.append(name)
    return models


def _model_provider(model) -> str:
    """The provider litellm routes a model string to, as far as choosing which key it may get: the prefix
    ('anthropic/...', 'gemini/...', 'ollama/...'), else claude* is Anthropic and anything else bare is OpenAI."""
    model = (model or '').strip().lower()
    if '/' in model:
        return model.split('/', 1)[0]
    if model.startswith('claude'):
        return 'anthropic'
    return 'openai'


def _infer_provider_kind(model: str, api_base: str, primary: dict) -> str:
    """provider_kind for a fallback (drives the token multiplier and the local thinking switch). Same server as
    the primary: the primary's. Otherwise from the model prefix: ollama/ is Ollama, openai/ on a custom base is
    an OpenAI-compatible server."""
    if (api_base or '') == (primary.get('api_base') or ''):
        return primary.get('provider_kind') or ''
    if model.startswith('ollama/') or model.startswith('ollama_chat/'):
        return 'ollama'
    if model.startswith('openai/') and api_base:
        return 'openai_compatible'
    return ''


def get_llm_fallback_configs(datastore, primary: dict | None = None) -> list:
    """The fallback configs tried in order when a call to the primary model fails, [] when there are none.

    From LLM_FALLBACK_MODELS (comma separated) with LLM_FALLBACK_API_KEY / LLM_FALLBACK_API_BASE when the
    primary comes from the environment, otherwise from Settings > AI (fallback_models, fallback_api_key,
    fallback_api_base). A blank fallback key or base means the primary's: the usual case is another model on
    the same server (the primary model is not loaded, another one is). The primary model itself is never
    repeated as a fallback.
    """
    primary = primary if primary is not None else get_llm_config(datastore)
    if not primary or not primary.get('model'):
        return []
    if llm_configured_via_env():
        models = _parse_fallback_models(os.getenv('LLM_FALLBACK_MODELS', ''))
        api_key = os.getenv('LLM_FALLBACK_API_KEY', '').strip()
        api_base = os.getenv('LLM_FALLBACK_API_BASE', '').strip()
    else:
        stored = datastore.data['settings']['application'].get('llm') or {}
        models = _parse_fallback_models(stored.get('fallback_models'))
        api_key = (stored.get('fallback_api_key') or '').strip()
        api_base = (stored.get('fallback_api_base') or '').strip()
    primary_base = primary.get('api_base') or ''
    base = api_base or primary_base
    configs = []
    for model in models:
        if model == primary.get('model') and base == primary_base:
            continue
        # A key belongs to its server and provider: the primary's is only reused for another model on the
        # same server through the same provider (an Anthropic key must never be sent to OpenAI)
        key = api_key or (primary.get('api_key') or ''
                          if base == primary_base and _model_provider(model) == _model_provider(primary.get('model'))
                          else '')
        configs.append({
            **{k: primary[k] for k in ('local_token_multiplier', 'local_thinking_off') if k in primary},
            'model': model,
            'api_key': key,
            'api_base': base,
            'provider_kind': _infer_provider_kind(model, base, primary),
        })
    return configs


def llm_configured_via_env() -> bool:
    """True when LLM config comes from environment variables, not the UI."""
    if is_llm_features_disabled():
        return False
    return bool(os.getenv('LLM_MODEL', '').strip())


def _runtime_llm_config(datastore) -> dict | None:
    """
    Runtime gate used by every LLM entry point in this module (and the restock
    fallback). Returns the resolved config dict only when both:
      - the master 'llm_enabled' toggle is on (default True)
      - a provider+model is actually configured

    When the toggle is off but a config exists, logs a debug message and returns
    None so callers fall through their existing "not configured" early-return path.

    The settings UI deliberately still calls get_llm_config() directly so the
    "AI / LLM configured: ..." badge keeps showing the saved provider even while
    the toggle is off.
    """
    cfg = get_llm_config(datastore)
    if not get_llm_settings(datastore).enabled:
        if cfg:
            logger.debug("LLM features disabled via settings (enabled=False) — skipping LLM lookup")
        return None
    return cfg


# ---------------------------------------------------------------------------
# Global monthly token budget
# ---------------------------------------------------------------------------

def _get_month_key() -> str:
    """Returns 'YYYY-MM' for the current UTC month."""
    return datetime.now(timezone.utc).strftime("%Y-%m")


def get_global_token_budget_month(datastore=None) -> int:
    """
    Monthly token budget ceiling. Resolution order:
      1. LLM_TOKEN_BUDGET_MONTH env var (takes priority, makes field read-only in UI)
      2. datastore settings (set via UI)
    Returns 0 (no limit) if not set anywhere.
    """
    try:
        env_val = int(os.getenv('LLM_TOKEN_BUDGET_MONTH', '0'))
        if env_val > 0:
            return env_val
    except (ValueError, TypeError):
        pass
    if datastore is not None:
        try:
            stored = datastore.data['settings']['application'].get('llm') or {}
            val = int(stored.get('token_budget_month') or 0)
            return max(0, val)
        except (ValueError, TypeError):
            pass
    return 0


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Return a priced estimate, or ``None`` when the model/usage is unknown."""
    if not model:
        return None
    if not input_tokens and not output_tokens:
        return 0.0
    try:
        import litellm

        model_name = str(model)
        candidates = {model_name, model_name.split('/', 1)[-1]}
        if not any(candidate in litellm.model_cost for candidate in candidates):
            return None
        from litellm.cost_calculator import cost_per_token
        prompt_cost, completion_cost = cost_per_token(
            model=model_name,
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
        )
        return float(prompt_cost + completion_cost)
    except Exception:
        return None


def _estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """
    Return estimated cost in USD using litellm's pricing database.
    Returns 0.0 for unknown models (local/Ollama/custom endpoints).
    Never raises — cost estimation is best-effort.
    """
    return estimate_cost_usd(model, input_tokens, output_tokens) or 0.0


def accumulate_global_tokens(datastore, tokens: int,
                              input_tokens: int = 0, output_tokens: int = 0,
                              model: str = '', cost_usd: float = None) -> None:
    """
    Add *tokens* to both the all-time and this-month global counters.
    When input_tokens / output_tokens / model are supplied the estimated
    USD cost is accumulated alongside the token counts.
    cost_usd, when given, is used as-is instead of the estimate - callers that
    don't use litellm pass their own, as the estimate imports litellm's pricing.
    Resets monthly counters automatically on month rollover.

    These counters live at datastore.data['settings']['application']['llm']
    and are intentionally read-only from the API/form side — they are only
    ever written here, in a controlled way.
    """
    if tokens <= 0:
        return

    current_month = _get_month_key()
    cost = cost_usd if cost_usd is not None else _estimate_cost_usd(model, input_tokens, output_tokens)

    with datastore.lock:
        settings = get_llm_settings(datastore)

        # Month rollover: reset monthly counters
        if settings.tokens_month_key != current_month:
            settings.tokens_this_month = 0
            settings.cost_usd_this_month = 0.0
            settings.tokens_month_key = current_month

        settings.tokens_total_cumulative += tokens
        settings.tokens_this_month += tokens
        settings.cost_usd_total_cumulative += cost
        settings.cost_usd_this_month += cost

        # Round-trip through model_dump so storage stays a plain dict and the schema
        # contract (extra='forbid', type coercion) is re-enforced on every write.
        datastore.data['settings']['application']['llm'] = settings.model_dump()
        datastore.commit()


def is_global_token_budget_exceeded(datastore) -> bool:
    """
    Returns True when a monthly token budget is configured (via
    LLM_TOKEN_BUDGET_MONTH) and the current month's usage has reached
    or exceeded that budget.
    """
    budget = get_global_token_budget_month(datastore)
    if not budget:
        return False

    llm_cfg = datastore.data['settings']['application'].get('llm') or {}
    if llm_cfg.get('tokens_month_key') != _get_month_key():
        # Counter hasn't been updated yet this month → zero usage
        return False

    return (llm_cfg.get('tokens_this_month') or 0) >= budget


# ---------------------------------------------------------------------------
# Per-watch token budget
# ---------------------------------------------------------------------------

def _check_token_budget(watch, cfg, tokens_this_call: int = 0) -> bool:
    """
    Per-watch per-period token cap.

    Period is currently month (matches the global counter rollover); the field
    name `max_tokens_per_count_period` is period-agnostic so a configurable
    day/week/month can land later without renaming storage.

    On non-zero tokens_this_call:
      - rolls over watch['llm_tokens_this_period'] if a new period started
      - increments the per-period counter
      - also increments the existing lifetime counter (UI stat, unchanged)
    Returns False once the per-period counter reaches max_tokens_per_count_period
    so subsequent evaluate_change calls bail out for this watch until rollover.

    Evaluation and summary calls gate on this value; global-only operations,
    including replay, never consume the per-watch period counter.
    """
    if tokens_this_call > 0:
        current_period = _get_month_key()
        # Rollover: new period zeroes the per-period counter
        if watch.get('llm_tokens_period_key') != current_period:
            watch['llm_tokens_this_period'] = 0
            watch['llm_tokens_period_key'] = current_period
        watch['llm_tokens_this_period'] = (watch.get('llm_tokens_this_period') or 0) + tokens_this_call
        # Informational lifetime counter (UI shows this; not used for the cap)
        watch['llm_tokens_used_cumulative'] = (watch.get('llm_tokens_used_cumulative') or 0) + tokens_this_call

    max_per_period = int(cfg.get('max_tokens_per_count_period') or 0)
    if max_per_period:
        # Pre-flight (tokens_this_call=0) and post-call paths both read the
        # same counter — but a stale period key means "no usage yet this period".
        if watch.get('llm_tokens_period_key') == _get_month_key():
            total = watch.get('llm_tokens_this_period') or 0
            if total >= max_per_period:
                logger.warning(
                    f"LLM per-period token budget exceeded for {watch.get('uuid')}: "
                    f"{total} tokens >= limit {max_per_period}"
                )
                return False

    return True


# ---------------------------------------------------------------------------
# AI Change Summary — human-readable description of what changed
# ---------------------------------------------------------------------------

def _first_tag_with_field(watch, datastore, field: str):
    """Return (value, tag) for the first linked tag with a non-empty `field`, else ('', None).

    Same first-match-wins order as resolve_llm_field() (so only groups opted in via
    tag_llm_applies_to_watches() count); this variant also hands back the tag itself so
    the caller can read sibling keys such as the prompt mode.
    """
    for tag in _tags_applying_llm(watch, datastore):
        value = (tag.get(field) or '').strip()
        if value:
            return value, tag
    return '', None


def _apply_prompt_layer(inherited: str, value: str, mode: str) -> str:
    """Fold one cascade level's prompt onto what it inherited.

    'append' keeps the inherited prompt and adds `value` after it, so a watch can add a
    sentence or two without pinning a private copy of the prompt above it (see #4251).
    Anything else replaces, which is the historical behaviour and stays the default.
    """
    if not value:
        return inherited
    if mode == LLM_PROMPT_MODE_APPEND and inherited:
        return f"{inherited}\n\n{value}"
    return value


def get_effective_summary_prompt(watch, datastore) -> str:
    """Return the prompt that summarise_change will use.

    Cascade: hardcoded fallback → global settings default → tag → watch. Each level with a
    value either replaces what it inherited or appends to it, per its own
    `llm_change_summary_mode`. With every level left on the default 'replace' this reduces
    to the original watch → tag → global → hardcoded first-non-empty-wins behaviour.
    """
    prompt = get_llm_settings(datastore).change_summary_default.strip() or DEFAULT_CHANGE_SUMMARY_PROMPT

    tag_value, tag = _first_tag_with_field(watch, datastore, 'llm_change_summary')
    if tag_value:
        prompt = _apply_prompt_layer(prompt, tag_value, tag.get('llm_change_summary_mode'))

    watch_value = (watch.get('llm_change_summary') or '').strip()
    if watch_value:
        prompt = _apply_prompt_layer(prompt, watch_value, watch.get('llm_change_summary_mode'))

    return prompt


def compute_summary_cache_key(diff_text: str, prompt: str) -> str:
    """Stable 16-char hex key for a (diff, prompt) pair.  Stored alongside the summary file."""
    h = hashlib.md5()
    h.update(diff_text.encode('utf-8', errors='replace'))
    h.update(b'\x00')
    h.update(prompt.encode('utf-8', errors='replace'))
    return h.hexdigest()[:16]


@dataclass(frozen=True)
class DiffPrefs:
    """
    User-facing diff display preferences. Part of the LLM summary cache key so
    that toggling a preference produces a fresh summary.

    Field defaults are the single source of truth — the UI query-arg defaults in
    diff.py's from_request_args() and the worker pre-cache's bare DiffPrefs()
    both rely on these.
    """
    all_changes:       bool = False
    ignore_whitespace: bool = False
    show_removed:      bool = True
    show_added:        bool = True

    @classmethod
    def from_request_args(cls, args) -> 'DiffPrefs':
        """Parse from a Flask request.args (or any .get(key, default)-shaped mapping)."""
        return cls(
            all_changes       = args.get('all_changes', '0') == '1',
            ignore_whitespace = args.get('ignore_whitespace', '0') == '1',
            show_removed      = args.get('removed', '1') == '1',
            show_added        = args.get('added', '1') == '1',
        )

    def cache_key_suffix(self) -> str:
        return (
            f'\x00prefs:all={int(self.all_changes)},ws={int(self.ignore_whitespace)}'
            f',rm={int(self.show_removed)},add={int(self.show_added)}'
        )


def build_summary_cache_prompt(effective_prompt: str, max_summary_tokens: int,
                                prefs: DiffPrefs = None, model: str = '') -> str:
    """
    Compose the full cache-key string passed to save/get_llm_diff_summary.

    Default prefs are DiffPrefs() — must match the UI's query-arg defaults so a
    worker-side pre-cache is hit by an unmodified UI request. Same helper must
    be used by both the worker pre-cache write and the UI diff route read,
    otherwise the prompt hashes diverge and the cache file isn't found.

    The active model name is folded into the key so switching models
    (e.g. qwen3 → gpt-4o) invalidates stale summaries that were generated
    by a different model with potentially different phrasing/quality.
    """
    if prefs is None:
        prefs = DiffPrefs()
    return (
        f'prompt_version:{PROMPT_VERSION}\x00'
        + effective_prompt
        + prefs.cache_key_suffix()
        + f'\x00sys:{build_change_summary_system_prompt()}'
        + f'\x00max_tokens:{max_summary_tokens}'
        + f'\x00model:{model}'
    )


def _summary_result(text: str = '', status: str = 'ok', coverage: str = 'complete',
                    model: str = '', finish_reason: str = None, usage_reported: bool = False,
                    error: str = '') -> dict:
    return {
        'text': text,
        'status': status,
        'coverage': coverage,
        'model': model,
        'prompt_version': PROMPT_VERSION,
        'finish_reason': finish_reason,
        'usage_reported': usage_reported,
        **({'error': error} if error else {}),
    }


def summarise_change(watch, datastore, diff: str, current_snapshot: str = '') -> dict | None:
    """
    Generate a plain-language summary of the change using the watch's
    llm_change_summary prompt (cascades from tag if not set on watch).

    Returns a result object with ``text``, ``status`` and ``coverage``. ``None`` means
    that no configured provider/summary input was available.
    The result replaces {{ diff }} in notifications so the user gets a
    readable description instead of raw +/- diff lines.
    """
    cfg = _runtime_llm_config(datastore)
    if not cfg:
        return None

    custom_prompt = get_effective_summary_prompt(watch, datastore)
    if not diff.strip():
        return _summary_result(model=cfg.get('model', ''))

    diff, diff_truncated = fit_diff_to_budget_with_coverage(diff, _get_max_input_chars(datastore))
    url = watch.get('url', '')
    title = watch.get('page_title') or watch.get('title') or ''

    system_prompt = build_change_summary_system_prompt()
    user_prompt = build_change_summary_prompt(
        diff=diff,
        custom_prompt=custom_prompt,
        current_snapshot=current_snapshot,
        url=url,
        title=title,
    )

    settings = get_llm_settings(datastore)
    if not admit('summary', watch, datastore, cfg=cfg):
        return _summary_result(
            status='budget_exceeded', coverage='partial' if diff_truncated else 'complete',
            model=cfg.get('model', ''), error='Monthly or per-watch AI token budget reached.',
        )
    try:
        _resp = measured_completion('summary', datastore, watch,
            llm_cfg=cfg,
            build=chat_completion_args(
                system_prompt, user_prompt,
                _summary_max_tokens(diff, max_cap=settings.max_summary_tokens),
                settings.thinking_budget,
            ),
            debug=settings.debug,
        )
        summary = _resp.text.strip()
        record_usage('summary', datastore, watch, _resp, model=_resp.model or cfg['model'], cfg=cfg)
        coverage = 'partial' if diff_truncated or _resp.finish_reason == 'length' else 'complete'
        status = 'incomplete' if diff_truncated or _resp.finish_reason == 'length' else 'ok'
        if status == 'incomplete':
            record_outcome('summary', datastore, watch, status='incomplete')
        logger.debug(
            f"LLM change summary {watch.get('uuid')}: tokens={_resp.total_tokens} "
            f"summary={summary[:80]}"
        )
        return _summary_result(
            text=summary, status=status, coverage=coverage, model=_resp.model or cfg.get('model', ''),
            finish_reason=_resp.finish_reason, usage_reported=_resp.usage_reported,
            error='The AI summary was cut short.' if not summary and status == 'incomplete' else '',
        )
    except Exception as e:
        record_outcome('summary', datastore, watch, status='fail_open')
        logger.warning(f"LLM change summary failed for {watch.get('uuid')}: {e}")
        return _summary_result(
            status='fail_open', coverage='partial' if diff_truncated else 'complete',
            model=cfg.get('model', ''), error=str(e),
        )


# ---------------------------------------------------------------------------
# Live-preview extraction (current content, no diff)
# ---------------------------------------------------------------------------

def preview_extract(watch, datastore, content: str) -> dict | None:
    """
    For the live-preview endpoint: extract relevant information from the
    *current* page content according to the watch's intent.

    Unlike evaluate_change (which compares a diff), this asks the LLM to
    directly answer the intent against the current snapshot — giving the user
    immediate feedback like "30 articles listed" or "Price: $149, 25% off".

    Returns {'found': bool, 'answer': str, 'status': str} or None if LLM not
    configured / no intent.
    """
    cfg = _runtime_llm_config(datastore)
    if not cfg:
        return None

    intent, _ = resolve_intent(watch, datastore)
    if not intent or not content.strip():
        return None

    # No _check_input_size here: build_preview_prompt only ever sends the first 6,000 chars,
    # so refusing a large page just broke preview for exactly the pages that need it.
    url = watch.get('url', '')
    title = watch.get('page_title') or watch.get('title') or ''

    system_prompt = build_preview_system_prompt()
    user_prompt = build_preview_prompt(intent, content, url=url, title=title)
    settings = get_llm_settings(datastore)
    if not admit('preview', watch, datastore, cfg=cfg):
        return {
            'found': False, 'answer': '', 'status': 'budget_exceeded',
            'coverage': 'complete', 'model': cfg.get('model', ''),
            'prompt_version': PROMPT_VERSION,
        }

    try:
        _resp = measured_completion('preview', datastore, watch,
            llm_cfg=cfg,
            build=chat_completion_args(system_prompt, user_prompt, JSON_RESPONSE_MAX_TOKENS, settings.thinking_budget),
            debug=settings.debug,
        )
        record_usage('preview', datastore, watch, _resp, model=_resp.model or cfg['model'], cfg=cfg)
        result = parse_preview_response(_resp.text)
        result.update({
            'status': 'incomplete' if _resp.finish_reason == 'length' else 'ok',
            'coverage': 'complete', 'model': _resp.model or cfg.get('model', ''),
            'prompt_version': PROMPT_VERSION,
            'finish_reason': _resp.finish_reason,
            'usage_reported': _resp.usage_reported,
        })
        if result['status'] == 'incomplete':
            record_outcome('preview', datastore, watch, status='incomplete')
        logger.debug(
            f"LLM preview {watch.get('uuid')}: found={result['found']} "
            f"tokens={_resp.total_tokens} answer={result['answer'][:80]}"
        )
        return result
    except Exception as e:
        record_outcome('preview', datastore, watch, status='fail_open')
        logger.warning(f"LLM preview extraction failed for {watch.get('uuid')}: {e}")
        return None


# ---------------------------------------------------------------------------
# Per-change evaluation
# ---------------------------------------------------------------------------

EVAL_CACHE_MAX_ENTRIES = 50


def compute_eval_cache_key(intent: str, diff: str, model: str = '', current_snapshot: str = '',
                           system_prompt: str = '') -> str:
    """Identify the complete effective evaluation request, including untrimmed input."""
    if not system_prompt:
        system_prompt = build_eval_system_prompt()
    snapshot_excerpt = trim_to_relevant(
        current_snapshot, intent, max_chars=30_000,
    ) if current_snapshot else ''
    material = '\x00'.join((
        PROMPT_VERSION, model or '', intent or '', diff or '', system_prompt,
        snapshot_excerpt,
    ))
    return hashlib.sha256(material.encode('utf-8', errors='replace')).hexdigest()


def estimate_evaluation_request(watch, datastore, diff: str, current_snapshot: str = '',
                                intent: str = '') -> dict:
    """Estimate one bounded evaluation request without dispatching or mutating state."""
    cfg = _runtime_llm_config(datastore) or {}
    effective_intent = (intent or '').strip()
    if not effective_intent:
        effective_intent = resolve_intent(watch, datastore)[0]
    fitted_diff, _ = fit_diff_to_budget_with_coverage(
        diff or '', _get_max_input_chars(datastore),
    )
    system_prompt = build_eval_system_prompt()
    user_prompt = build_eval_prompt(
        intent=effective_intent,
        diff=fitted_diff,
        current_snapshot=current_snapshot or '',
        url=watch.get('url', ''),
        title=watch.get('page_title') or watch.get('title') or '',
    )
    input_tokens = math.ceil((len(system_prompt) + len(user_prompt)) / 3)
    output_tokens = apply_local_token_multiplier(JSON_RESPONSE_MAX_TOKENS, cfg)
    model = cfg.get('model', '')
    return {
        'model': model,
        'input_tokens': input_tokens,
        'output_tokens': output_tokens,
        'total_tokens': input_tokens + output_tokens,
        'estimated_cost_usd': estimate_cost_usd(model, input_tokens, output_tokens),
    }


def _evaluation_result(important: bool, summary: str, status: str, coverage: str,
                      evaluated_diff: str, model: str, finish_reason=None,
                      usage_reported: bool = False, input_tokens: int = 0,
                      output_tokens: int = 0, total_tokens: int = 0) -> dict:
    return {
        'important': important,
        'summary': summary,
        'explanation': summary,
        'status': status,
        'coverage': coverage,
        'evaluated_diff': evaluated_diff,
        'model': model,
        'prompt_version': PROMPT_VERSION,
        'finish_reason': finish_reason,
        'usage_reported': usage_reported,
        'input_tokens': input_tokens,
        'output_tokens': output_tokens,
        'total_tokens': total_tokens,
    }


def evaluate_change(watch, datastore, diff: str, current_snapshot: str = '', *,
                    intent_override: str | None = None, persist: bool = True,
                    operation: str = 'evaluation') -> dict | None:
    """
    Evaluate whether `diff` matches the watch's intent.
    Returns a structured evaluation result or None if LLM not configured / no intent.

    Normal evaluations are cached by the complete request identity. A replay passes
    ``persist=False`` and ``operation='replay'`` so it uses the same request/parser
    path while only recording global usage and never touching live watch state.
    """
    cfg = _runtime_llm_config(datastore)
    if not cfg:
        return None

    if intent_override is None:
        intent, source = resolve_intent(watch, datastore)
    else:
        intent, source = (intent_override or '').strip(), 'replay'
    if not intent:
        return None

    if not diff or not diff.strip():
        return _evaluation_result(
            False, '', 'ok', 'complete', '', cfg.get('model', ''),
        )

    original_diff = diff
    fitted_diff, diff_truncated = fit_diff_to_budget_with_coverage(
        diff, _get_max_input_chars(datastore),
    )
    system_prompt = build_eval_system_prompt()

    # Cache lookup — evaluations are deterministic once cached. The model is part of the key
    # so switching models re-evaluates instead of replaying the old model's verdicts.
    cache_key = compute_eval_cache_key(
        intent, original_diff, cfg.get('model', ''), current_snapshot=current_snapshot,
        system_prompt=system_prompt,
    )
    if persist:
        # Count the denominator at the real live-cache lookup. Provider dispatches are not
        # cache lookups, so they cannot be used to derive a hit rate without fabricating one.
        _record_metric(datastore, operation, 'cache_lookups', watch=watch)
    cache = watch.get('llm_evaluation_cache') or {} if persist else {}
    if persist and cache_key in cache:
        logger.debug(f"LLM cache hit for {watch.get('uuid')} key={cache_key[:8]}")
        result = dict(cache[cache_key])
        result.update({
            'status': 'cached',
            'coverage': result.get('coverage', 'complete'),
            'evaluated_diff': result.get('evaluated_diff', fitted_diff),
            'model': result.get('model', cfg.get('model', '')),
            'prompt_version': result.get('prompt_version', PROMPT_VERSION),
            'explanation': result.get('explanation', result.get('summary', '')),
        })
        record_outcome(operation, datastore, watch, status='cached')
        return result

    coverage = 'partial' if diff_truncated else 'complete'
    metrics_watch = watch if persist else None
    if not admit(operation, metrics_watch, datastore, cfg=cfg):
        return _evaluation_result(
            True, '', 'budget_exceeded', coverage, fitted_diff, cfg.get('model', ''),
        )

    url = watch.get('url', '')
    title = watch.get('page_title') or watch.get('title') or ''

    user_prompt = build_eval_prompt(
        intent=intent,
        diff=fitted_diff,
        current_snapshot=current_snapshot,
        url=url,
        title=title,
    )

    settings = get_llm_settings(datastore)
    try:
        _resp = measured_completion(operation, datastore, metrics_watch,
            llm_cfg=cfg,
            build=chat_completion_args(system_prompt, user_prompt, JSON_RESPONSE_MAX_TOKENS, settings.thinking_budget),
            debug=settings.debug,
        )
        record_usage(operation, datastore, metrics_watch, _resp, model=_resp.model or cfg['model'], cfg=cfg)
        answered_by = _resp.model or cfg.get('model', '')
    except Exception as e:
        record_outcome(operation, datastore, metrics_watch, status='fail_open')
        logger.warning(f"LLM evaluation failed for {watch.get('uuid')}: {e}")
        # On failure: don't suppress the notification — pass through as important
        return _evaluation_result(
            True, '', 'fail_open', coverage, fitted_diff, cfg.get('model', ''),
        )

    try:
        parsed = parse_eval_response(_resp.text)
    except ValueError as e:
        # Empty, truncated or non-JSON reply. Fail open, and do NOT cache it - caching a
        # non-answer used to suppress this change and every identical one after it for good.
        logger.warning(
            f"LLM evaluation for {watch.get('uuid')} returned an unusable reply ({e}) — "
            f"passing change through as important. Raw reply: {(_resp.text or '')[:200]!r}"
        )
        record_outcome(operation, datastore, metrics_watch, status='fail_open')
        return _evaluation_result(
            True, '', 'fail_open', coverage, fitted_diff, answered_by,
            finish_reason=_resp.finish_reason, usage_reported=_resp.usage_reported,
            input_tokens=_resp.input_tokens, output_tokens=_resp.output_tokens,
            total_tokens=_resp.total_tokens,
        )

    status = 'incomplete' if diff_truncated or _resp.finish_reason == 'length' else 'ok'
    if status == 'incomplete':
        # A negative result from incomplete input/output is never allowed to suppress
        # or enter the cache. Passing through is the safe, reviewable outcome.
        record_outcome(operation, datastore, metrics_watch, status='incomplete')
        return _evaluation_result(
            True, parsed.get('summary', ''), 'incomplete', coverage, fitted_diff,
            answered_by, finish_reason=_resp.finish_reason,
            usage_reported=_resp.usage_reported, input_tokens=_resp.input_tokens,
            output_tokens=_resp.output_tokens, total_tokens=_resp.total_tokens,
        )

    result = _evaluation_result(
        parsed['important'], parsed['summary'], status, coverage, fitted_diff,
        answered_by, finish_reason=_resp.finish_reason,
        usage_reported=_resp.usage_reported, input_tokens=_resp.input_tokens,
        output_tokens=_resp.output_tokens, total_tokens=_resp.total_tokens,
    )

    if persist:
        # Store in cache, keeping only the newest entries - it lives in the watch's JSON.
        cache = dict(watch.get('llm_evaluation_cache') or {})
        cache.pop(cache_key, None)
        cache[cache_key] = result
        if len(cache) > EVAL_CACHE_MAX_ENTRIES:
            cache = dict(list(cache.items())[-EVAL_CACHE_MAX_ENTRIES:])
        watch['llm_evaluation_cache'] = cache

    logger.debug(
        f"LLM eval {watch.get('uuid')} (intent from {source}): "
        f"important={result['important']} tokens={_resp.total_tokens} summary={result['summary'][:80]}"
    )
    return result
