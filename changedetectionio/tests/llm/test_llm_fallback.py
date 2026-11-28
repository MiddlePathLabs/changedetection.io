"""
Fallback models: when a call to the primary model fails (server down, model not loaded), the
same request is tried on each configured fallback in turn. No real LLM calls are made.
"""
from unittest.mock import MagicMock, patch

import pytest

from changedetectionio.llm.client import CompletionResult


def _completion(text='{"important": true, "summary": "Price dropped"}', total=10):
    return CompletionResult(text=text, total_tokens=total, input_tokens=6, output_tokens=4,
                            finish_reason='stop', usage_reported=True)


def _datastore(llm_cfg):
    ds = MagicMock()
    ds.data = {'settings': {'application': {'llm': llm_cfg, 'tags': {}}}}
    return ds


def _watch():
    return {
        'uuid': 'fallback-watch', 'url': 'https://example.com', 'page_title': 'Test',
        'llm_intent': 'flag price drops', 'llm_change_summary': '', 'tags': [],
        'llm_evaluation_cache': {},
    }


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    from changedetectionio.llm import evaluator
    for name in ('LLM_MODEL', 'LLM_API_KEY', 'LLM_API_BASE', 'LLM_FALLBACK_MODELS',
                 'LLM_FALLBACK_API_KEY', 'LLM_FALLBACK_API_BASE', 'LLM_FALLBACK_COOLDOWN', 'LLM_TIMEOUT'):
        monkeypatch.delenv(name, raising=False)
    evaluator._failed_until.clear()
    yield
    evaluator._failed_until.clear()


def _calls_by_model(responses):
    """A completion() stand-in: per model, an exception to raise or a result to return. Records each call."""
    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        outcome = responses[kwargs['model']]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return fake, calls


def test_primary_failure_is_retried_on_the_fallback_with_its_own_settings():
    from changedetectionio.llm.evaluator import evaluate_change

    ds = _datastore({
        'model': 'anthropic/claude-3-5-haiku-20241022', 'api_key': 'sk-primary',
        'fallback_models': ['ollama/qwen3:8b'],
        'fallback_api_base': 'http://192.168.1.20:11434',
    })
    fake, calls = _calls_by_model({
        'anthropic/claude-3-5-haiku-20241022': Exception('Connection refused'),
        'ollama/qwen3:8b': _completion(),
    })
    with patch('changedetectionio.llm.client.completion', side_effect=fake):
        result = evaluate_change(_watch(), ds, diff='- $500\n+ $400')

    assert [c['model'] for c in calls] == ['anthropic/claude-3-5-haiku-20241022', 'ollama/qwen3:8b']
    primary, fallback = calls
    # The fallback is on another server: its own base, no primary key, a local timeout,
    # and a plain system message (Anthropic's cache_control is only for Anthropic)
    assert fallback['api_base'] == 'http://192.168.1.20:11434'
    assert not fallback['api_key']
    assert fallback['timeout'] > primary['timeout']
    assert isinstance(fallback['messages'][0]['content'], str)
    assert isinstance(primary['messages'][0]['content'], list)
    # The Ollama fallback gets the reasoning-friendly token multiplier, the cloud primary doesn't
    assert fallback['max_tokens'] > primary['max_tokens']
    assert result['important'] is True
    assert result['status'] == 'ok'
    assert result['model'] == 'ollama/qwen3:8b'


def test_fallback_on_the_same_server_inherits_the_key_and_base():
    from changedetectionio.llm.evaluator import get_llm_fallback_configs

    primary = {'model': 'openai/llama-3-70b', 'api_key': 'sk-lan', 'api_base': 'http://10.0.0.5:8000/v1',
               'provider_kind': 'openai_compatible'}
    ds = _datastore({**primary, 'fallback_models': ['openai/qwen3-8b', 'openai/llama-3-70b']})

    configs = get_llm_fallback_configs(ds, primary)

    # The primary itself listed again is dropped
    assert configs == [{
        'model': 'openai/qwen3-8b', 'api_key': 'sk-lan', 'api_base': 'http://10.0.0.5:8000/v1',
        'provider_kind': 'openai_compatible',
    }]


def test_without_a_fallback_the_original_error_is_raised():
    from changedetectionio.llm.evaluator import measured_completion, chat_completion_args

    ds = _datastore({'model': 'gpt-4o-mini', 'api_key': 'sk'})
    fake, calls = _calls_by_model({'gpt-4o-mini': RuntimeError('model not loaded')})
    with patch('changedetectionio.llm.client.completion', side_effect=fake):
        with pytest.raises(RuntimeError, match='model not loaded'):
            measured_completion('preview', ds, llm_cfg=ds.data['settings']['application']['llm'],
                                build=chat_completion_args('sys', 'user', 400, 0))
    assert len(calls) == 1


def test_every_model_failing_raises_the_last_error():
    from changedetectionio.llm.evaluator import measured_completion, chat_completion_args

    cfg = {'model': 'gpt-4o-mini', 'api_key': 'sk', 'fallback_models': ['gpt-4.1-mini']}
    ds = _datastore(cfg)
    fake, calls = _calls_by_model({
        'gpt-4o-mini': RuntimeError('first'), 'gpt-4.1-mini': RuntimeError('second'),
    })
    with patch('changedetectionio.llm.client.completion', side_effect=fake):
        with pytest.raises(RuntimeError, match='second'):
            measured_completion('preview', ds, llm_cfg=cfg, build=chat_completion_args('s', 'u', 400, 0))
    assert [c['model'] for c in calls] == ['gpt-4o-mini', 'gpt-4.1-mini']


def test_a_primary_that_just_failed_is_skipped_until_the_cooldown_ends(monkeypatch):
    from changedetectionio.llm import evaluator

    cfg = {'model': 'ollama/big', 'api_base': 'http://127.0.0.1:11434', 'fallback_models': ['ollama/small']}
    ds = _datastore(cfg)
    fake, calls = _calls_by_model({'ollama/big': ConnectionError('refused'), 'ollama/small': _completion('ok')})
    build = evaluator.chat_completion_args('s', 'u', 400, 0)
    with patch('changedetectionio.llm.client.completion', side_effect=fake):
        evaluator.measured_completion('preview', ds, llm_cfg=cfg, build=build)
        evaluator.measured_completion('preview', ds, llm_cfg=cfg, build=build)
    # Second call went straight to the fallback
    assert [c['model'] for c in calls] == ['ollama/big', 'ollama/small', 'ollama/small']

    # Once the cooldown has passed the primary is tried first again
    evaluator._failed_until[('ollama/big', 'http://127.0.0.1:11434')] = 0
    calls.clear()
    fake_ok, calls_ok = _calls_by_model({'ollama/big': _completion('ok'), 'ollama/small': _completion('ok')})
    with patch('changedetectionio.llm.client.completion', side_effect=fake_ok):
        result = evaluator.measured_completion('preview', ds, llm_cfg=cfg, build=build)
    assert [c['model'] for c in calls_ok] == ['ollama/big']
    assert result.model == 'ollama/big'


def test_a_bad_request_falls_back_but_does_not_put_the_primary_on_cooldown():
    from changedetectionio.llm import evaluator

    class BadRequestError(Exception):  # litellm's name for a 400, e.g. one watch's prompt is too long
        pass

    cfg = {'model': 'gpt-4o-mini', 'api_key': 'sk', 'fallback_models': ['gpt-4.1-mini']}
    ds = _datastore(cfg)
    fake, calls = _calls_by_model({'gpt-4o-mini': BadRequestError('context length'), 'gpt-4.1-mini': _completion('ok')})
    build = evaluator.chat_completion_args('s', 'u', 400, 0)
    with patch('changedetectionio.llm.client.completion', side_effect=fake):
        evaluator.measured_completion('preview', ds, llm_cfg=cfg, build=build)
        evaluator.measured_completion('preview', ds, llm_cfg=cfg, build=build)
    # Both calls tried the primary first
    assert [c['model'] for c in calls] == ['gpt-4o-mini', 'gpt-4.1-mini', 'gpt-4o-mini', 'gpt-4.1-mini']


def test_litellm_style_unavailable_errors_are_recognised_by_class_name():
    from changedetectionio.llm.evaluator import _is_unavailable_error

    class APIError(Exception):
        pass

    class NotFoundError(APIError):  # Ollama: model not pulled / not found
        pass

    class Subclass(NotFoundError):
        pass

    assert _is_unavailable_error(NotFoundError('model not found'))
    assert _is_unavailable_error(Subclass('x'))
    assert _is_unavailable_error(TimeoutError())
    assert not _is_unavailable_error(APIError('bad request'))
    assert not _is_unavailable_error(ValueError('x'))


def test_the_primary_key_is_never_sent_to_another_provider():
    from changedetectionio.llm.evaluator import get_llm_fallback_configs

    primary = {'model': 'anthropic/claude-sonnet-5-5', 'api_key': 'sk-ant-secret'}
    ds = _datastore({**primary, 'fallback_models': ['gpt-4o-mini', 'anthropic/claude-haiku-5-5', 'claude-3-5-haiku']})

    keys = {c['model']: c['api_key'] for c in get_llm_fallback_configs(ds, primary)}

    assert keys == {'gpt-4o-mini': '', 'anthropic/claude-haiku-5-5': 'sk-ant-secret', 'claude-3-5-haiku': 'sk-ant-secret'}

    # And not to another server either, even through the same provider prefix
    primary = {'model': 'openai/llama', 'api_key': 'sk-lan', 'api_base': 'http://10.0.0.5:8000/v1'}
    ds = _datastore({**primary, 'fallback_models': ['openai/qwen'], 'fallback_api_base': 'http://10.0.0.6:8000/v1'})
    assert get_llm_fallback_configs(ds, primary)[0]['api_key'] == ''


def test_changing_the_fallback_base_without_a_key_drops_the_stored_key():
    from changedetectionio.blueprint.settings.llm import save_llm_form

    ds = _datastore({'model': 'gpt-4o-mini', 'api_key': 'sk', 'fallback_models': ['openai/qwen'],
                     'fallback_api_base': 'http://10.0.0.6:8000/v1', 'fallback_api_key': 'sk-fallback'})
    form = {'model': 'gpt-4o-mini', 'fallback_models': 'openai/qwen', 'fallback_api_key': ''}
    with patch('changedetectionio.llm.evaluator.get_llm_config', return_value={'model': 'gpt-4o-mini'}):
        # Same base: the key is kept
        save_llm_form(ds, {**form, 'fallback_api_base': 'http://10.0.0.6:8000/v1'})
        assert ds.data['settings']['application']['llm']['fallback_api_key'] == 'sk-fallback'
        # New base, no key given: the old key is not sent to the new server
        save_llm_form(ds, {**form, 'fallback_api_base': 'http://attacker.example:8000/v1'})
    stored = ds.data['settings']['application']['llm']
    assert stored['fallback_api_base'] == 'http://attacker.example:8000/v1'
    assert stored['fallback_api_key'] == ''


def test_fallbacks_from_environment(monkeypatch):
    from changedetectionio.llm.evaluator import get_llm_config, get_llm_fallback_configs

    monkeypatch.setenv('LLM_MODEL', 'ollama/qwen3:32b')
    monkeypatch.setenv('LLM_API_BASE', 'http://ollama:11434')
    monkeypatch.setenv('LLM_FALLBACK_MODELS', 'ollama/qwen3:8b, gpt-4o-mini')
    monkeypatch.setenv('LLM_FALLBACK_API_KEY', 'sk-fallback')
    # Stored settings are not used while the provider comes from the environment
    ds = _datastore({'model': 'ignored', 'fallback_models': ['also-ignored']})

    configs = get_llm_fallback_configs(ds, get_llm_config(ds))

    assert [c['model'] for c in configs] == ['ollama/qwen3:8b', 'gpt-4o-mini']
    assert all(c['api_base'] == 'http://ollama:11434' and c['api_key'] == 'sk-fallback' for c in configs)


def test_summary_records_the_model_that_answered():
    from changedetectionio.llm.evaluator import summarise_change

    ds = _datastore({'model': 'gpt-4o-mini', 'api_key': 'sk', 'fallback_models': ['gpt-4.1-mini']})
    fake, _ = _calls_by_model({'gpt-4o-mini': RuntimeError('503'), 'gpt-4.1-mini': _completion('Added: a line')})
    with patch('changedetectionio.llm.client.completion', side_effect=fake):
        result = summarise_change(_watch(), ds, diff='+ a line')

    assert result['text'] == 'Added: a line'
    assert result['model'] == 'gpt-4.1-mini'


def test_save_llm_form_stores_fallbacks_as_a_list_and_keeps_a_blank_key():
    from changedetectionio.blueprint.settings.llm import save_llm_form

    ds = _datastore({'model': 'gpt-4o-mini', 'api_key': 'sk', 'fallback_api_key': 'sk-old'})
    with patch('changedetectionio.llm.evaluator.get_llm_config', return_value={'model': 'gpt-4o-mini'}):
        save_llm_form(ds, {'model': 'gpt-4o-mini', 'fallback_models': 'ollama/a\n\n ollama/b \nollama/a',
                           'fallback_api_key': '', 'fallback_api_base': ''})
    stored = ds.data['settings']['application']['llm']
    assert stored['fallback_models'] == ['ollama/a', 'ollama/b']
    assert stored['fallback_api_key'] == 'sk-old'

    # Emptying the list clears the fallback key too
    with patch('changedetectionio.llm.evaluator.get_llm_config', return_value={'model': 'gpt-4o-mini'}):
        save_llm_form(ds, {'model': 'gpt-4o-mini', 'fallback_models': '', 'fallback_api_key': ''})
    stored = ds.data['settings']['application']['llm']
    assert stored['fallback_models'] == [] and stored['fallback_api_key'] == ''
