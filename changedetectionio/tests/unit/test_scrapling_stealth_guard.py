"""The navigation guard of the Scrapling stealth fetcher, with a stand-in for the browser"""
import asyncio
import sys
import types

import pytest

from changedetectionio.content_fetchers import scrapling_stealth

PRIVATE_URL = 'http://private.example/'


class FakePage:
    main_frame = object()

    def on(self, *args):
        pass

    async def route(self, pattern, handler):
        self.guard = handler


class FakeRequest:
    url = PRIVATE_URL

    def __init__(self, frame):
        self._frame = frame

    @property
    def frame(self):
        if self._frame is None:
            raise RuntimeError('Frame for this navigation request is not available')
        return self._frame

    def is_navigation_request(self):
        return True


def _fetch(monkeypatch, frame):
    """Fetch a page that goes to PRIVATE_URL, the browser gives up on it before abort() has returned"""
    aborted = []

    class StealthyFetcher:
        @staticmethod
        async def async_fetch(url, page_setup, **kwargs):
            page = FakePage()
            await page_setup(page)
            page_failed = asyncio.Event()

            class Route:
                request = FakeRequest(frame)

                async def abort(self, reason):
                    aborted.append(reason)
                    page_failed.set()
                    await asyncio.sleep(0.05)

                async def fallback(self):
                    raise AssertionError('The private address was let through')

            guard = asyncio.create_task(page.guard(Route()))
            await asyncio.wait_for(page_failed.wait(), timeout=5)
            guard.cancel()
            raise RuntimeError('net::ERR_BLOCKED_BY_CLIENT')

    # Scrapling is optional, it does not have to be installed for this
    fetchers = types.ModuleType('scrapling.fetchers')
    fetchers.StealthyFetcher = StealthyFetcher
    monkeypatch.setitem(sys.modules, 'scrapling', types.ModuleType('scrapling'))
    monkeypatch.setitem(sys.modules, 'scrapling.fetchers', fetchers)
    monkeypatch.setenv('ALLOW_IANA_RESTRICTED_ADDRESSES', 'false')
    monkeypatch.setattr(scrapling_stealth, 'is_fetch_url_allowed', lambda url: (True, ''))
    monkeypatch.setattr(scrapling_stealth, 'is_url_private_or_parser_confused', lambda url: url == PRIVATE_URL)

    try:
        asyncio.run(scrapling_stealth.fetcher().run(url='http://public.example/', request_headers={}, timeout=5))
    finally:
        assert aborted == ['blockedbyclient']


def test_blocked_redirect_says_why_when_the_page_fails_first(monkeypatch):
    with pytest.raises(Exception, match='Redirect blocked'):
        _fetch(monkeypatch, frame=FakePage.main_frame)


def test_blocked_also_when_the_frame_is_not_known(monkeypatch):
    # Still aborted, checked in _fetch()
    with pytest.raises(scrapling_stealth.PageUnloadable):
        _fetch(monkeypatch, frame=None)
