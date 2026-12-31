#!/usr/bin/env python3
"""
SSL_CERT_FILE is the web UI's certificate here, and the list of trusted authorities for OpenSSL. It must not stay
in the environment in HTTPS mode, or outgoing HTTPS (AI providers etc) fails with CERTIFICATE_VERIFY_FAILED.
"""
import os

import pytest

from changedetectionio import take_web_ui_ssl_settings


@pytest.fixture(autouse=True)
def no_ssl_env(monkeypatch):
    # setenv first, so that monkeypatch also restores what the code under test removes
    for name in ('SSL_CERT_FILE', 'SSL_PRIVKEY_FILE'):
        monkeypatch.setenv(name, '')
        monkeypatch.delenv(name)


def test_https_mode_from_env_removes_cert_from_environment(monkeypatch):
    monkeypatch.setenv('SSL_CERT_FILE', '/ssl/cert.pem')
    monkeypatch.setenv('SSL_PRIVKEY_FILE', '/ssl/privkey.pem')

    assert take_web_ui_ssl_settings() == (True, '/ssl/cert.pem', '/ssl/privkey.pem')
    assert 'SSL_CERT_FILE' not in os.environ


def test_https_mode_from_flag_uses_and_removes_cert(monkeypatch):
    monkeypatch.setenv('SSL_CERT_FILE', '/ssl/cert.pem')

    assert take_web_ui_ssl_settings(ssl_mode=True) == (True, '/ssl/cert.pem', 'privkey.pem')
    assert 'SSL_CERT_FILE' not in os.environ


def test_https_mode_from_flag_defaults():
    assert take_web_ui_ssl_settings(ssl_mode=True) == (True, 'cert.pem', 'privkey.pem')


def test_ca_list_is_kept_without_https_mode(monkeypatch):
    # No private key and no -s: it is a CA list for outgoing connections
    monkeypatch.setenv('SSL_CERT_FILE', '/etc/ssl/certs/ca-certificates.crt')

    assert take_web_ui_ssl_settings()[0] is False
    assert os.environ['SSL_CERT_FILE'] == '/etc/ssl/certs/ca-certificates.crt'
