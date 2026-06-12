"""Test configuration and shared fixtures.

Autouse fixture: reset _ENV_LOADED / _ENV_CACHE before each test to prevent
order-dependent state pollution (FIRST-I violation).  Without this reset,
any test that triggers _load_env_once() sets the module-level _ENV_LOADED=True,
causing subsequent monkeypatch.delenv calls to have no effect on _ENV_CACHE.
"""
import pytest


@pytest.fixture(autouse=True)
def reset_env_cache(monkeypatch):
    """Reset provider-chain env singleton before every test."""
    import provider_chain.chain as chain

    monkeypatch.setattr(chain, "_ENV_LOADED", False)
    monkeypatch.setattr(chain, "_ENV_CACHE", {})
