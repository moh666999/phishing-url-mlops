"""The feature extractor is the model's whole input surface, so it gets the
sharpest tests."""

from __future__ import annotations

import pytest

from urlrisk.features import FEATURE_NAMES, explain, extract_features


def test_feature_vector_has_every_named_feature():
    feats = extract_features("https://example.com/login?next=/home")
    assert set(feats) == set(FEATURE_NAMES)
    assert all(isinstance(v, (int, float)) for v in feats.values())


def test_schemeless_url_is_parsed_as_host():
    feats = extract_features("example.com/path")
    assert feats["hostname_length"] == len("example.com")
    assert feats["path_length"] == len("/path")


def test_ip_host_is_flagged():
    assert extract_features("http://192.168.4.1/login.php")["has_ip_host"] == 1
    assert extract_features("https://example.com/login")["has_ip_host"] == 0


def test_brand_outside_the_real_domain_is_flagged():
    feats = extract_features("https://paypal.com.secure-login.example/verify")
    assert feats["brand_in_host_but_not_domain"] == 1
    assert extract_features("https://paypal.com/verify")["brand_in_host_but_not_domain"] == 0


def test_shortener_and_punycode_and_at_symbol():
    assert extract_features("https://bit.ly/3xYz")["uses_url_shortener"] == 1
    assert extract_features("https://xn--pypal-4ve.com/login")["is_punycode"] == 1
    assert extract_features("https://example.com@evil.example/")["has_at_symbol"] == 1


def test_nonstandard_port_and_https_token_in_path():
    feats = extract_features("http://example.com:8080/https/secure/login")
    assert feats["has_nondefault_port"] == 1
    assert feats["https_token_in_path"] == 1
    assert feats["uses_https"] == 0


def test_entropy_is_zero_for_empty_and_positive_otherwise():
    assert extract_features("")["url_entropy"] == 0.0
    assert extract_features("https://example.com/aaaaaaaa")["url_entropy"] > 0


@pytest.mark.parametrize(
    "url, expected_fragment",
    [
        ("http://192.168.4.1/login", "raw IP"),
        ("https://bit.ly/3xYz", "URL shortener"),
        ("https://example.com@evil.example/", "'@'"),
    ],
)
def test_explain_reports_the_matching_red_flag(url, expected_fragment):
    assert any(expected_fragment in reason for reason in explain(url))


def test_explain_is_quiet_on_a_clean_url():
    assert explain("https://github.com/moh666999/phishing-url-detector") == []
