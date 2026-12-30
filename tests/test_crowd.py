import io
import json
import urllib.error
from datetime import date, timedelta

import pytest
from streamlit.testing.v1 import AppTest

from quantsphere import crowd

# Seven days ending the day before yesterday
DAYS = [(date.today() - timedelta(days=8 - i)).isoformat() for i in range(7)]


def body(**extra):
    data = {"as_of": DAYS[-1], "current": {"value": 62, "label": "Bullish"},
            "series": [{"day": d, "value": 55 + i} for i, d in enumerate(DAYS)], **extra}
    return json.dumps({"success": True, "data": data}).encode()


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "test-key")
    requests = []

    def install(*replies):
        queue = list(replies)

        def open_(request, timeout=None):
            requests.append(request)
            reply = queue.pop(0)
            if isinstance(reply, int):
                raise urllib.error.HTTPError(request.full_url, reply, "x", {}, io.BytesIO())
            return io.BytesIO(reply)

        monkeypatch.setattr(crowd._opener, "open", open_)
        return requests

    return install


def test_nothing_is_requested_without_a_key(api, monkeypatch):
    requests = api()
    monkeypatch.delenv("ASSETFEED_API_KEY")
    assert "message" in crowd.fetch_crowd("AAPL")
    assert requests == []


def test_seven_day_reading(api):
    requests = api(body())
    reading = crowd.fetch_crowd("AAPL")
    assert (reading["value"], reading["label"], reading["as_of"]) == (62, "Bullish", DAYS[-1])
    assert len(reading["series"]) == 7
    assert requests[0].full_url.endswith("class=stock&identifier=AAPL&days=7")
    assert requests[0].get_header("Authorization") == "Bearer test-key"


@pytest.mark.parametrize("ticker, expected", [
    ("BTC-USD", [("crypto", "BTC")]),
    ("EURUSD=X", [("forex", "EUR-USD")]),
    ("JPY=X", [("forex", "USD-JPY")]),
    ("BRK-B", [("stock", "BRK.B"), ("etf", "BRK.B")]),
    ("^GSPC", []),
    ("CL=F", []),
])
def test_yahoo_tickers_are_mapped(ticker, expected):
    assert crowd.assets_for(ticker) == expected


def test_etf_is_tried_when_it_is_not_a_stock(api):
    requests = api(422, body())
    assert crowd.fetch_crowd("SPY")["value"] == 62
    assert "class=etf" in requests[1].full_url


@pytest.mark.parametrize("status", [401, 402, 403, 429, 302, 500])
def test_refusal_is_one_request_and_a_message(api, status):
    requests = api(status)
    message = crowd.fetch_crowd("AAPL")["message"]
    assert "test-key" not in message
    assert len(requests) == 1


@pytest.mark.parametrize("reply", [body(insufficient_data=True), body(current={"value": None}), b"<html>"])
def test_no_reading(api, reply):
    api(reply)
    assert "message" in crowd.fetch_crowd("AAPL")


def test_strip_renders_value_and_link():
    def script():
        from ui.crowd import render_crowd
        render_crowd({"value": 62, "label": "Bullish", "as_of": "2026-12-28",
                      "series": [("2026-12-28", 62)]})

    app = AppTest.from_function(script).run(timeout=30)

    assert not app.exception
    assert app.metric[0].value == "62"
    assert any("utm_content=quantsphere-terminal" in c.value for c in app.caption)
