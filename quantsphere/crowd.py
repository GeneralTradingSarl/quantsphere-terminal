"""Stage 1 extra — crowd sentiment from the AssetFeed Sentiment Index (optional).

Pure functions (no Streamlit), like ``data``. Shown next to the price history;
no model, signal or backtest reads it. Nothing is requested without a key.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request

API_URL = "https://api.assetfeed.com/api/v2/get_market_index"
DAYS = 7

_REFUSALS = {
    401: "AssetFeed rejected the API key.",
    402: "The AssetFeed request limit is reached.",
    403: "The AssetFeed key does not cover this request.",
    429: "The AssetFeed request limit is reached.",
}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # urllib would otherwise forward the Authorization header to the new address.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_opener = urllib.request.build_opener(_NoRedirect)


def api_key() -> str:
    return os.environ.get("ASSETFEED_API_KEY", "").strip()


def assets_for(ticker: str) -> list[tuple[str, str]]:
    """Map a Yahoo ticker to the (class, identifier) pairs worth asking for."""
    if ticker.startswith("^") or ticker.endswith("=F"):
        return []  # indices and futures
    if ticker.endswith("-USD"):
        return [("crypto", ticker[:-4])]
    if ticker.endswith("=X"):
        pair = ticker[:-2]
        if len(pair) == 3:  # Yahoo "JPY=X" means USD/JPY
            pair = "USD" + pair
        return [("forex", f"{pair[:3]}-{pair[3:]}")]
    symbol = ticker.replace("-", ".")  # BRK-B -> BRK.B
    return [("stock", symbol), ("etf", symbol)]


def fetch_crowd(ticker: str) -> dict:
    """Return a reading, or ``{"message": ...}`` saying why there is none."""
    key = api_key()
    if not key:
        return {"message": "No ASSETFEED_API_KEY set."}

    for asset_class, identifier in assets_for(ticker):
        try:
            data = _get(key, asset_class, identifier)
        except urllib.error.HTTPError as exc:
            if exc.code == 422:  # not known under this class
                continue
            return {"message": _REFUSALS.get(exc.code, f"AssetFeed answered HTTP {exc.code}.")}
        except (OSError, ValueError, KeyError, TypeError):
            return {"message": "AssetFeed could not be read."}

        current = data.get("current") or {}
        if data.get("insufficient_data") or not isinstance(current.get("value"), (int, float)):
            break
        return {
            "value": current["value"],
            "label": str(current.get("label") or ""),
            "as_of": str(data.get("as_of") or ""),
            "series": [
                (str(point["day"]), point["value"])
                for point in data.get("series") or []
                if isinstance(point.get("value"), (int, float))
            ],
        }

    return {"message": f"No crowd sentiment for {ticker}."}


def _get(key: str, asset_class: str, identifier: str) -> dict:
    query = urllib.parse.urlencode({"class": asset_class, "identifier": identifier, "days": DAYS})
    request = urllib.request.Request(
        f"{API_URL}?{query}",
        headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
    )
    with _opener.open(request, timeout=10) as response:
        return json.loads(response.read())["data"]
