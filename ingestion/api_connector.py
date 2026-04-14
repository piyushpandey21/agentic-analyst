"""
ingestion/api_connector.py
───────────────────────────
Fetches data from REST APIs and converts the response to a DataFrame.

Supports
────────
  - GET / POST requests
  - JSON and CSV response formats
  - Bearer token, API key header, and Basic auth
  - Automatic pagination (next-page URL or offset-based)
  - JSON path traversal to reach the data array inside nested responses
"""

from __future__ import annotations
import json
import requests
import pandas as pd
from .base import BaseConnector, IngestionResult

DEFAULT_TIMEOUT = 30      # seconds
MAX_PAGES       = 50      # safety cap on pagination


class APIConnector(BaseConnector):
    name = "api"

    def load(
        self,
        url: str,
        method: str = "GET",
        headers: dict | None = None,
        params: dict | None = None,
        body: dict | None = None,
        auth_type: str = "none",        # "none" | "bearer" | "api_key" | "basic"
        auth_token: str = "",
        api_key_header: str = "X-API-Key",
        basic_user: str = "",
        basic_pass: str = "",
        response_format: str = "auto",  # "auto" | "json" | "csv"
        json_data_path: str = "",       # e.g. "data.results" to reach nested array
        paginate: bool = False,
        pagination_type: str = "next_url",   # "next_url" | "offset"
        next_url_key: str = "next",
        offset_param: str = "offset",
        page_size_param: str = "limit",
        page_size: int = 100,
    ) -> IngestionResult:
        """
        Parameters
        ----------
        url              : Full API endpoint URL.
        method           : HTTP method (GET or POST).
        headers          : Custom request headers dict.
        params           : URL query parameters dict.
        body             : Request body for POST.
        auth_type        : Authentication method.
        auth_token       : Token for Bearer auth.
        api_key_header   : Header name for API key auth.
        response_format  : "auto" detects from Content-Type.
        json_data_path   : Dot-separated path to data array in JSON response.
                           E.g. "results" or "data.items"
        paginate         : Enable automatic pagination.
        pagination_type  : "next_url" follows a URL in response JSON.
                           "offset" increments offset parameter.
        next_url_key     : Key in JSON that holds the next page URL.
        offset_param     : Query param name for offset pagination.
        page_size_param  : Query param name for page size.
        page_size        : Records per page for offset pagination.
        """
        source = f"API · {self._short_url(url)}"
        headers = self._build_headers(
            headers or {}, auth_type, auth_token, api_key_header, basic_user, basic_pass
        )

        all_records: list[dict] = []
        warnings: list[str] = []
        pages_fetched = 0

        current_url = url
        current_params = dict(params or {})

        while True:
            try:
                resp = requests.request(
                    method.upper(),
                    current_url,
                    headers=headers,
                    params=current_params if method.upper() == "GET" else None,
                    json=body if method.upper() == "POST" else None,
                    timeout=DEFAULT_TIMEOUT,
                )
                resp.raise_for_status()
            except requests.exceptions.Timeout:
                if not all_records:
                    return self._make_error(source, f"Request timed out after {DEFAULT_TIMEOUT}s.")
                warnings.append("Pagination stopped: request timed out.")
                break
            except requests.exceptions.HTTPError as exc:
                if not all_records:
                    return self._make_error(source, f"HTTP {resp.status_code}: {exc}")
                warnings.append(f"Pagination stopped at page {pages_fetched + 1}: HTTP {resp.status_code}.")
                break
            except requests.exceptions.RequestException as exc:
                if not all_records:
                    return self._make_error(source, f"Request failed: {exc}")
                warnings.append(f"Pagination stopped: {exc}")
                break

            fmt = self._detect_format(resp, response_format)
            records, parse_warning = self._parse_response(resp, fmt, json_data_path)

            if records is None:
                if not all_records:
                    return self._make_error(source, parse_warning or "Failed to parse response.")
                warnings.append(f"Pagination stopped: could not parse page {pages_fetched + 1}.")
                break

            if parse_warning:
                warnings.append(parse_warning)

            all_records.extend(records)
            pages_fetched += 1

            if not paginate or pages_fetched >= MAX_PAGES:
                if pages_fetched >= MAX_PAGES and paginate:
                    warnings.append(f"Pagination capped at {MAX_PAGES} pages.")
                break

            # Advance to next page
            next_url = self._get_next_url(resp, pagination_type, next_url_key,
                                          current_url, current_params,
                                          offset_param, page_size_param, page_size,
                                          pages_fetched)
            if next_url is None:
                break   # no more pages

            if pagination_type == "next_url":
                current_url = next_url
                current_params = {}
            else:
                current_params = next_url   # offset-style returns updated params dict

        if not all_records:
            return self._make_error(source, "API returned no data.")

        try:
            df = pd.DataFrame(all_records)
        except Exception as exc:
            return self._make_error(source, f"Could not build DataFrame: {exc}")

        if paginate and pages_fetched > 1:
            warnings.append(f"Fetched {pages_fetched} pages · {len(df):,} total rows.")

        return self._make_success(
            df,
            source=source,
            warnings=warnings,
            metadata={
                "url": url,
                "method": method,
                "pages": pages_fetched,
                "format": fmt if 'fmt' in dir() else response_format,
            },
        )

    # ── response parsing ─────────────────────────────────────────────────

    def _parse_response(
        self, resp: requests.Response, fmt: str, json_data_path: str
    ) -> tuple[list[dict] | None, str | None]:
        warning = None

        if fmt == "csv":
            try:
                import io
                df = pd.read_csv(io.StringIO(resp.text))
                return df.to_dict(orient="records"), None
            except Exception as exc:
                return None, f"CSV parse error: {exc}"

        # JSON (default)
        try:
            data = resp.json()
        except Exception:
            return None, "Response is not valid JSON."

        # Traverse dot-path to reach the array
        if json_data_path:
            for key in json_data_path.split("."):
                if isinstance(data, dict) and key in data:
                    data = data[key]
                else:
                    warning = f"json_data_path '{json_data_path}' not found. Using top-level response."
                    data = resp.json()
                    break

        # Auto-find first list if response is a dict
        if isinstance(data, dict):
            list_keys = [k for k, v in data.items() if isinstance(v, list)]
            if list_keys:
                data = data[list_keys[0]]
                if not json_data_path:
                    warning = f"Auto-selected key '{list_keys[0]}' as data array."
            else:
                data = [data]   # single object → wrap in list

        if isinstance(data, list):
            if len(data) == 0:
                return [], warning
            # Flatten each record if it's a dict
            flat = [r if isinstance(r, dict) else {"value": r} for r in data]
            return flat, warning

        return None, "Could not find a list or object in the JSON response."

    # ── helpers ──────────────────────────────────────────────────────────

    def _build_headers(
        self, headers: dict, auth_type: str,
        token: str, api_key_header: str,
        user: str, pwd: str,
    ) -> dict:
        h = {"Accept": "application/json", **headers}
        if auth_type == "bearer" and token:
            h["Authorization"] = f"Bearer {token}"
        elif auth_type == "api_key" and token:
            h[api_key_header] = token
        elif auth_type == "basic" and user:
            import base64
            creds = base64.b64encode(f"{user}:{pwd}".encode()).decode()
            h["Authorization"] = f"Basic {creds}"
        return h

    def _detect_format(self, resp: requests.Response, hint: str) -> str:
        if hint != "auto":
            return hint
        ct = resp.headers.get("Content-Type", "")
        if "csv" in ct or "text/plain" in ct:
            return "csv"
        return "json"

    def _get_next_url(
        self, resp, ptype, next_key,
        current_url, current_params,
        offset_param, size_param, size, pages_done
    ):
        if ptype == "next_url":
            try:
                data = resp.json()
                nxt = data.get(next_key)
                return nxt if nxt else None
            except Exception:
                return None

        if ptype == "offset":
            new_params = dict(current_params)
            new_params[offset_param] = pages_done * size
            new_params[size_param] = size
            return new_params

        return None

    def _short_url(self, url: str) -> str:
        try:
            from urllib.parse import urlparse
            p = urlparse(url)
            path = p.path[:40] + "…" if len(p.path) > 40 else p.path
            return f"{p.netloc}{path}"
        except Exception:
            return url[:50]