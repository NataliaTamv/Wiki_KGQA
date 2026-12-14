import os
import re
import time

import requests

try:
    from settings_run import config
    _USER_AGENT = getattr(config, "USER_AGENT", "kgqa-thesis/0.1")
except Exception:  
    _USER_AGENT = "kgqa-thesis/0.1"

DEFAULT_ENDPOINT = "http://155.207.113.40:7001"


def _cfg(name: str, default=None):
    
    try:
        value = getattr(config, name)
        if value:
            return value
    except Exception:
        pass
    return os.getenv(name, default)


def _endpoints() -> list[str]:
    endpoints = [_cfg("WIKIKGQA_ENDPOINT", DEFAULT_ENDPOINT)]
    fallback = _cfg("SPARQL_FALLBACK_ENDPOINT")
    if fallback:
        endpoints.append(fallback)
    return endpoints


def _auth_headers() -> dict:
   
    token = _cfg("WIKIKGQA_TOKEN")
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def _strip_qlever_term(term):

    if term is None:
        return None
    if not isinstance(term, str):
        return str(term)
    if term.startswith("<") and term.endswith(">"):
        return term[1:-1]
    if term.startswith('"'):
        end = term.rfind('"')
        if end > 0:
            return term[1:end]
    return term


def _parse_response(data: dict) -> list[dict]:
    # Standard SPARQL results JSON 
    if "results" in data and "bindings" in data["results"]:
        return [
            {var: val.get("value") for var, val in binding.items()}
            for binding in data["results"]["bindings"]
        ]

    if "selected" in data and "res" in data:
        variables = [v.lstrip("?") for v in data["selected"]]
        rows = []
        for row in data["res"]:
            rows.append(
                {
                    var: _strip_qlever_term(cell)
                    for var, cell in zip(variables, row)
                    if cell is not None
                }
            )
        return rows
    # ASK queries
    if "boolean" in data:
        return [{"boolean": str(data["boolean"]).lower()}]
    return []


# [strip_service]
_SVC_RE = re.compile(r"SERVICE\s+wikibase:label\s*\{", re.I)


def _strip_label_service(query: str) -> str:
    """Αφαιρεί κάθε `SERVICE wikibase:label { ... }` (ισορροπημένες αγκύλες). Χωρίς τέτοιο block επιστρέφει το ίδιο string."""
    out = query
    while True:
        m = _SVC_RE.search(out)
        if not m:
            return out
        depth, i = 1, m.end()
        while i < len(out) and depth:
            depth += (out[i] == "{") - (out[i] == "}")
            i += 1
        if depth:      # μη ισορροπημένες αγκύλες: δεν αγγίζουμε τίποτα
            return query
        out = out[:m.start()] + out[i:]


def _strip_enabled() -> bool:
    return os.getenv("STRIP_LABEL_SERVICE", "off").lower() in ("on", "1", "true", "yes")


def _run_once(endpoint: str, query: str, timeout: int) -> list[dict]:
    if _strip_enabled():   # [strip_service]
        query = _strip_label_service(query)
   
    headers = {
        "Accept": _cfg("WIKIKGQA_ACCEPT", "application/qlever-results+json"),
        "Content-Type": "application/sparql-query",
        "User-Agent": _USER_AGENT,
        **_auth_headers(),
    }
    response = requests.post(
        endpoint,
        data=query.encode("utf-8"),  
        headers=headers,
        timeout=timeout,
    )
    response.raise_for_status()
    return _parse_response(response.json())


def _syntax_error_message(response) -> str:
    
    try:
        data = response.json()
        message = data.get("exception")
        if message:
            return str(message)[:400]
    except Exception:
        pass
    return (response.text or "").strip()[:400]


def run_sparql_checked(
    query: str,
    timeout: int = 60,
    max_retries: int = 2,
) -> tuple[list[dict], str | None]:
    
    last_error = None
    syntax_error = None

    for endpoint in _endpoints():
        for attempt in range(max_retries):
            try:
                return _run_once(endpoint, query, timeout), None
            except requests.HTTPError as e:
                last_error = e
                status = e.response.status_code if e.response is not None else None
                body = ""
                if e.response is not None:
                    body = (e.response.text or "").strip()[:800]
                print(f"[sparql_executor] HTTP {status} στο {endpoint}: {e}")
                if body:
                    print(f"[sparql_executor] Απάντηση server: {body}")
                if status == 400 and e.response is not None:
                    syntax_error = _syntax_error_message(e.response)
                if status in (400, 401, 403):
                    break  
                time.sleep(2 * (attempt + 1))
            except (requests.Timeout, requests.ConnectionError) as e:
                last_error = e
                print(
                    f"[sparql_executor] Timeout/σύνδεση στο {endpoint} "
                    f"(προσπάθεια {attempt + 1}/{max_retries}): {e}"
                )
                time.sleep(2 * (attempt + 1))
            except Exception as e:
                last_error = e
                print(f"[sparql_executor] Σφάλμα στο {endpoint}: {e}")
                break

    print(f"[sparql_executor] Τελική αποτυχία. Τελευταίο σφάλμα: {last_error}")
    return [], syntax_error


def run_sparql(
    query: str,
    timeout: int = 60,
    max_retries: int = 2,
    prefer_fallback_first: bool = False,  
) -> list[dict]:
    
    return run_sparql_checked(query, timeout=timeout, max_retries=max_retries)[0]


# [count_zero] Ένα COUNT που δίνει 0 αντιμετωπίζεται ως κενό αποτέλεσμα (για να ξαναδοκιμάσει το pipeline). Βλ. apply_15_count_zero.py
import re as _cz_re

COUNT_ZERO_RETRY = os.getenv("COUNT_ZERO_RETRY", "off").lower() in ("on", "1", "true")
_COUNT_ZERO_LOG = []          # (query, rows) των COUNT=0 της τρέχουσας ερώτησης (το αδειάζει το pipeline)


def _count_zero(query, rows) -> bool:
    if not (isinstance(rows, list) and len(rows) == 1 and isinstance(rows[0], dict) and len(rows[0]) == 1):
        return False
    if not _cz_re.search(r"\bCOUNT\s*\(", query or "", _cz_re.I):
        return False
    try:
        return float(next(iter(rows[0].values()))) == 0.0
    except (TypeError, ValueError):
        return False


_CZ_PLAIN = [0]       # >0 όσο τρέχει κλήση μέσω run_sparql (εσωτερικά queries): εκεί ΔΕΝ εφαρμόζεται ο κανόνας
_cz_orig_run_sparql_checked = run_sparql_checked


def run_sparql_checked(query, *args, **kwargs):
    rows, err = _cz_orig_run_sparql_checked(query, *args, **kwargs)
    if COUNT_ZERO_RETRY and not err and not _CZ_PLAIN[0] and _count_zero(query, rows):
        _COUNT_ZERO_LOG.append((query, rows))
        return [], err
    return rows, err


_cz_orig_run_sparql = run_sparql


def run_sparql(query, *args, **kwargs):
    _CZ_PLAIN[0] += 1
    try:
        return _cz_orig_run_sparql(query, *args, **kwargs)
    finally:
        _CZ_PLAIN[0] -= 1


# [cost_counters] Μετρητές ερωτημάτων προς τον endpoint (δεν αλλάζουν τη συμπεριφορά).
import time as _cc_time

COST = {"queries": 0, "seconds": 0.0}
_cc_orig_run_sparql_checked = run_sparql_checked


def run_sparql_checked(query, *args, **kwargs):
    _t = _cc_time.time()
    try:
        return _cc_orig_run_sparql_checked(query, *args, **kwargs)
    finally:
        COST["queries"] += 1
        COST["seconds"] += _cc_time.time() - _t


if __name__ == "__main__":
   
    print(run_sparql("SELECT * WHERE { ?s ?p ?o } LIMIT 1"))