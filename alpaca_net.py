"""
Explicit timeouts and short retries for Alpaca API calls (added 2026-12-13).

Why: alpaca_trade_api's REST client sends every request with no timeout ("connect timeout=None" in the
logs). When Alpaca couldn't be reached on Saturday 12 Dec 2026 (about 19:30-21:05 UK time), each call
waited ~2 minutes for the operating system to give up and then crashed with a long traceback. During
market hours that could leave a trading run hanging, or stopping halfway through its orders.

harden(api) wraps the client's HTTP session so that:
- every request has a timeout: CONNECT_TIMEOUT seconds to connect, READ_TIMEOUT seconds to read;
- a request that never connected (so never reached Alpaca) is retried up to RETRIES times,
  RETRY_WAIT seconds apart, whatever its kind;
- reads (GET/HEAD/DELETE, which are safe to repeat) are also retried after a read timeout or a
  dropped connection;
- an order (POST/PATCH) that timed out or dropped AFTER connecting is NOT retried: Alpaca may
  already have accepted it, and a retry could place it twice. The error goes back to the caller.

Worst case per call while Alpaca is down: 3 tries x 10 s + 2 x 3 s waits = about 36 s, instead of
about 2 minutes with no retry.

unreachable(e) says whether an exception means Alpaca couldn't be reached, so a script can log one
clear line and stop instead of printing a traceback.
"""
import time

import requests
from urllib3.exceptions import NewConnectionError

CONNECT_TIMEOUT = 10     # seconds to open the connection
READ_TIMEOUT    = 30     # seconds to wait for the answer
RETRIES         = 2      # extra tries after the first
RETRY_WAIT      = 3      # seconds between tries
SAFE_TO_REPEAT  = {'GET', 'HEAD', 'OPTIONS', 'DELETE'}
NETWORK_ERRORS  = (requests.exceptions.ConnectionError, requests.exceptions.Timeout)


def _never_sent(e):
    """True if the request failed before a connection was made, so Alpaca never saw it."""
    if isinstance(e, requests.exceptions.ConnectTimeout):
        return True
    reason = getattr(e.args[0], 'reason', None) if e.args else None
    return isinstance(reason, NewConnectionError)


def unreachable(e):
    """True if this exception means Alpaca couldn't be reached (after any retries)."""
    return isinstance(e, NETWORK_ERRORS)


def harden(api, connect=CONNECT_TIMEOUT, read=READ_TIMEOUT, retries=RETRIES, wait=RETRY_WAIT):
    """Add timeouts and safe retries to an alpaca_trade_api REST client. Returns the client."""
    session = getattr(api, '_session', None)
    if session is None or getattr(session, '_alpaca_net_hardened', False):
        return api
    send = session.request

    def request(method, url, *args, **kwargs):
        if kwargs.get('timeout') is None:
            kwargs['timeout'] = (connect, read)
        attempt = 0
        while True:
            try:
                return send(method, url, *args, **kwargs)
            except NETWORK_ERRORS as e:
                repeatable = _never_sent(e) or str(method).upper() in SAFE_TO_REPEAT
                if attempt >= retries or not repeatable:
                    raise
                attempt += 1
                path = str(url).split('.markets', 1)[-1][:60]
                print(f"  ⚠️  Alpaca {method} {path}: {type(e).__name__} — retry {attempt}/{retries} in {wait}s")
                time.sleep(wait)

    session.request = request
    session._alpaca_net_hardened = True
    return api
