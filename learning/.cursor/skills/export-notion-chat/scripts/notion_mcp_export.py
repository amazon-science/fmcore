#!/usr/bin/env python3
"""Export Notion AI sessions to disk by calling the hosted Notion MCP server directly.

Usage:
    python .cursor/skills/export-notion-chat/scripts/notion_mcp_export.py login    # once
    python .cursor/skills/export-notion-chat/scripts/notion_mcp_export.py status
    python .cursor/skills/export-notion-chat/scripts/notion_mcp_export.py logout
    python .cursor/skills/export-notion-chat/scripts/notion_mcp_export.py find "TOPIC" [--lookback 7d]
    python .cursor/skills/export-notion-chat/scripts/notion_mcp_export.py export SESSION_URL [-o OUT_DIR]
    python .cursor/skills/export-notion-chat/scripts/notion_mcp_export.py tools
    python .cursor/skills/export-notion-chat/scripts/notion_mcp_export.py call TOOL '{"json": "args"}'

Auth: sign in once. OAuth tokens live in the OS keychain (service
"notion-mcp-export"); the access token is refreshed silently via the cached
refresh token. Only `login` ever opens a browser. The public client
registration is in ~/.config/notion-mcp-export/client.json (0600).

Event content is streamed straight to disk; nothing passes through an LLM context.
"""

import argparse
import asyncio
import contextlib
import json
import logging
import os
import re
import sys
import threading
import time
import webbrowser
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx2
from mcp.client.auth import OAuthClientProvider, TokenStorage
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.auth import (
    AuthorizationCodeResult,
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthToken,
)

SERVER_URL = "https://mcp.notion.com/mcp"
CONFIG_DIR = Path.home() / ".config" / "notion-mcp-export"
CALLBACK_PORT = 53682
REDIRECT_URI = f"http://127.0.0.1:{CALLBACK_PORT}/callback"

KEYCHAIN_SERVICE = "notion-mcp-export"
KEYCHAIN_ACCOUNT = "oauth-tokens"


def _keyring():
    """Return the OS keyring module if a real (secure) backend exists, else None."""
    try:
        import keyring
        from keyring.backends import fail
    except ImportError:
        return None
    return None if isinstance(keyring.get_keyring(), fail.Keyring) else keyring


class SecureTokenStorage(TokenStorage):
    """Tokens (secrets) -> OS keychain. Client registration (public id) -> 0600 file.

    Falls back to a 0600 file for tokens only when no keychain backend exists.
    Stores an absolute `expires_at` so a restarted process knows to refresh.
    """

    def __init__(self, directory: Path):
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.dir, 0o700)
        self.kr = _keyring()
        self._migrate_plaintext_tokens()

    def _read(self, name: str):
        path = self.dir / name
        return json.loads(path.read_text()) if path.exists() else None

    def _write(self, name: str, data: dict) -> None:
        # Atomic write, created 0600 from the start (no world-readable window).
        path, tmp = self.dir / name, self.dir / f".{name}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)

    # --- token record: {"token": {...OAuthToken...}, "expires_at": unix_ts|None} ---
    def load_record(self) -> dict | None:
        if self.kr:
            raw = self.kr.get_password(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
            return json.loads(raw) if raw else None
        return self._read("tokens.json")

    def _save_record(self, record: dict) -> None:
        if self.kr:
            self.kr.set_password(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT, json.dumps(record))
        else:
            self._write("tokens.json", record)

    def clear(self) -> None:
        if self.kr:
            with contextlib.suppress(Exception):
                self.kr.delete_password(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
        (self.dir / "tokens.json").unlink(missing_ok=True)

    def _migrate_plaintext_tokens(self) -> None:
        """One-time move of a legacy tokens.json into the keychain, then delete it."""
        legacy = self._read("tokens.json")
        if not (self.kr and legacy):
            return
        record = legacy if "token" in legacy else {"token": legacy, "expires_at": None}
        self._save_record(record)
        (self.dir / "tokens.json").unlink()
        print("Moved cached Notion tokens into the OS keychain.", file=sys.stderr)

    async def get_tokens(self) -> OAuthToken | None:
        rec = self.load_record()
        return OAuthToken.model_validate(rec["token"]) if rec else None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        exp = time.time() + int(tokens.expires_in) if tokens.expires_in else None
        self._save_record({"token": tokens.model_dump(mode="json", exclude_none=True),
                           "expires_at": exp})

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        data = self._read("client.json")
        return OAuthClientInformationFull.model_validate(data) if data else None

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        self._write("client.json", client_info.model_dump(mode="json", exclude_none=True))


class _CallbackHandler(BaseHTTPRequestHandler):
    result: dict = {}
    done = threading.Event()

    def do_GET(self):  # noqa: N802
        query = parse_qs(urlparse(self.path).query)
        if "code" not in query and "error" not in query:
            self.send_response(404)
            self.end_headers()
            return
        _CallbackHandler.result = {k: v[0] for k, v in query.items()}
        _CallbackHandler.done.set()
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(b"<h2>Notion authorized. You can close this tab.</h2>")

    def log_message(self, *args):
        pass


_server: HTTPServer | None = None


async def _redirect_handler(auth_url: str) -> None:
    # Start the listener BEFORE opening the browser so a fast redirect isn't missed.
    global _server
    _CallbackHandler.done.clear()
    _server = HTTPServer(("127.0.0.1", CALLBACK_PORT), _CallbackHandler)
    threading.Thread(target=_server.serve_forever, daemon=True).start()
    print(f"\nOpening browser for Notion authorization:\n{auth_url}\n", file=sys.stderr)
    webbrowser.open(auth_url)


async def _callback_handler() -> AuthorizationCodeResult:
    try:
        await asyncio.to_thread(_CallbackHandler.done.wait, 600)
    finally:
        if _server:
            _server.shutdown()
            _server.server_close()
    res = _CallbackHandler.result
    if "code" not in res:
        raise RuntimeError(f"OAuth failed: {res or 'timed out'}")
    return AuthorizationCodeResult(code=res["code"], state=res.get("state"), iss=res.get("iss"))


class PersistentOAuthProvider(OAuthClientProvider):
    """Restore the stored expiry on startup.

    The SDK loads tokens but not their expiry, so after a restart an expired
    access token looks valid, the server returns 401, and the SDK jumps straight
    to a full browser login instead of using the refresh token. Restoring the
    expiry (minus a safety margin) makes it refresh silently.
    """

    async def _initialize(self) -> None:
        await super()._initialize()
        rec = self.context.storage.load_record()
        exp = rec.get("expires_at") if rec else None
        # Unknown expiry (legacy record) -> treat as expired so we refresh once.
        # Must be a truthy past timestamp: the SDK treats 0/None as "never expires".
        self.context.token_expiry_time = (exp - 60) if exp else (1.0 if rec else None)


def _auth_provider(interactive: bool = True) -> OAuthClientProvider:
    metadata = OAuthClientMetadata(
        client_name="notion-mcp-export (local CLI)",
        redirect_uris=[REDIRECT_URI],
        grant_types=["authorization_code", "refresh_token"],
        response_types=["code"],
        token_endpoint_auth_method="none",
    )
    return PersistentOAuthProvider(
        server_url=SERVER_URL,
        client_metadata=metadata,
        storage=SecureTokenStorage(CONFIG_DIR),
        redirect_handler=_redirect_handler if interactive else _no_browser,
        callback_handler=_callback_handler,
    )


class LoginRequired(Exception):
    pass


async def _no_browser(auth_url: str) -> None:
    raise LoginRequired()


def _run(coro) -> None:
    """asyncio.run that turns a (possibly task-group-wrapped) LoginRequired into one clean line."""
    try:
        asyncio.run(coro)
    except BaseException as e:  # noqa: BLE001
        def has_login_required(x):
            if isinstance(x, LoginRequired):
                return True
            return isinstance(x, BaseExceptionGroup) and any(has_login_required(s) for s in x.exceptions)
        if has_login_required(e) or has_login_required(e.__context__):
            sys.exit("ERROR: Notion sign-in required (no valid or refreshable token cached). "
                     "Run the `login` command, then retry.")
        raise


class Notion:
    """Thin async wrapper: `async with Notion() as n: await n.call(name, args)`."""

    def __init__(self, interactive: bool = False):
        # Only `login` may open a browser; other commands fail fast instead of
        # hanging an agent for 10 minutes on an unseen OAuth page.
        self.interactive = interactive

    async def __aenter__(self):
        self._stack = contextlib.AsyncExitStack()
        try:
            http = await self._stack.enter_async_context(httpx2.AsyncClient(
                auth=_auth_provider(self.interactive), timeout=httpx2.Timeout(60.0, read=300.0)
            ))
            read, write = await self._stack.enter_async_context(
                streamable_http_client(SERVER_URL, http_client=http)
            )
            self.session = await self._stack.enter_async_context(ClientSession(read, write))
            await self.session.initialize()
        except BaseException:
            await self._stack.aclose()  # clean shutdown in the same task
            raise
        return self

    async def __aexit__(self, *exc):
        await self._stack.__aexit__(*exc)

    async def call(self, name: str, args: dict) -> str:
        """Call a tool and return its concatenated text content."""
        result = await self.session.call_tool(name, args)
        text = "\n".join(getattr(c, "text", "") for c in result.content)
        if getattr(result, "is_error", False):
            raise RuntimeError(f"{name} failed: {text[:500]}")
        return text

    @staticmethod
    def unwrap(text: str) -> str:
        """Session tools return {"result": "..."}; unwrap to the inner string."""
        try:
            data = json.loads(text)
            return data.get("result", text) if isinstance(data, dict) else text
        except json.JSONDecodeError:
            return text

    async def resolve(self, suffix: str) -> str:
        """Find the server's tool name ending in `suffix` (prefix may vary)."""
        if not hasattr(self, "_tools"):
            self._tools = [t.name for t in (await self.session.list_tools()).tools]
        for name in self._tools:
            if name == suffix or name.endswith(suffix):
                return name
        raise RuntimeError(f"No tool matching '{suffix}'. Available: {self._tools}")


EVENT_LINE = re.compile(r"^(\d+) ([a-z_]+\.[a-z_]+): ")
NEXT_BEFORE = re.compile(r"next_before_sequence:\s*(\d+)")


async def list_all_events(n: Notion, session_url: str) -> list[tuple[int, str]]:
    """Page backwards from the latest event until no `next_before_sequence` remains."""
    tool = await n.resolve("list-session-events")
    events: dict[int, str] = {}
    before = None
    while True:
        args = {"session_url": session_url, "count": 100}
        if before:
            args["before_sequence"] = before
        page = n.unwrap(await n.call(tool, args))
        for line in page.splitlines():
            m = EVENT_LINE.match(line)
            if m:
                events[int(m.group(1))] = m.group(2)
        nxt = NEXT_BEFORE.search(page)
        if not nxt or (before and int(nxt.group(1)) >= before):
            break
        before = int(nxt.group(1))
    return sorted(events.items())


async def read_events(n: Notion, session_url: str, seqs: list[int], concurrency: int = 6):
    """Fetch the full content of each event, with bounded parallelism."""
    tool = await n.resolve("read-session-event")
    sem = asyncio.Semaphore(concurrency)
    out: dict[int, str] = {}

    async def one(seq: int):
        async with sem:
            try:
                out[seq] = n.unwrap(await n.call(tool, {"session_url": session_url, "sequence": seq}))
            except Exception as e:  # keep going; record the failure
                out[seq] = f"event_sequence: {seq}\n[EXPORT ERROR] {e}"
            print(f"  read {len(out)}/{len(seqs)}", end="\r", file=sys.stderr)

    await asyncio.gather(*(one(s) for s in seqs))
    print(file=sys.stderr)
    return out


def parse_event(raw: str) -> dict:
    """Split 'key: value' header lines (event_sequence/type/tool_name) from the body."""
    meta, lines = {}, raw.splitlines()
    i = 0
    while i < len(lines) and i < 4:
        m = re.match(r"^(event_sequence|type|tool_name): (.*)$", lines[i])
        if not m:
            break
        meta[m.group(1)] = m.group(2)
        i += 1
    meta["body"] = "\n".join(lines[i:])
    return meta


def write_markdown(path: Path, session_url: str, records: list[dict], full: bool) -> None:
    """Conversation-only transcript; tool traffic is summarized unless --full."""
    parts = [f"# Notion AI session export\n\n- Session: `{session_url}`\n- Events: {len(records)}\n"]
    for r in records:
        kind, body = r.get("type", "?"), r["body"].replace("<br />", "\n")
        if kind == "user.message":
            parts.append(f"\n---\n\n## User (#{r['seq']})\n\n{body}\n")
        elif kind == "agent.message":
            parts.append(f"\n## Notion AI (#{r['seq']})\n\n{body}\n")
        elif full and kind.endswith(("tool_use", "tool_result")):
            label = f"{kind} {r.get('tool_name', '')}".strip()
            parts.append(f"\n<details><summary>{label} (#{r['seq']})</summary>\n\n```\n{body}\n```\n</details>\n")
    path.write_text("".join(parts))


async def cmd_export(session_url: str, out_dir: Path, full: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    async with Notion() as n:
        print("Listing events...", file=sys.stderr)
        index = await list_all_events(n, session_url)
        print(f"Found {len(index)} events. Reading each in full...", file=sys.stderr)
        raw = await read_events(n, session_url, [s for s, _ in index])

    records = []
    for seq, kind in index:
        rec = parse_event(raw[seq])
        rec.setdefault("type", kind)
        rec["seq"] = seq
        records.append(rec)

    with (out_dir / "events.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_markdown(out_dir / "transcript.md", session_url, records, full=False)
    write_markdown(out_dir / "transcript_full.md", session_url, records, full=True)
    print(f"Wrote {out_dir}/events.jsonl, transcript.md, transcript_full.md", file=sys.stderr)
    print_summary(records)


def print_summary(records: list[dict]) -> None:
    """Completeness report, so callers never need to open the export files."""
    types = Counter(r["type"] for r in records)
    agent = [r for r in records if r["type"] == "agent.message"]
    print("\n=== EXPORT SUMMARY ===")
    print(f"events: {len(records)}  (seq {records[0]['seq']}..{records[-1]['seq']})")
    print(f"user.message: {types['user.message']}  agent.message: {types['agent.message']}")
    print(f"tool events: {types['agent.tool_use'] + types['agent.tool_result']}")
    print(f"read errors: {sum('[EXPORT ERROR]' in r['body'] for r in records)}")
    print(f"offloaded tool results (preview only): "
          f"{sum('Offloaded tool result' in r['body'] for r in records)}")
    if agent:
        print(f"last agent message tail: {agent[-1]['body'][-100:]!r}")


async def cmd_find(question: str, lookback: str | None) -> None:
    """Print one line per matching session: URL, last edited, title (deduplicated)."""
    async with Notion() as n:
        args = {"question": question, **({"lookback": lookback} if lookback else {})}
        data = json.loads(await n.call(await n.resolve("search-sessions"), args))
    seen = set()
    for m in data.get("matches", []):
        if m["sessionUrl"] not in seen:
            seen.add(m["sessionUrl"])
            print(f"{m['sessionUrl']}\t{m.get('lastEdited', '')}\t{m.get('title', '')}")
    if not seen:
        print("No matches. Retry with different wording or a longer --lookback.")


async def cmd_tools(interactive: bool = False) -> None:
    async with Notion(interactive=interactive) as n:
        names = [t.name for t in (await n.session.list_tools()).tools]
    if interactive:
        print(f"Signed in. {len(names)} Notion MCP tools available.")
    else:
        print("\n".join(names))


def cmd_status() -> None:
    """Report cache state without printing any secret."""
    st = SecureTokenStorage(CONFIG_DIR)
    rec = st.load_record()
    where = "macOS/OS keychain" if st.kr else f"{CONFIG_DIR}/tokens.json (0600; no keychain)"
    if not rec:
        print("NOT SIGNED IN. Run `login`.")
        return
    tok, exp = rec["token"], rec.get("expires_at")
    left = f"{(exp - time.time()) / 3600:.1f} h" if exp else "unknown"
    print(f"SIGNED IN. storage: {where}")
    print(f"access token valid for: {left} (auto-refreshed when expired)")
    print(f"refresh token cached: {'yes' if tok.get('refresh_token') else 'NO (re-login on expiry)'}")


def cmd_logout() -> None:
    SecureTokenStorage(CONFIG_DIR).clear()
    (CONFIG_DIR / "client.json").unlink(missing_ok=True)
    print("Removed cached Notion tokens and client registration.")


async def cmd_call(name: str, args_json: str) -> None:
    async with Notion() as n:
        print(await n.call(await n.resolve(name), json.loads(args_json)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("login", help="Run OAuth (opens browser) and cache tokens")
    sub.add_parser("status", help="Show whether a token is cached (prints no secrets)")
    sub.add_parser("logout", help="Delete cached tokens and client registration")
    sub.add_parser("tools", help="List MCP tools")
    c = sub.add_parser("call", help="Call any tool: call NAME '{json args}'")
    c.add_argument("name")
    c.add_argument("args", nargs="?", default="{}")
    f = sub.add_parser("find", help="Find Notion AI sessions by topic")
    f.add_argument("question")
    f.add_argument("--lookback", help="e.g. 1d, 7d, 30d (default: past year)")
    e = sub.add_parser("export", help="Export a Notion AI session to files")
    e.add_argument("session_url")
    e.add_argument("-o", "--out", type=Path, default=None)
    a = p.parse_args()
    if a.cmd != "login":  # SDK logs full OAuth tracebacks; we print one clean line instead
        logging.getLogger("mcp.client.auth").setLevel(logging.CRITICAL)

    if a.cmd == "login":
        _run(cmd_tools(interactive=True))
    elif a.cmd == "tools":
        _run(cmd_tools())
    elif a.cmd == "status":
        cmd_status()
    elif a.cmd == "logout":
        cmd_logout()
    elif a.cmd == "find":
        _run(cmd_find(a.question, a.lookback))
    elif a.cmd == "call":
        _run(cmd_call(a.name, a.args))
    else:
        sid = a.session_url.rstrip("/").split("/")[-1]
        out = a.out or Path.home() / "notion-exports" / sid  # outside any repo by default
        _run(cmd_export(a.session_url, out, full=True))


if __name__ == "__main__":
    main()
