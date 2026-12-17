from __future__ import annotations

import asyncio
import atexit
import contextlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from . import chatgpt
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec

# Local fork addition: plans through the user's own signed-in Claude Code CLI
# (`claude -p`), one locked-down process per turn. Personal use only.

DEFAULT_MODEL = "haiku"
TURN_TIMEOUT_S = 120.0
SIGN_IN_HINT = "Install Claude Code and sign in (run `claude`, then /login), then try again."
STANDBY_MAX_AGE_S = 300.0

# The safety gate asks the user before any typed text that holds a line break,
# and refuses the line when nobody answers. A separate Return goes through the
# gate's normal check of the focused field instead (an address bar or search
# field does not ask).
PLANNER_HINT = (
    "Never put \\n at the end of type text to submit it. Type the text, then write press return on its own line.\n"
    "Confirmed commands lists what already ran: never repeat a line that is confirmed (ok), with or without a "
    "different spelling. After a click that is confirmed (ok), look at the new screenshot before anything else: "
    "if it shows what the task asked for (for example the video's own page), write done. An error of "
    "stale_target means the screen changed under that spot, so the earlier action probably worked or something "
    "there is moving: read the screenshot again and pick a still target.\n"
    "To open a video or a search result, click its title text, not its thumbnail: thumbnails play previews "
    "and keep changing.\n"
    "You have few turns. Write several lines in one turn when the next steps do not depend on what the screen "
    "shows, and never spend a turn on a wait alone: put wait 2500 on the same turn, right after the open or "
    "click it follows. Every line must be a command: to tell the user something write say \"...\" and then "
    "done \"...\", never plain sentences.\n"
    'To load a web page, write open "https://..." with the full address: it loads in the browser with no typing '
    "and no Return. Go straight to the page you need, such as a site's search address with the query in it, "
    "instead of typing into an address bar or clicking through a home page. A Return you press while the focused "
    "field is not listed in the elements is held for the user to confirm, so avoid needing one.\n"
    "In Background mode an app you opened can stay behind other windows and not show in the screenshot. It still "
    "receives your keys. Never click where you cannot see the target: if the page you need is hidden, finish what "
    "keys can do, then use say to ask the user to bring that window forward or switch to Drive mode, and write done."
)

# No tools, no MCP servers, no slash commands, no user or project settings,
# nothing saved to disk: the CLI can only read the prompt and write text.
_LOCKDOWN = (
    "-p",
    "--input-format", "stream-json",
    "--output-format", "stream-json",
    "--verbose",
    "--include-partial-messages",
    "--tools", "",
    "--strict-mcp-config",
    "--disable-slash-commands",
    "--no-session-persistence",
    "--setting-sources", "",
)  # fmt: skip


def find_claude(env: dict[str, str] | None = None, home: Path | None = None) -> str | None:
    if chatgpt.ownership_issue():
        return None
    env = os.environ if env is None else env
    explicit = (env.get("FREEFALL_CLAUDE_BIN") or "").strip()
    if explicit:
        p = os.path.expanduser(explicit)
        return chatgpt.trusted_executable(p) if os.path.isabs(p) else None
    seen: set[str] = set()
    for folder in [*chatgpt._candidate_dirs(home or Path.home()), *chatgpt._path_dirs(env)]:
        if folder in seen or not chatgpt._safe_owner(Path(folder)):
            continue
        seen.add(folder)
        found = chatgpt.trusted_executable(os.path.join(folder, "claude"))
        if found:
            return found
    return None


def child_env(claude: str, max_tokens: int, env: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ if env is None else env
    # chatgpt.child_env keeps only what a CLI needs to run: no API keys reach
    # it, so the CLI uses its own sign-in (the Claude plan), never a key.
    out = chatgpt.child_env(claude, env)
    if env.get("CLAUDE_CONFIG_DIR"):
        out["CLAUDE_CONFIG_DIR"] = env["CLAUDE_CONFIG_DIR"]
    out["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(max_tokens)
    return out


def build_input(messages: list[Message], images: Sequence[Frame]) -> tuple[str, dict[str, Any]]:
    system = "\n\n".join(m.content for m in messages if m.role == "system")
    convo = [m for m in messages if m.role != "system"]
    # stream-json input takes user messages only, so earlier turns go in as
    # labelled text ahead of the newest user message.
    last = convo[-1].content if convo and convo[-1].role == "user" else ""
    earlier = convo[:-1] if last else convo
    parts = []
    if earlier:
        lines = "\n\n".join(f"[{'you' if m.role == 'assistant' else 'user'}]\n{m.content}" for m in earlier)
        parts.append(f"Earlier in this task:\n\n{lines}")
    if last:
        parts.append(last if not earlier else f"Now:\n\n{last}")
    content: list[dict[str, Any]] = [
        {"type": "image", "source": {"type": "base64", "media_type": f.mime, "data": f.b64()}} for f in images
    ]
    content.append({"type": "text", "text": "\n\n".join(parts) or "Continue."})
    return system, {"type": "user", "message": {"role": "user", "content": content}}


class ClaudeCodeProvider:
    supports_images = True
    supports_audio_in = False

    def __init__(self, model: str, claude: str | None = None):
        self.model = model or DEFAULT_MODEL
        self.name = f"claude-code:{self.model}"
        self._claude = claude
        self._cwd: str | None = None
        self.timing = StreamTiming()

    def _workdir(self) -> str:
        # An empty folder of its own: no CLAUDE.md or project files to pick up.
        if self._cwd is None or not os.path.isdir(self._cwd):
            self._cwd = tempfile.mkdtemp(prefix="freefall-claude-")
        return self._cwd

    async def _spawn(self, key: tuple) -> asyncio.subprocess.Process:
        claude, model, system, max_tokens = key
        return await asyncio.create_subprocess_exec(
            claude,
            *_LOCKDOWN,
            "--model",
            model,
            "--system-prompt",
            system,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=child_env(claude, max_tokens),
            cwd=self._workdir(),
            limit=16 * 1024 * 1024,
        )

    async def _refill(self, key: tuple) -> None:
        with contextlib.suppress(OSError):
            proc = await self._spawn(key)
            _standby.drop()
            _standby.key, _standby.proc, _standby.born = key, proc, time.monotonic()

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        claude = self._claude or find_claude()
        if not claude:
            raise ProviderError(f"Freefall could not find a trusted Claude Code CLI. {SIGN_IN_HINT}")
        self._claude = claude
        self.timing = StreamTiming()
        system, user = build_input(messages, images)
        system = f"{system}\n\n{PLANNER_HINT}" if system else PLANNER_HINT
        key = (claude, self.model, system, max_tokens)
        proc = _standby.take(key)
        if proc is None:
            try:
                proc = await self._spawn(key)
            except OSError as exc:
                raise ProviderError(f"could not start the Claude Code CLI ({type(exc).__name__})") from exc
        # Start the next turn's process now, while this turn is answered.
        if _standby.filling is None or _standby.filling.done():
            _standby.filling = asyncio.create_task(self._refill(key))
        finished = False
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write((json.dumps(user) + "\n").encode())
            await proc.stdin.drain()
            proc.stdin.close()
            async with asyncio.timeout(TURN_TIMEOUT_S):
                async for raw in proc.stdout:
                    try:
                        ev = json.loads(raw)
                    except ValueError:
                        continue
                    if not isinstance(ev, dict):
                        continue
                    kind = ev.get("type")
                    if kind == "system" and ev.get("subtype") == "init":
                        self.timing.mark_headers()
                        # Refuse to go on if the lockdown did not take.
                        if ev.get("tools") or ev.get("mcp_servers"):
                            raise ProviderError("the Claude Code CLI started with tools or MCP servers; refusing to use it")
                    elif kind == "stream_event":
                        inner = ev.get("event") or {}
                        what = inner.get("type")
                        delta = inner.get("delta") or {}
                        if what == "content_block_delta" and delta.get("type") == "text_delta":
                            text = delta.get("text")
                            if isinstance(text, str) and text:
                                self.timing.mark_token()
                                yield text
                        elif what == "message_start":
                            usage = (inner.get("message") or {}).get("usage") or {}
                            self.timing.input_tokens = usage.get("input_tokens")
                        elif what == "message_delta":
                            self.timing.output_tokens = (inner.get("usage") or {}).get("output_tokens")
                            if delta.get("stop_reason") == "max_tokens":
                                self.timing.truncated = True
                    elif kind == "result":
                        if ev.get("is_error"):
                            detail = str(ev.get("result") or ev.get("subtype") or "unknown error")[:300]
                            hint = f" {SIGN_IN_HINT}" if "log" in detail.lower() and "in" in detail.lower() else ""
                            raise ProviderError(f"Claude Code CLI error: {detail}.{hint}")
                        self.timing.mark_done()
                        finished = True
                        return
            code = await proc.wait()
            err = (await proc.stderr.read()).decode(errors="replace").strip()[-300:] if proc.stderr else ""
            raise ProviderError(f"the Claude Code CLI ended early (exit {code}): {err or 'no output'}. {SIGN_IN_HINT}")
        except TimeoutError as exc:
            raise ProviderError(f"the Claude Code CLI did not answer within {TURN_TIMEOUT_S:.0f} s") from exc
        finally:
            # Also runs when the brain cancels the turn (the user spoke or pressed Esc).
            if proc.returncode is None:
                if not finished:
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(proc.wait(), 5)


class _Standby:
    def __init__(self) -> None:
        self.key: tuple | None = None
        self.proc: asyncio.subprocess.Process | None = None
        self.born = 0.0
        self.filling: asyncio.Task | None = None

    def drop(self) -> None:
        proc, self.proc, self.key = self.proc, None, None
        if proc is not None and proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()

    def take(self, key: tuple) -> asyncio.subprocess.Process | None:
        proc = self.proc
        fresh = time.monotonic() - self.born < STANDBY_MAX_AGE_S
        if proc is None or self.key != key or proc.returncode is not None or not fresh:
            self.drop()
            return None
        self.proc, self.key = None, None
        return proc


# One idle CLI process, already started and waiting for its prompt on stdin,
# so the next turn skips the CLI's start-up time. It ends when its stdin
# closes, so it never outlives the brain.
_standby = _Standby()
atexit.register(_standby.drop)


def create(model: str, config: Any) -> ClaudeCodeProvider:
    return ClaudeCodeProvider(model)
