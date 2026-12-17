from __future__ import annotations

import asyncio
import contextlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from . import chatgpt
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec

# Local fork addition: plans through the user's own signed-in Claude Code CLI
# (`claude -p`), one locked-down process per turn. Personal use only.

DEFAULT_MODEL = "haiku"
TURN_TIMEOUT_S = 120.0
SIGN_IN_HINT = "Install Claude Code and sign in (run `claude`, then /login), then try again."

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
        argv = [claude, *_LOCKDOWN, "--model", self.model]
        if system:
            argv += ["--system-prompt", system]
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=child_env(claude, max_tokens),
                cwd=self._workdir(),
                limit=16 * 1024 * 1024,
            )
        except OSError as exc:
            raise ProviderError(f"could not start the Claude Code CLI ({type(exc).__name__})") from exc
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


def create(model: str, config: Any) -> ClaudeCodeProvider:
    return ClaudeCodeProvider(model)
