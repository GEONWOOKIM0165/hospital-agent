"""Tiny, dependency-free readers for the Dockerfile and ``.dockerignore`` (static checks only).

The Docker daemon is not available in the offline test run, so these helpers let the tests reason about
what the build would do: which files enter the build context and which instructions each stage runs.
The ``.dockerignore`` matcher follows Docker's documented semantics (moby/patternmatcher): patterns are
anchored at the context root, ``*``/``?`` never cross ``/``, ``**`` spans any number of directories, a
pattern that matches a parent directory applies to everything below it, and the last matching line
wins (``!`` re-includes).
"""

from __future__ import annotations

import os
import posixpath
import re
import shlex
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from main.config import REPO_ROOT

DOCKERFILE = REPO_ROOT / "Dockerfile"
DOCKERIGNORE = REPO_ROOT / ".dockerignore"
COMPOSE_FILE = REPO_ROOT / "docker-compose.yml"
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"

_HEREDOC = re.compile(r"<<-?(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")


# ---------------------------------------------------------------------------------------------
# .dockerignore
# ---------------------------------------------------------------------------------------------
def _pattern_to_regex(pattern: str) -> re.Pattern[str]:
    out: list[str] = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**", i):
            i += 2
            if pattern.startswith("/", i):
                i += 1
                out.append("(?:.*/)?")
            else:
                out.append(".*")
            continue
        ch = pattern[i]
        if ch == "*":
            out.append("[^/]*")
        elif ch == "?":
            out.append("[^/]")
        elif ch == "[" and (end := pattern.find("]", i + 1)) != -1:
            body = pattern[i + 1 : end]
            out.append("[" + ("^" + body[1:] if body.startswith(("!", "^")) else body) + "]")
            i = end + 1
            continue
        else:
            out.append(re.escape(ch))
        i += 1
    return re.compile("^" + "".join(out) + "$")


@dataclass(frozen=True)
class DockerIgnore:
    rules: tuple[tuple[bool, str, re.Pattern[str]], ...]  # (is_exception, pattern, regex)

    @classmethod
    def parse(cls, text: str) -> DockerIgnore:
        rules = []
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            exception = line.startswith("!")
            pattern = posixpath.normpath(line[1:].strip() if exception else line).strip("/")
            rules.append((exception, pattern, _pattern_to_regex(pattern)))
        return cls(tuple(rules))

    @classmethod
    def load(cls, path: Path = DOCKERIGNORE) -> DockerIgnore:
        return cls.parse(path.read_text(encoding="utf-8"))

    def is_excluded(self, path: str) -> bool:
        """``path`` is relative to the build context, ``/``-separated."""
        parts = path.strip("/").split("/")
        candidates = ["/".join(parts[: k + 1]) for k in range(len(parts))]
        excluded = False
        for exception, _pattern, regex in self.rules:
            if any(regex.match(c) for c in candidates):
                excluded = not exception
        return excluded

    def _may_reinclude_below(self, directory: str) -> bool:
        """Could an exception (``!``) pattern match something inside the excluded ``directory``?"""
        for exception, pattern, _regex in self.rules:
            if not exception:
                continue
            literal = re.split(r"[*?\[]", pattern, maxsplit=1)[0]
            if pattern.startswith(directory + "/") or directory.startswith(literal):
                return True
        return False

    def context_files(self, root: Path = REPO_ROOT) -> list[str]:
        """Files of ``root`` that would be sent to the Docker daemon (sorted, ``/``-separated).

        Excluded directories are pruned unless an exception pattern may re-include something below them
        (the same shortcut Docker takes), so ``.venv``/``.git`` are never walked.
        """
        files = []
        for current, dirnames, filenames in os.walk(root):
            base = Path(current).relative_to(root).as_posix()
            prefix = "" if base == "." else base + "/"
            dirnames[:] = [
                d
                for d in dirnames
                if not self.is_excluded(prefix + d) or self._may_reinclude_below(prefix + d)
            ]
            files.extend(prefix + f for f in filenames if not self.is_excluded(prefix + f))
        return sorted(files)


# ---------------------------------------------------------------------------------------------
# Dockerfile
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Instruction:
    keyword: str  # upper-case, e.g. "RUN"
    args: str  # argument text, line continuations joined
    heredoc: str | None  # body of a ``<<'EOF'`` heredoc, if any
    line: int  # 1-based line of the instruction


def parse_dockerfile(text: str) -> list[Instruction]:
    lines = text.splitlines()
    out: list[Instruction] = []
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        start = i
        parts = [stripped]
        while parts[-1].endswith("\\") and i + 1 < len(lines):
            parts[-1] = parts[-1][:-1].rstrip()
            i += 1
            nxt = lines[i].strip()
            if nxt and not nxt.startswith("#"):  # comment lines inside a continuation are ignored
                parts.append(nxt)
        i += 1
        keyword, _, args = " ".join(parts).partition(" ")
        heredoc = None
        if match := _HEREDOC.search(args):
            body = []
            while i < len(lines) and lines[i].strip() != match.group(2):
                body.append(lines[i])
                i += 1
            i += 1  # terminator
            heredoc = "\n".join(body) + "\n"
        out.append(Instruction(keyword.upper(), args.strip(), heredoc, start + 1))
    return out


def load_dockerfile(path: Path = DOCKERFILE) -> list[Instruction]:
    return parse_dockerfile(path.read_text(encoding="utf-8"))


def split_stages(instructions: Iterable[Instruction]) -> list[list[Instruction]]:
    """Global ARGs before the first FROM are dropped; each stage starts with its FROM."""
    stages: list[list[Instruction]] = []
    for ins in instructions:
        if ins.keyword == "FROM":
            stages.append([ins])
        elif stages:
            stages[-1].append(ins)
    return stages


def env_of(stage: Iterable[Instruction]) -> dict[str, str]:
    env: dict[str, str] = {}
    for ins in stage:
        if ins.keyword == "ENV":
            for token in shlex.split(ins.args):
                key, sep, value = token.partition("=")
                if sep:
                    env[key] = value
    return env


def strip_options(args: str) -> str:
    """Drop leading ``--flag=value`` options (HEALTHCHECK, COPY ...)."""
    tokens = args.split(" ")
    while tokens and tokens[0].startswith("--"):
        tokens.pop(0)
    return " ".join(tokens)


def options_of(args: str) -> dict[str, str]:
    """Leading ``--flag=value`` options as a dict (``--timeout=5s`` -> ``{"timeout": "5s"}``)."""
    out: dict[str, str] = {}
    for token in args.split(" "):
        if not token.startswith("--"):
            break
        key, _, value = token[2:].partition("=")
        out[key] = value
    return out


def duration_seconds(value: str) -> float:
    """Docker duration (``500ms``, ``5s``, ``1m30s``) in seconds."""
    parts = re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h)", value)
    assert parts and "".join(n + u for n, u in parts) == value, f"not a duration: {value!r}"
    scale = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}
    return sum(float(n) * scale[u] for n, u in parts)


def python_c_code(shell_command: str) -> str:
    """The code passed to ``python -c`` in a shell-form command (quoting resolved like /bin/sh)."""
    tokens = shlex.split(shell_command)
    return tokens[tokens.index("-c") + 1]


def healthcheck_code(instructions: Iterable[Instruction]) -> str:
    """The Python source the image's HEALTHCHECK runs."""
    (check,) = [ins for ins in instructions if ins.keyword == "HEALTHCHECK"]
    return python_c_code(strip_options(check.args).removeprefix("CMD "))
