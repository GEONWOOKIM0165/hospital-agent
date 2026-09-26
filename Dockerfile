# syntax=docker/dockerfile:1
#
# 바른마디병원 AI 예약 어시스턴트 — FastAPI chat API image.
#
#   docker compose up --build                                         # recommended (reads .env)
#   docker build -t hospital-agent .
#   docker run --rm -p 127.0.0.1:8000:8000 hospital-agent                     # degraded mode
#   docker run --rm -p 127.0.0.1:8000:8000 -e OPENAI_API_KEY hospital-agent   # key from your shell
#   curl http://127.0.0.1:8000/server_state_check
#
# Without OPENAI_API_KEY the API runs in rule-based "degraded" mode on the in-memory sample hospital.
# Secrets are never baked in: pass them at run time (-e / compose env_file).
# Do not hand the host-oriented `.env` to `docker run --env-file` as is: its API_HOST=127.0.0.1 overrides the
# container's 0.0.0.0 (the published port stops answering while the HEALTHCHECK still passes), APP_ENV/
# LLM_CACHE_MODE fall back to dev values, and docker keeps quotes around values literally.
# docker-compose.yml re-applies the container values on top of `.env`.

ARG PYTHON_VERSION=3.11.13

# ---------------------------------------------------------------------------------------------
# Stage 1: build a self-contained virtualenv (runtime dependencies + the app, nothing else)
# ---------------------------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim-bookworm AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /src
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# 1) Third-party runtime dependencies at exactly the versions in requirements.lock.txt.
#    The lock also pins the dev/studio extras (pytest, ruff, mypy, langgraph-cli ...); using it as a
#    *constraint* for the runtime requirements in pyproject.toml keeps those tools out of the image.
#    The lock is universal (platform markers) and already pins Linux-only uvloop; the extra
#    constraint below repeats that pin so a platform-specific lock also builds. Wheels only: the
#    slim image has no compiler.
COPY pyproject.toml requirements.lock.txt ./
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']))" \
        > /tmp/runtime-requirements.txt \
 && echo "uvloop==0.21.0" > /tmp/linux-constraints.txt \
 && pip install --only-binary=:all: \
        -c requirements.lock.txt -c /tmp/linux-constraints.txt -r /tmp/runtime-requirements.txt

# Fail the build if the resolver picked anything the lock (or the Linux pin above) does not pin,
# e.g. a dependency added to pyproject.toml without regenerating the lock. Also reads universal /
# hashed locks (`name==1.0 ; marker`, `name==1.0 \` + `--hash` lines, one name pinned per marker).
RUN python - <<'PY'
import importlib.metadata as md
import re

def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()

pins = {}
for path in ("requirements.lock.txt", "/tmp/linux-constraints.txt"):
    with open(path, encoding="utf-8") as f:
        for line in f:
            requirement = line.split("#", 1)[0].split(";", 1)[0].strip().rstrip("\\").strip()
            name, sep, version = requirement.partition("==")
            if sep:
                pins.setdefault(norm(name.split("[", 1)[0].strip()), set()).add(version.strip())

unpinned = sorted(
    f"{d.metadata['Name']}=={d.version}"
    for d in md.distributions()
    if norm(d.metadata["Name"]) not in {"pip", "setuptools", "wheel"}
    and d.version not in pins.get(norm(d.metadata["Name"]), set())
)
if unpinned:
    raise SystemExit("Not pinned by requirements.lock.txt: " + ", ".join(unpinned))
PY

# 2) The application itself, without touching the resolved dependency set. The build backend is the
#    lock's setuptools (no build isolation => nothing unpinned is downloaded for the build either).
COPY README.md LICENSE ./
COPY main ./main
COPY rag_doctor_agent ./rag_doctor_agent
RUN pip install -c requirements.lock.txt setuptools \
 && pip install --no-deps --no-build-isolation . \
 && pip check

# ---------------------------------------------------------------------------------------------
# Stage 2: slim runtime, non-root
# ---------------------------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime

LABEL org.opencontainers.image.title="hospital-agent" \
      org.opencontainers.image.description="LangGraph multi-agent hospital reservation chat API (FastAPI)" \
      org.opencontainers.image.licenses="MIT"

# Container defaults (all overridable at run time; names are main.config.Settings fields).
# - LLM_CACHE_MODE=off: production answers are never served from the offline evaluation cache.
# - DATA_BACKEND=memory: the fictional sample hospital unless Supabase is configured explicitly.
# - Paths are explicit so they do not depend on the working directory of the installed package.
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=prod \
    LLM_CACHE_MODE=off \
    DATA_BACKEND=memory \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    API_RELOAD=false \
    SAMPLE_DATA_DIR=/app/data/sample \
    HOSPITAL_CONFIG=/app/config/hospital.yaml \
    CACHE_DIR=/data/cache

# Unprivileged user; /data is the only writable location (SQLite checkpointer / optional cache volume).
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --create-home --home-dir /home/app --shell /usr/sbin/nologin app \
 && mkdir -p /data \
 && chown app:app /data

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY config ./config
COPY data/sample ./data/sample

USER app
EXPOSE 8000

# Python urllib (no curl in the slim image): healthy only if the API answers {"status": "healthy"}.
# --start-interval (Docker Engine >= 25) probes every 2s during the start period, so `healthy` is reported
# about a second after startup instead of after the first 30s interval (older engines ignore it).
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --start-interval=2s --retries=3 \
    CMD python -c "import json, os, sys, urllib.request; r = urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('API_PORT', '8000') + '/server_state_check', timeout=4); sys.exit(0 if json.load(r).get('status') == 'healthy' else 1)"

CMD ["python", "-m", "main.server.main"]
