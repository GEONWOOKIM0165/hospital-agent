"""Typed recommendation rules (``config/rules.yaml``) and the natural-language admin command parser.

v1 problems fixed here: availability and weights were written but never read, the user's title
order was discarded, "매핑 순서를 교수부터" crashed on a ``None`` regex group, any hyphen looked like
a title order, "설정 초기화" wiped everything without confirmation, and writes were not atomic.

Commands are parsed in one pass into a typed ``AdminCommand`` (deterministic regexes first, an
optional structured LLM only when the regexes find nothing) and executed by one executor.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .augmentation import TITLE_NORMALIZE, canonical_title, title_rank
from .llm import StructuredLLMLike
from .records import DoctorRecord, as_bool
from .symptoms import SymptomEntry, SymptomLexicon, validate_cues
from .utils import normalize_text

logger = logging.getLogger(__name__)

DEFAULT_RULES_PATH = Path(__file__).resolve().parent.parent / "config" / "rules.yaml"
DEFAULT_TITLE_ORDER = ["센터장", "교수", "원장", "전문의"]
DEFAULT_TOP_K = 5
TOP_K_RANGE = (1, 10)
WEIGHT_RANGE = (0.1, 5.0)


class TitlePriority(BaseModel):
    title_order: list[str] = Field(default_factory=lambda: list(DEFAULT_TITLE_ORDER))


class RetrievalConfig(BaseModel):
    rrf_k: int = Field(default=60, ge=1)
    ngram: int = Field(default=2, ge=1, le=3)
    dense_pool: int = Field(default=10, ge=1)
    llm_candidates: int = Field(default=8, ge=1)
    channel_weights: dict[str, float] = Field(default_factory=lambda: {"bm25": 1.0, "dense": 1.0, "dept": 1.0})


class RulesConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    priority: TitlePriority = Field(default_factory=TitlePriority)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=TOP_K_RANGE[0], le=TOP_K_RANGE[1])
    doctor_availability: dict[str, bool] = Field(default_factory=dict)
    department_weights: dict[str, float] = Field(default_factory=dict)
    symptom_cues: list[str] = Field(default_factory=list)
    symptom_departments: list[SymptomEntry] = Field(default_factory=list)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)

    @model_validator(mode="before")
    @classmethod
    def _migrate_v1(cls, data: Any) -> Any:
        """Accept v1 files: ``weights: {내과_weight: 2.0}`` and ``fallback_depts_map: {두통: [신경과]}``."""
        if not isinstance(data, Mapping):
            return data if data is not None else {}
        data = dict(data)
        legacy_weights = data.pop("weights", None) or {}
        if legacy_weights:
            merged = dict(data.get("department_weights") or {})
            for key, value in legacy_weights.items():
                dept = str(key).removesuffix("_weight")
                if dept not in {"dept_exact", "dept_close", "symptom_match", "title"}:
                    merged.setdefault(dept, value)
            data["department_weights"] = merged
        legacy_map = data.pop("fallback_depts_map", None) or {}
        if legacy_map:
            entries = list(data.get("symptom_departments") or [])
            labels = {e.get("label") if isinstance(e, Mapping) else getattr(e, "label", None) for e in entries}
            for symptom, depts in legacy_map.items():
                dept_list = [depts] if isinstance(depts, str) else list(depts or [])
                if symptom not in labels and dept_list:
                    entries.append({"label": symptom, "terms": [symptom], "departments": dict.fromkeys(dept_list, 3)})
            data["symptom_departments"] = entries
        availability = data.get("doctor_availability") or {}
        # bool("N") is True: parse Y/N, 가능/불가, true/false explicitly (unknown text = available)
        data["doctor_availability"] = {str(k).strip(): as_bool(v, default=True) for k, v in availability.items()}
        return data

    @field_validator("symptom_cues")
    @classmethod
    def _cues(cls, cues: list[str]) -> list[str]:
        return validate_cues(cues)

    # ------------------------------------------------------------------------------------
    @property
    def title_order(self) -> list[str]:
        return self.priority.title_order

    def lexicon(self) -> SymptomLexicon:
        return SymptomLexicon(self.symptom_departments, self.symptom_cues)

    def is_available(self, record: DoctorRecord) -> bool:
        """Roster flag AND the admin override (keyed by doctor id or name)."""
        if not record.available:
            return False
        for key in (str(record.doc_id), record.name):
            if key in self.doctor_availability:
                return self.doctor_availability[key]
        return True

    def title_rank(self, title: str | None) -> int:
        return title_rank(title, self.title_order)

    def to_yaml_dict(self) -> dict[str, Any]:
        entries = [e.model_dump(exclude_defaults=True) for e in self.symptom_departments]
        return {
            "priority": self.priority.model_dump(),
            "top_k": self.top_k,
            "doctor_availability": dict(self.doctor_availability),
            "department_weights": dict(self.department_weights),
            "symptom_cues": list(self.symptom_cues),
            "symptom_departments": entries,
            "retrieval": self.retrieval.model_dump(),
        }


def load_rules(path: Path | str = DEFAULT_RULES_PATH) -> RulesConfig:
    path = Path(path)
    if not path.is_file():
        logger.warning("rules_file_missing path=%s using=defaults", path.name)
        return RulesConfig()
    with open(path, encoding="utf-8") as f:
        return RulesConfig.model_validate(yaml.safe_load(f) or {})


def env_top_k(default: int) -> int:
    """``TOP_K`` from the environment, tolerating junk (falls back to ``default``) and clamping to range."""
    raw = os.getenv("TOP_K", "").strip()
    try:
        value = int(raw) if raw else default
    except ValueError:
        logger.warning("invalid_top_k_env value_ignored")
        value = default
    return max(TOP_K_RANGE[0], min(TOP_K_RANGE[1], value))


# ======================================================================================
# Admin commands
# ======================================================================================
CommandType = Literal[
    "doctor_availability", "title_priority", "top_k", "symptom_mapping", "department_weight", "reset", "unknown"
]


class AdminCommand(BaseModel):
    """One admin instruction. Strict-schema friendly: every field required, unused ones are null."""

    command_type: CommandType
    doctor_name: str | None = Field(description="doctor_availability: 의료진 이름")
    available: bool | None = Field(description="doctor_availability: true=예약 재개, false=예약 중단")
    title_order: list[str] | None = Field(description="title_priority: 높은 우선순위부터 직함 목록")
    top_k: int | None = Field(description="top_k: 추천 인원 수")
    symptom: str | None = Field(description="symptom_mapping: 증상 표현")
    department: str | None = Field(description="symptom_mapping/department_weight: 진료과 이름")
    weight: float | None = Field(description="department_weight: 진료과 점수 배율")


def _command(command_type: CommandType, **fields: Any) -> AdminCommand:
    base: dict[str, Any] = dict.fromkeys(
        ("doctor_name", "available", "title_order", "top_k", "symptom", "department", "weight")
    )
    base.update(fields)
    return AdminCommand(command_type=command_type, **base)


# Canonical titles plus Korean compound aliases ("내과센터장"); longest first so "대표원장" is not read as "원장".
_TITLES = sorted(
    {t for canon, aliases in TITLE_NORMALIZE.items() for t in (canon, *aliases) if re.fullmatch(r"[가-힣]{2,}", t)}
    - {"대표"},
    key=lambda t: (-len(t), t),
)
_TITLE_RE = re.compile("|".join(map(re.escape, _TITLES)))
_ORDER_SIGNAL_RE = re.compile(r"다음|순으로|순서|우선순위|먼저|→|->|>|,|·")
_HONORIFIC = r"(?:선생님|선생|의사님|의사|교수님|교수|원장님|원장|센터장님|센터장|박사님|박사|전문의|님)"
_OFF = r"(?:중단|정지|차단|막아|불가능|불가|비활성|받지\s*않|받지\s*마|안\s*받|못\s*받|받을\s*수\s*없|off)"
_ON = r"(?:재개|다시\s*받|활성화|복구|가능하게|가능으로|가능\s*상태|받을\s*수\s*있|받도록|받게|on)"
_AVAIL_PREFIX = (
    r"(?<![가-힣])(?P<name>[가-힣]{2,4}?)\s*" + _HONORIFIC + r"?\s*(?:은|는|의|을|를)?\s*"
    r"(?:당분간|일시적으로|잠시|잠깐|지금부터|오늘부터)?\s*(?:예약\s*(?:을|를|은|는)?\s*)?"
)
_AVAIL_OFF_RE = re.compile(_AVAIL_PREFIX + _OFF, re.IGNORECASE)
_AVAIL_ON_RE = re.compile(_AVAIL_PREFIX + r"(?:다시\s*)?" + _ON, re.IGNORECASE)
# An availability verb anywhere: a sentence that switches doctors on/off is never a title order,
# even when it names two titled doctors ("김도윤 교수, 이서연 원장 예약 중단").
_AVAIL_VERB_RE = re.compile(r"중단|정지|차단|막아|불가|비활성|받지\s*않|받지\s*마|재개|다시\s*받|활성화|복구")
_NOT_A_NAME = {"예약", "선생", "선생님", "의사", "교수", "원장", "환자", "설정", "전체", "모든", "시스템", "규칙", "추천"}
# "정형외과 예약 중단" names a department (…과), not a doctor; department-wide stops are not supported.
_DEPARTMENT_LIKE_RE = re.compile(r"[가-힣]+과")
_TOP_K_RE = re.compile(
    r"(?:top\s*_?\s*k|추천\s*(?:개수|인원|수)|결과\s*(?:개수|수))\s*(?:를|을|는|은)?\s*(?:[:=]\s*)?(?P<n>\d{1,3})",
    re.IGNORECASE,
)
_WEIGHT_RE = re.compile(
    r"(?P<dept>[가-힣]+과)\s*(?:의\s*)?(?:(?:가중치|weight|중요도)\s*(?:를|을|는|은)?\s*[:=]?|=)\s*"
    r"(?P<w>\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_MAP_VERB_RE = re.compile(
    r"^(?P<sym>[가-힣][가-힣\s]{0,20}?)\s*(?:환자는?|증상은?|은|는)?\s*(?:->|→|=>|⇒|:)?\s*"
    r"(?P<dept>[가-힣]+과)\s*(?:로|으로|에)?\s*(?:연결|매핑|분류|보내|배정|담당)"
)
_MAP_SYMBOL_RE = re.compile(r"^(?P<sym>[가-힣][가-힣\s]{0,20}?)\s*(?:->|→|=>|⇒|:)\s*(?P<dept>[가-힣]+과)\s*$")
_RESET_RE = re.compile(r"(?:전체\s*)?(?:시스템|설정|규칙)\s*(?:을|를)?\s*(?:모두\s*)?(?:초기화|리셋|재설정|삭제|제거)")


def parse_admin_command(text: str) -> AdminCommand | None:
    """Deterministic parser. Returns ``None`` when the sentence is not understood (never raises)."""
    t = normalize_text(text)
    if not t:
        return None
    if _RESET_RE.search(t):
        return _command("reset")

    titles = list(dict.fromkeys(m.group(0) for m in _TITLE_RE.finditer(t)))
    if len(titles) >= 2 and _ORDER_SIGNAL_RE.search(t) and not _AVAIL_VERB_RE.search(t):
        return _command("title_priority", title_order=titles)

    for regex, available in ((_AVAIL_OFF_RE, False), (_AVAIL_ON_RE, True)):
        m = regex.search(t)
        if m is None:
            continue
        name = m.group("name")
        if name in _NOT_A_NAME or _DEPARTMENT_LIKE_RE.fullmatch(name):
            continue  # not a doctor: never write a bogus availability key
        return _command("doctor_availability", doctor_name=name, available=available)

    m = _TOP_K_RE.search(t)
    if m:
        return _command("top_k", top_k=int(m.group("n")))

    m = _WEIGHT_RE.search(t)
    if m:
        return _command("department_weight", department=m.group("dept"), weight=float(m.group("w")))

    for regex in (_MAP_VERB_RE, _MAP_SYMBOL_RE):
        m = regex.search(t)
        if m:
            symptom = " ".join(m.group("sym").split())
            if symptom and not _TITLE_RE.fullmatch(symptom):
                return _command("symptom_mapping", symptom=symptom, department=m.group("dept"))
    return None


ADMIN_SYSTEM_PROMPT = """병원 추천 규칙 관리자의 한국어 명령을 AdminCommand 하나로 해석하세요.
- doctor_availability: 특정 의료진 예약 중단(available=false)/재개(available=true)
- title_priority: 직함 우선순위를 말한 순서 그대로 title_order 에 담기
- top_k: 추천 인원 수 (1~10)
- symptom_mapping: 증상(symptom)을 진료과(department)로 연결
- department_weight: 진료과 점수 배율(weight, 0.1~5.0)
- reset: 관리자 설정 초기화
해당하지 않거나 모호하면 command_type=unknown. 명령에 없는 값은 null 로 두고 추측하지 마세요."""


class AdminRules:
    """Loads, edits and atomically saves the rules file. Thread-safe within one process."""

    def __init__(self, path: Path | str = DEFAULT_RULES_PATH, *, llm: StructuredLLMLike | None = None) -> None:
        self.path = Path(path)
        self.llm = llm
        self._lock = threading.Lock()
        self.rules = load_rules(self.path)

    # --- accessors (v1-compatible names) --------------------------------------------------
    def reload(self) -> RulesConfig:
        self.rules = load_rules(self.path)
        return self.rules

    def get_title_order(self) -> list[str]:
        return list(self.rules.title_order)

    def get_top_k(self) -> int:
        return env_top_k(self.rules.top_k)

    def get_doctor_availability(self) -> dict[str, bool]:
        return dict(self.rules.doctor_availability)

    def title_priority_score(self, title: str | None) -> float:
        order = self.rules.title_order
        rank = self.rules.title_rank(title)
        return max(0.0, 1.0 - 0.1 * rank) if rank < len(order) else 0.0

    def set_doctor_availability(self, doctor_name: str, available: bool) -> None:
        with self._lock:
            self.rules.doctor_availability[doctor_name.strip()] = bool(available)
            self._save_locked()

    def save(self) -> None:
        with self._lock:
            self._save_locked()

    def _save_locked(self) -> None:
        """Write a temp file next to the target and ``os.replace`` it; keep the previous file as ``.bak``."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        body = yaml.safe_dump(self.rules.to_yaml_dict(), allow_unicode=True, sort_keys=False)
        header = "# RAG 의료진 추천 규칙. manager_cli.py 로 수정되었습니다 (이전 파일: rules.yaml.bak).\n"
        if self.path.exists():
            shutil.copy2(self.path, self.path.with_name(self.path.name + ".bak"))
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(header + body)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    # --- commands --------------------------------------------------------------------------
    def interpret(self, text: str) -> tuple[AdminCommand | None, str]:
        command = parse_admin_command(text)
        if command is not None:
            return command, "regex"
        if self.llm is None:
            return None, "regex"
        try:
            command = self.llm.invoke(
                AdminCommand, [SystemMessage(content=ADMIN_SYSTEM_PROMPT), HumanMessage(content=text)]
            )
        except Exception as exc:  # the LLM is optional; failure means "not understood"
            logger.warning("admin_llm_failed error=%s", type(exc).__name__)
            return None, "llm"
        return (None if command.command_type == "unknown" else command), "llm"

    def apply_admin_command(self, text: str, *, confirm: bool = False) -> dict[str, Any]:
        command, method = self.interpret(text)
        if command is None:
            return {
                "updated": False,
                "method": method,
                "message": "명령을 이해하지 못했어요. 예: '홍길동 선생님 예약 중단', '센터장 다음 교수 다음 전문의 순으로', "
                "'추천 개수 3', '두통은 신경과로 연결'.",
            }
        result = self.execute(command, confirm=confirm)
        result["method"] = method
        return result

    def execute(self, command: AdminCommand, *, confirm: bool = False) -> dict[str, Any]:
        handler = {
            "doctor_availability": self._exec_availability,
            "title_priority": self._exec_title_priority,
            "top_k": self._exec_top_k,
            "symptom_mapping": self._exec_symptom_mapping,
            "department_weight": self._exec_department_weight,
        }.get(command.command_type)
        if command.command_type == "reset":
            return self._exec_reset(confirm=confirm)
        if handler is None:
            return {"updated": False, "message": "지원하지 않는 명령이에요."}
        return handler(command)

    def _exec_availability(self, cmd: AdminCommand) -> dict[str, Any]:
        name = (cmd.doctor_name or "").strip()
        if not name or cmd.available is None:
            return {"updated": False, "message": "의료진 이름과 예약 중단/재개 여부가 필요해요."}
        self.set_doctor_availability(name, cmd.available)
        status = "재개" if cmd.available else "중단"
        return {"updated": True, "command_type": cmd.command_type, "doctor_availability": {name: cmd.available},
                "message": f"{name} 선생님의 예약을 {status}했어요."}

    def _exec_title_priority(self, cmd: AdminCommand) -> dict[str, Any]:
        order = list(dict.fromkeys(canonical_title(t) for t in (cmd.title_order or []) if t.strip()))
        if len(order) < 2:
            return {"updated": False, "message": "직함을 두 개 이상, 원하는 순서대로 알려 주세요."}
        with self._lock:
            self.rules.priority.title_order = order
            self._save_locked()
        return {"updated": True, "command_type": cmd.command_type, "title_order": order,
                "message": f"직함 우선순위를 {' → '.join(order)} 순서로 설정했어요."}

    def _exec_top_k(self, cmd: AdminCommand) -> dict[str, Any]:
        n = cmd.top_k
        if n is None or not TOP_K_RANGE[0] <= n <= TOP_K_RANGE[1]:
            return {"updated": False, "message": f"추천 개수는 {TOP_K_RANGE[0]}~{TOP_K_RANGE[1]} 사이로 알려 주세요."}
        with self._lock:
            self.rules.top_k = n
            self._save_locked()
        return {"updated": True, "command_type": cmd.command_type, "top_k": n,
                "message": f"추천 개수를 {n}명으로 설정했어요."}

    def _exec_department_weight(self, cmd: AdminCommand) -> dict[str, Any]:
        dept, weight = (cmd.department or "").strip(), cmd.weight
        if not dept or weight is None or not WEIGHT_RANGE[0] <= weight <= WEIGHT_RANGE[1]:
            return {"updated": False,
                    "message": f"진료과 이름과 {WEIGHT_RANGE[0]}~{WEIGHT_RANGE[1]} 사이의 배율이 필요해요."}
        with self._lock:
            self.rules.department_weights[dept] = weight
            self._save_locked()
        return {"updated": True, "command_type": cmd.command_type, "department_weights": {dept: weight},
                "message": f"{dept} 점수 배율을 {weight}(으)로 설정했어요."}

    def _exec_symptom_mapping(self, cmd: AdminCommand) -> dict[str, Any]:
        symptom, dept = (cmd.symptom or "").strip(), (cmd.department or "").strip()
        if not symptom or not dept:
            return {"updated": False, "message": "증상과 진료과가 모두 필요해요."}
        with self._lock:
            entries = self.rules.symptom_departments
            existing = next((e for e in entries if e.label == symptom), None)
            if existing is not None:
                existing.departments = {dept: 3.0}
                if symptom not in existing.terms:
                    existing.terms.append(symptom)
            else:
                entries.append(SymptomEntry(label=symptom, terms=[symptom], departments={dept: 3.0}))
            self._save_locked()
        return {"updated": True, "command_type": cmd.command_type, "symptom_mapping": {symptom: [dept]},
                "message": f"'{symptom}' 증상을 {dept}(으)로 연결했어요."}

    def _exec_reset(self, *, confirm: bool) -> dict[str, Any]:
        if not confirm:
            return {"updated": False, "requires_confirmation": True, "command_type": "reset",
                    "message": "관리자 설정을 기본값으로 되돌리려면 확인이 필요해요 (manager_cli.py --yes)."}
        with self._lock:
            self.rules.doctor_availability = {}
            self.rules.department_weights = {}
            self.rules.top_k = DEFAULT_TOP_K
            self.rules.priority.title_order = list(DEFAULT_TITLE_ORDER)
            self._save_locked()
        return {"updated": True, "command_type": "reset",
                "message": "의료진 예약 상태, 직함 우선순위, 추천 개수, 진료과 배율을 기본값으로 되돌렸어요. "
                "증상 규칙은 그대로 두었어요."}
