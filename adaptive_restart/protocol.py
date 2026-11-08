"""Every protocol choice that can change a result lives here.

Changing a field changes ``Protocol.hash()``, which every manifest records.
Bump ``PROTOCOL_VERSION`` when the *meaning* of a field changes.

Prompt text, sampling, the chat-template call and the thinking delimiters
follow the team's Single/SC/BF runs (self-consistency
``results/reports/SC_BF_ALIGNMENT_HANDOFF.md``; budget-forcing ``prompt.txt``
and ``sllm_exp/backend.py``).

Positions are counted in *generated thinking tokens* (the leading ``<think>``
included). A probe at position p keeps ``gen_ids[:p]``, forces the answer
channel open and samples a one-line short answer.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

PROTOCOL_VERSION = "ar-v1"
REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = REPO_ROOT / "prompt.txt"
# sha256 of budget-forcing/prompt.txt at commit fe1f24c, copied byte for byte.
PROMPT_SHA256 = "e4a2d7a99940ae29e7e801f03c455946eac5c77689e745ab0631130aa72ffaa4"

# Qwen3 Technical Report, Sec. 4.3: inserted when a thinking budget runs out.
# Kept for an ablation of the forcing text; the default follows budget
# forcing, which inserts a bare </think>.
QWEN_STOP_THINKING = (
    "Considering the limited time by the user, I have to give the solution "
    "based on the thinking directly now.\n</think>.\n\n"
)

THINK_END_TEXT = "</think>"
_TUPLE_FIELDS = ("budgets", "probe_stop")


@dataclass(frozen=True)
class Protocol:
    model_name: str = "Qwen/Qwen3-14B"
    model_revision: str | None = None          # pin a commit before real runs
    dtype: str = "bfloat16"
    # Qwen3 thinking-mode sampling (Qwen3 report Sec. 4.6), same as the team.
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    # Trajectories and checkpoints.
    chunk: int = 512                           # checkpoint spacing (Re-FORC grid step)
    max_think_tokens: int = 8192               # T_max: proposal's largest budget
    natural_answer_max_tokens: int = 1024
    trajectories_per_problem: int = 4          # M
    thinking_logprobs: int = 5                 # top-k logprobs kept for entropy features
    # Budgets count every generated or inserted token (proposal Sec. 7).
    budgets: tuple[int, ...] = (512, 1024, 2048, 4096, 8192)
    answer_reserve: int = 64                   # room for a forced short answer before a hard cap
    # Forced-answer probes.
    grid_probe_samples: int = 4                # at multiples of chunk: soft labels + online feature
    exhaust_probe_samples: int = 1             # at multiples of chunk minus answer_reserve
    probe_max_tokens: int = 48
    force_text: str = "</think>\n\nFinal answer:"      # bare </think> as in BF, then a one-line answer
    after_think_force_text: str = "\n\nFinal answer:"  # when the model already closed </think>
    probe_stop: tuple[str, ...] = ("\n",)
    base_seed: int = 42
    prompt_sha256: str = PROMPT_SHA256

    def __post_init__(self):
        if self.chunk <= 0 or self.max_think_tokens <= 0 or self.max_think_tokens % self.chunk:
            raise ValueError("max_think_tokens must be a positive multiple of chunk")
        if not self.budgets or list(self.budgets) != sorted(set(self.budgets)):
            raise ValueError("budgets must be strictly increasing")
        if any(b % self.chunk or b > self.max_think_tokens for b in self.budgets):
            raise ValueError("every budget must be a multiple of chunk and <= max_think_tokens")
        if not 0 < self.answer_reserve < self.chunk:
            raise ValueError("answer_reserve must be in (0, chunk)")
        if not 0 < self.probe_max_tokens < self.answer_reserve:
            raise ValueError("a probe answer must fit inside answer_reserve")
        if min(self.trajectories_per_problem, self.grid_probe_samples,
               self.exhaust_probe_samples, self.natural_answer_max_tokens) < 1:
            raise ValueError("counts must be positive")
        if self.force_text.count(THINK_END_TEXT) != 1:
            raise ValueError("force_text must close the thinking block exactly once")
        if THINK_END_TEXT in self.after_think_force_text:
            raise ValueError("after_think_force_text must not contain </think>")

    @property
    def answer_prefix_text(self) -> str:
        """Text the grader sees before a probe's completion (everything after </think>)."""
        return self.force_text.split(THINK_END_TEXT, 1)[1]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["protocol_version"] = PROTOCOL_VERSION
        return data

    def hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    @classmethod
    def from_dict(cls, data: dict) -> "Protocol":
        data = dict(data)
        version = data.pop("protocol_version", PROTOCOL_VERSION)
        if version != PROTOCOL_VERSION:
            raise ValueError(f"protocol version {version} != {PROTOCOL_VERSION}")
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown protocol fields: {sorted(unknown)}")
        for key in _TUPLE_FIELDS:
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)

    @classmethod
    def from_json(cls, path: str | Path) -> "Protocol":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "protocol" in data and isinstance(data["protocol"], dict):
            data = data["protocol"]          # accept a run manifest directly
        return cls.from_dict(data)

    def with_overrides(self, **changes) -> "Protocol":
        return replace(self, **{k: v for k, v in changes.items() if v is not None})


def load_prompt_template(path: str | Path = PROMPT_PATH,
                         expected_sha256: str | None = PROMPT_SHA256) -> str:
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise ValueError(f"prompt template sha256 {digest} != {expected_sha256}")
    text = raw.decode("utf-8")
    if text.count("{question}") != 1:
        raise ValueError("prompt template must contain {question} exactly once")
    return text


def user_prompt(template: str, question: str) -> str:
    """Same construction as budget-forcing HFBackend.prompt_info()."""
    return template.format(question=question).strip()


def derive_seed(base_seed: int, *parts) -> int:
    """Stable 31-bit seed from a base seed and any JSON-serialisable parts."""
    payload = json.dumps([base_seed, *parts], separators=(",", ":"), ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], "big") % (2**31 - 1)


def valid_prefix(think_len: int, ended: bool, position: int) -> bool:
    """True if keeping `position` thinking tokens is an unfinished state.

    A finished trace (it emitted </think> as token number think_len) is
    unfinished strictly before that token; a truncated trace up to its end.
    """
    if ended:
        return 0 < position < think_len
    return 0 < position <= think_len


def probe_plan(protocol: Protocol, think_len: int, ended: bool) -> list[tuple[int, str]]:
    """(position, kind) pairs where one trajectory gets a forced-answer probe.

    grid     multiples of chunk: decision points and forecaster labels
    exhaust  multiples of chunk minus answer_reserve: where a hard budget
             that is a multiple of chunk forces the answer
    end      the model closed </think> itself: short answer right after it
    """
    plan = []
    for position in range(protocol.chunk, protocol.max_think_tokens + 1, protocol.chunk):
        if valid_prefix(think_len, ended, position):
            plan.append((position, "grid"))
        exhaust = position - protocol.answer_reserve
        if valid_prefix(think_len, ended, exhaust):
            plan.append((exhaust, "exhaust"))
    if ended:
        plan.append((think_len, "end"))
    return sorted(plan)
