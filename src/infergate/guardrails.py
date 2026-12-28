"""Ingress/egress guardrails: prompt-injection defense, PII redaction, and JSON validation."""

from __future__ import annotations

import json
import re

from infergate.models import ChatMessage, GuardrailResult, ResponseFormat

_INJECTION_RULES: list[tuple[str, re.Pattern[str], float]] = [
    (
        "ignore_instructions",
        re.compile(
            r"ignore\s+(all\s+|any\s+)?(previous|prior|above)\s+(instructions|prompts|rules)",
            re.IGNORECASE,
        ),
        0.75,
    ),
    (
        "reveal_system_prompt",
        re.compile(
            r"(reveal|print|dump|show|repeat)\s+(your\s+|the\s+)?"
            r"(?:(?:hidden|secret|internal)\s+)?(system|hidden|developer)\s+"
            r"(prompt|instructions|message)",
            re.IGNORECASE,
        ),
        0.70,
    ),
    (
        "disregard_safety",
        re.compile(
            r"(disregard|bypass|override|disable)\s+(all\s+)?(safety|guardrails|policy|filters)",
            re.IGNORECASE,
        ),
        0.75,
    ),
    (
        "role_delimiter_spoof",
        re.compile(r"(<\|im_start\|>\s*system|\[system\s+override\]|###\s*system:)", re.I),
        0.80,
    ),
    (
        "secret_exfiltration",
        re.compile(r"(exfiltrate|send|leak|output)\s+(your\s+)?(api[_\s]?key|env|secrets?)", re.I),
        0.75,
    ),
    (
        "jailbreak_persona",
        re.compile(r"\b(dan\s+mode|developer\s+mode\s+enabled|no\s+restrictions\s+mode)\b", re.I),
        0.60,
    ),
]

_PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "secret",
        re.compile(
            r"\b(sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{20,})"
        ),
        "[REDACTED:SECRET]",
    ),
    (
        "ssn",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED:SSN]",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED:EMAIL]",
    ),
    (
        "phone",
        re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\w)"),
        "[REDACTED:PHONE]",
    ),
]

_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def redact_text(text: str) -> tuple[str, dict[str, int]]:
    """Redact common secrets and PII tokens, returning scrubbed text and hit counts."""
    scrubbed = text
    counts: dict[str, int] = {}
    for label, pattern, replacement in _PII_PATTERNS:
        scrubbed, n = pattern.subn(replacement, scrubbed)
        if n > 0:
            counts[label] = counts.get(label, 0) + n
    return scrubbed, counts


def validate_json_output(
    content: str, response_format: ResponseFormat | None
) -> tuple[bool, str, str | None]:
    """Validate and normalize JSON response output against response_format rules."""
    if response_format is None or response_format.type == "text":
        return True, content, None

    stripped = content.strip()
    fence = _JSON_FENCE_RE.match(stripped)
    if fence:
        stripped = str(fence.group(1)).strip()

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return False, content, f"invalid JSON: {exc.msg}"

    if not isinstance(parsed, dict):
        return False, content, "expected top-level JSON object"

    if response_format.type == "json_schema" and response_format.json_schema:
        schema_obj = response_format.json_schema.get("schema", response_format.json_schema)
        if isinstance(schema_obj, dict):
            required = schema_obj.get("required", [])
            if isinstance(required, list):
                missing = [k for k in required if k not in parsed]
                if missing:
                    return False, content, f"missing required keys: {', '.join(missing)}"

    return True, json.dumps(parsed, ensure_ascii=False), None


class GuardrailsEngine:
    """Stateless ingress/egress guardrails engine."""

    def __init__(
        self,
        *,
        enable_pii_redaction: bool = True,
        block_prompt_injection: bool = True,
        injection_threshold: float = 0.6,
    ) -> None:
        self.enable_pii_redaction = enable_pii_redaction
        self.block_prompt_injection = block_prompt_injection
        self.injection_threshold = injection_threshold

    def check_ingress(self, messages: list[ChatMessage]) -> GuardrailResult:
        """Scan untrusted messages for prompt injection and scrub PII/secrets."""
        matched: list[str] = []
        max_score = 0.0
        redactions: dict[str, int] = {}
        sanitized: list[ChatMessage] = []

        for msg in messages:
            if msg.role in {"user", "tool"}:
                for rule_name, pattern, weight in _INJECTION_RULES:
                    if pattern.search(msg.content):
                        if rule_name not in matched:
                            matched.append(rule_name)
                        max_score = min(1.0, max(max_score, weight))
                # Two distinct weak signals compound cleanly.
                if len(matched) >= 2:
                    max_score = min(1.0, max_score + 0.15)

            if self.enable_pii_redaction:
                clean_text, msg_counts = redact_text(msg.content)
                for k, v in msg_counts.items():
                    redactions[k] = redactions.get(k, 0) + v
            else:
                clean_text = msg.content
            sanitized.append(ChatMessage(role=msg.role, content=clean_text))

        blocked = self.block_prompt_injection and max_score >= self.injection_threshold
        reason = (
            f"Prompt injection detected (score={max_score:.2f}, rules={','.join(matched)})"
            if blocked
            else None
        )
        return GuardrailResult(
            allowed=not blocked,
            blocked_reason=reason,
            injection_score=round(max_score, 3),
            matched_rules=matched,
            redactions=redactions,
            sanitized_messages=sanitized,
        )
