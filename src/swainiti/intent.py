import re
from typing import Literal, Optional

from swainiti.schemas import IntentClassificationInput, IntentClassificationOutput

INTENT_CONTINUE: Literal["CONTINUE"] = "CONTINUE"
INTENT_NEW_TASK: Literal["NEW_TASK"] = "NEW_TASK"

_CONTINUE_PHRASES = frozenset(
    {
        "continue",
        "resume",
        "continue task",
        "continue the task",
        "continue my task",
        "continue last task",
        "continue the last task",
        "continue previous task",
        "continue the previous task",
        "continue where we left off",
        "continue from where we left off",
        "continue work",
        "continue working",
        "resume task",
        "resume the task",
        "resume my task",
        "resume last task",
        "resume the last task",
        "resume previous task",
        "resume the previous task",
        "resume where we left off",
        "resume from where we left off",
        "resume work",
        "resume working",
    }
)

# Matches explicit ID forms:
# - "continue abc123def456" / "resume 9f8e7d" (hex IDs >= 4 chars or tokens containing a digit)
# - "continue task <id>" / "resume session <id>" / "continue conversation <id>" / "resume id <id>"
_EXPLICIT_ID_WITH_KEYWORD_RE = re.compile(
    r"^(?:continue|resume)\s+(?:task|session|conversation|id)\s+([a-z0-9][a-z0-9_-]{2,63})$",
    re.IGNORECASE,
)
_DIRECT_ID_RE = re.compile(
    r"^(?:continue|resume)\s+([a-z0-9][a-z0-9_-]{3,63})$",
    re.IGNORECASE,
)
_HEX_ONLY_RE = re.compile(r"^[0-9a-f]{6,32}$", re.IGNORECASE)


def _looks_like_conversation_id(token: str) -> bool:
    """Return True when ``token`` looks like a task/conversation ID rather than an English word."""
    if not token:
        return False
    if any(ch.isdigit() for ch in token):
        return True
    if _HEX_ONLY_RE.match(token) and token.lower() not in {
        "facade",
        "decade",
        "bedded",
        "seeded",
        "needed",
        "deeded",
    }:
        return True
    return False


class IntentClassifier:
    """Identifies high-level user prompt intent prior to task complexity classification."""

    def extract_continue_task_id(self, prompt: str) -> Optional[str]:
        """Extract an explicit conversation/task ID from a continue/resume prompt, or None."""
        cleaned = re.sub(r"\s+", " ", (prompt or "").strip()).rstrip(".!?").strip()
        if not cleaned:
            return None
        low = cleaned.lower()
        if low in _CONTINUE_PHRASES:
            return None

        kw_match = _EXPLICIT_ID_WITH_KEYWORD_RE.match(cleaned)
        if kw_match:
            candidate = kw_match.group(1).strip()
            if candidate.lower() not in {"the", "my", "last", "previous", "work", "working"}:
                return candidate

        direct_match = _DIRECT_ID_RE.match(cleaned)
        if direct_match:
            candidate = direct_match.group(1).strip()
            if _looks_like_conversation_id(candidate):
                return candidate
        return None

    def identify_structured(self, prompt: str) -> IntentClassificationOutput:
        """Validate input with ``IntentClassificationInput`` and return structured ``IntentClassificationOutput``."""
        validated = IntentClassificationInput(prompt=prompt or "")
        if not validated.prompt:
            return IntentClassificationOutput(intent=INTENT_NEW_TASK, target="")

        normalized = re.sub(r"\s+", " ", validated.prompt.strip()).rstrip(".!?").strip().lower()
        if normalized in _CONTINUE_PHRASES:
            return IntentClassificationOutput(intent=INTENT_CONTINUE, target=normalized)

        task_id = self.extract_continue_task_id(validated.prompt)
        if task_id:
            return IntentClassificationOutput(intent=INTENT_CONTINUE, target=task_id)
        return IntentClassificationOutput(intent=INTENT_NEW_TASK, target="")

    def identify(self, prompt: str) -> str:
        """Return INTENT_CONTINUE for continue/resume prompts, otherwise INTENT_NEW_TASK."""
        return self.identify_structured(prompt).intent
