import re
from typing import Literal

from maca.schemas import IntentClassificationInput, IntentClassificationOutput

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


class IntentClassifier:
    """Identifies high-level user prompt intent prior to task complexity classification."""

    def identify_structured(self, prompt: str) -> IntentClassificationOutput:
        """Validate input with ``IntentClassificationInput`` and return structured ``IntentClassificationOutput``."""
        validated = IntentClassificationInput(prompt=prompt or "")
        if not validated.prompt:
            return IntentClassificationOutput(intent=INTENT_NEW_TASK, target="")

        normalized = re.sub(r"\s+", " ", validated.prompt.strip()).rstrip(".!?").strip().lower()
        if normalized in _CONTINUE_PHRASES:
            return IntentClassificationOutput(intent=INTENT_CONTINUE, target=normalized)
        return IntentClassificationOutput(intent=INTENT_NEW_TASK, target="")

    def identify(self, prompt: str) -> str:
        """Return INTENT_CONTINUE for continue/resume prompts, otherwise INTENT_NEW_TASK."""
        return self.identify_structured(prompt).intent
