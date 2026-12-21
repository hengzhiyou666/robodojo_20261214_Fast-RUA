"""Extract explicit completion requirements from the public instruction only."""
from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class FinishRequirements:
    home: bool = False
    open_grippers: bool = False
    handoff: bool = False
    explicit_no_home: bool = False


_SCORING = re.compile(r"(?:#{1,6}\s*|^\s*)(?:scoring|scores?|rewards?)\b", re.MULTILINE)
_HOME = re.compile(
    r"\breturn(?:ing)? both (?:robot )?arms (?:home|to (?:the )?origin|"
    r"to (?:their |the )?(?:initial|starting|original) (?:poses?|positions?))\b"
)
_OPEN = re.compile(
    r"\b(?:(?:fully )?open both grippers|(?:leave|keep|finish with) both grippers (?:fully )?open)\b"
)
_NEGATIVE = re.compile(
    r"\b(?:(?:not|don['’]t|no) (?:(?:need|required|have) to )?|never |without )$"
)
_OPTIONAL = re.compile(r" (?:is |are )?(?:not (?:required|necessary|needed)|unnecessary|optional)\b")
_HANDOFF = re.compile(r"\b(?:hand over the turn|pass the turn|between turns)\b")
_OTHER = re.compile(r"\b(?:opponent|other robot|demonstrator)\b")


def finish_requirements(instruction: str | None) -> FinishRequirements:
    """Separate turn handoffs from the final posture. Unspecified actions stay disabled."""
    if not isinstance(instruction, str):
        return FinishRequirements()
    description = _SCORING.split(instruction.casefold(), maxsplit=1)[0]
    home = opened = handoff = no_home = no_open = False
    for sentence in re.split(r"[.!?;]", " ".join(description.split())):
        # A handoff can require opening and homing even when the last turn
        # explicitly exempts the robot. Do not promote it to a final action.
        intermediate = bool(_HANDOFF.search(sentence))
        for pattern in (_HOME, _OPEN):
            for match in pattern.finditer(sentence):
                before, after = sentence[:match.start()], sentence[match.end():]
                if _OTHER.search(before.rsplit(",", 1)[-1]):
                    continue
                negative = bool(_NEGATIVE.search(before) or _OPTIONAL.match(after))
                if intermediate:
                    handoff |= pattern is _HOME and not negative
                elif pattern is _HOME:
                    home |= not negative
                    no_home |= negative
                else:
                    opened |= not negative
                    no_open |= negative
    return FinishRequirements(home and not no_home, opened and not no_open, handoff, no_home)
