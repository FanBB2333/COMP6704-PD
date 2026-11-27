"""Fixed, gold-independent letter extraction for prospective GPQA comparisons.

Accept the last explicit boxed A-D or a terminal ANSWER: A-D line. Original
mathematics scores remain separate. Never search for whichever letter matches gold.
"""
import re

RULE = "gpqa-explicit-letter-v1"


def extract_letter(text):
    candidates = []
    for match in re.finditer(r"\\boxed\s*\{", text):
        start = match.end()
        depth, end = 1, start
        while end < len(text) and depth:
            depth += (text[end] == "{") - (text[end] == "}")
            end += 1
        if depth:
            continue
        value = text[start:end-1].strip()
        # A common presentation wrapper is accepted; no algebraic inference.
        wrapped = re.fullmatch(r"\\(?:text|mathrm|mathbf)\s*\{\s*([A-Da-d])\s*\}", value)
        if wrapped:
            value = wrapped.group(1)
        if re.fullmatch(r"[A-Da-d]", value):
            candidates.append((end, value.upper()))
    terminal = re.search(r"(?:^|\n)\s*ANSWER:\s*([A-D])\s*\Z", text, flags=re.IGNORECASE)
    if terminal:
        candidates.append((terminal.end(), terminal.group(1).upper()))
    return max(candidates)[1] if candidates else None


def letter_score(text, gold):
    if gold not in ("A", "B", "C", "D"):
        raise ValueError("GPQA requires a single A-D reference letter")
    letter = extract_letter(text)
    return dict(choice_letter=letter, choice_correct=float(letter == gold), choice_rule=RULE)


def summarize_choices(records):
    if not records or any(r.get("choice_rule") != RULE for r in records):
        raise ValueError("uniform explicit-letter scoring required")
    return dict(rule=RULE, samples=len(records), parsed=sum(r["choice_letter"] is not None for r in records),
                accuracy=sum(r["choice_correct"] for r in records)/len(records),
                original_math_accuracy=sum(r["correct"] for r in records)/len(records),
                scope="GPQA letter correctness; original mathematics score preserved separately")
