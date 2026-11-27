"""TabMWP prompts, gold labels and answer checking.

Copied as files from the COMP6704 split and evaluation code (comp6704/data/split.py `tabmwp`,
comp6704/eval/prepare.py `tabmwp_doc`, comp6704/eval/tasks.py `final_answer` and
`tabmwp_correct`), so that RL prompts are exactly those the SFT starting checkpoint was
trained on and answers are judged as in that evaluation: the text after the last
"answer is", numbers by value (a unit or percent sign after a numeric gold is ignored),
text ignoring case, punctuation and a leading option letter.
"""

from __future__ import annotations

import re
import string

NUMERIC = ("integer_number", "decimal_number")
NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:/\d+(?:\.\d+)?)?")


def prompt(problem: dict) -> str:
    """User message for one official PromptPG problem."""
    title = problem["table_title"]
    table = f"Table: {title}\n{problem['table']}" if title else f"Table:\n{problem['table']}"
    text = f"{table}\n\nQuestion: {problem['question'].strip()}"
    if problem["choices"]:
        text += "\nOptions: " + " ".join(f"({x}) {c}" for x, c in zip(string.ascii_uppercase, problem["choices"]))
    return text


def reference_response(problem: dict) -> str:
    """The SFT target: the official solution plus a final answer line."""
    return f"{problem['solution'].strip()}\nSo the answer is {problem['answer']}."


def label(problem: dict) -> str:
    """'num:<answer>' for numeric answers, 'text:<answer>' otherwise."""
    kind = "num" if problem["ans_type"] in NUMERIC else "text"
    return f"{kind}:{problem['answer']}"


def final_answer(response: str) -> str:
    """The rest of the line after the last 'answer is' or 'answer:' (markdown emphasis removed);
    without one, the last number of the last non-empty line, or that line."""
    text = response.replace("*", "")
    found = re.findall(r"answer(?:\s+is|\s*:)\s*(.*)", text, re.I)
    if found:
        return found[-1].strip().rstrip(".").strip()
    lines = [x for x in text.splitlines() if x.strip()]
    if not lines:
        return ""
    numbers = NUMBER.findall(re.sub(r"(\d),(\d)", r"\1\2", lines[-1]))
    return numbers[-1] if numbers else lines[-1].strip().rstrip(".").strip()


def _to_float(number: str) -> float:
    numerator, _, denominator = number.partition("/")
    return float(numerator) / float(denominator) if denominator else float(numerator)


def _text_key(text: str) -> str:
    return " ".join(re.sub(r"[\W_]+", " ", re.sub(r"^\([A-Z]\)\s*", "", text).lower()).split())


def answer_matches(answer: str, gold_label: str) -> bool:
    """Numeric golds (some carry a unit such as '19.4%') compare by the first number in the answer."""
    kind, gold = gold_label.split(":", 1)
    gold_number = NUMBER.search(re.sub(r"(\d),(\d)", r"\1\2", gold)) if kind == "num" else None
    if gold_number is None:
        return _text_key(answer) == _text_key(gold)
    number = NUMBER.search(re.sub(r"(\d),(\d)", r"\1\2", answer))
    try:
        gold_value = _to_float(gold_number.group())
        return number is not None and abs(_to_float(number.group()) - gold_value) <= 1e-6 * max(1, abs(gold_value))
    except ZeroDivisionError:
        return False


def is_correct(response: str, gold_label: str) -> bool:
    return answer_matches(final_answer(response), gold_label)
