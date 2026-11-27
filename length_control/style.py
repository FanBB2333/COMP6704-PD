"""Style metrics of one response, each in [0, 1], higher is better.

answer_format   1 if the response ends with the line "So the answer is <answer>." that the
                SFT targets end with, else 0.
language        1 if the response is written in the prompt's script (Latin for TabMWP),
                judged by the share of non-ASCII letters, else 0.
no_repetition   share of distinct word 4-grams among all word 4-grams (1 for fewer than one 4-gram).
no_copy         1 minus the share of the response's word 4-grams that also occur in the prompt,
                so copying the table or question to fill length counts against it (1 without a
                prompt).
grounded_numbers share of the numbers in the response that have a source: a value in the
                prompt (also times or divided by 100, for cents and percentages), a number to the
                right of an "=" on the same line anywhere in the response (a computed value), the
                final answer, or an integer up to 10 (counts, step numbers). Values compare by
                magnitude, so "3.00" matches "3" and "-7" matches "7". A wrong figure in a check
                ("an additional $0.43" for $2.43) has none. 1 without numbers or without a prompt.

The reward function gets the prompt from length_control.reward_manager (extra_info["prompt_text"]).
"""

from __future__ import annotations

import re

from length_control import tabmwp

METRICS = ("answer_format", "language", "no_repetition", "no_copy", "grounded_numbers")
NUMBER = re.compile(r"(?<![A-Za-z])\d[\d,]*(?:\.\d+)?")
RESULT = re.compile(r"=([^=\n]*)")
SMALL_INTEGER = 10
ANSWER_LINE = re.compile(r"(?:^|\n)So the answer is [^\n]*\S\.[ \t]*\Z")
NGRAM = 4
NON_ASCII_LETTER_LIMIT = 0.01


def answer_format(response: str) -> float:
    return float(ANSWER_LINE.search(response.rstrip()) is not None)


def _non_ascii_letter_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(not c.isascii() for c in letters) / len(letters) if letters else 0.0


def language(response: str, prompt: str = "") -> float:
    prompt_is_ascii = _non_ascii_letter_share(prompt) <= NON_ASCII_LETTER_LIMIT
    response_is_ascii = _non_ascii_letter_share(response) <= NON_ASCII_LETTER_LIMIT
    return float(prompt_is_ascii == response_is_ascii)


def no_repetition(response: str) -> float:
    grams = _grams(response)
    return len(set(grams)) / len(grams) if grams else 1.0


def _grams(text: str) -> list[tuple[str, ...]]:
    words = text.split()
    return [tuple(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1)]


def no_copy(response: str, prompt: str = "") -> float:
    grams = _grams(response)
    if not grams or not prompt:
        return 1.0
    source = set(_grams(prompt))
    return 1.0 - sum(g in source for g in grams) / len(grams)


def _value(number: str) -> float | None:
    try:
        return round(abs(float(number.replace(",", ""))), 6)
    except ValueError:
        return None


def _values(numbers) -> set[float]:
    return {v for v in map(_value, numbers) if v is not None}


def grounded_numbers(response: str, prompt: str = "") -> float:
    numbers = [v for v in map(_value, NUMBER.findall(response)) if v is not None]
    if not numbers or not prompt:
        return 1.0
    given = _values(NUMBER.findall(prompt))
    sources = given | {round(v * 100, 6) for v in given} | {round(v / 100, 6) for v in given}
    sources |= _values(n for side in RESULT.findall(response) for n in NUMBER.findall(side))
    sources |= _values(NUMBER.findall(tabmwp.final_answer(response)))
    grounded = sum(v in sources or (v <= SMALL_INTEGER and v == int(v)) for v in numbers)
    return grounded / len(numbers)


def style_metrics(response: str, prompt: str = "") -> dict[str, float]:
    return {
        "answer_format": answer_format(response),
        "language": language(response, prompt),
        "no_repetition": no_repetition(response),
        "no_copy": no_copy(response, prompt),
        "grounded_numbers": grounded_numbers(response, prompt),
    }
