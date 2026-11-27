"""Helper that utils/openmathinst_utils.py imports but the LEASH release does not ship.

Only process_results' majority vote over a list of responses uses it; the reward
path (extract_answer + math_equal) does not.
"""

from collections import Counter


def most_common_element(elements):
    """The most frequent element; ties go to the one seen first."""
    counts = Counter(elements)
    if not counts:
        return None
    return counts.most_common(1)[0][0]
