"""Versioned prompt text for native decision checkpoints."""

import re

from ..decisions.questions import render_criterion, render_options


CANDIDATE_MARKER = " ->"


def render_decision_prompt(question, state, symbols, *, candidate, version, marker=CANDIDATE_MARKER):
    """Render a decision prompt and the character spans of its candidate markers."""
    kind, instructions = question["t"], question["ins"]
    options = render_options(question)
    if candidate and kind == "choice":
        # Opaque keys name options in the response. Descriptions carry their meaning in the prompt.
        # A、c1 等键用于输出选项 ID。此类选项在提示词中使用描述表达语义。
        options = [
            render_criterion(value)
            if value not in (None, "") and re.fullmatch(r"(?:[A-Za-z]|c\d+|\d+)", str(key))
            else options[i]
            for i, (key, value) in enumerate(question["crit"].items())
        ]
    capacity = 256 if candidate else len(symbols)
    if len(options) > capacity:
        raise ValueError("multimodal questions support at most %d options; shortlist or split the question" % capacity)
    order = question.get("option_order", list(range(len(options))))

    if candidate:
        parts = ["State: %s\n%s question: %s\nOptions:\n" % (state, kind, instructions)]
        offset, spans = len(parts[0]), []
        for slot, index in enumerate(order):
            row = "Candidate %d: %s" % (slot + 1, options[index])
            start = offset + len(row)
            spans.append((start, start + len(marker)))
            parts.append(row + marker + "\n")
            offset = start + len(marker) + 1
        parts.append("Decide using the full state, question and candidates.")
        return "".join(parts), spans

    if version == "v2" and kind == "choice":
        options = [render_criterion(value) if value not in (None, "") else str(key)
                   for key, value in question["crit"].items()]
    labels = "\n".join("%s: %s" % (symbols[slot], options[index]) for slot, index in enumerate(order))
    if version == "v2":
        prompt = "State: %s\n%s question: %s\n" % (state, kind, instructions)
        prompt += labels
        prompt += "\nReturn only one answer label from: " + ", ".join(symbols[:len(options)]) + "."
    else:
        prompt = "%s question: %s\n" % (kind, instructions)
        prompt += labels
        prompt += "\nState: %s\nSelect exactly one option. Answer with its letter or digit only." % state
    return prompt, []


def replace_candidate_markers(text, marker, count):
    """Restore standard markers after the chat template positions named images."""
    parts = text.split(marker)
    if len(parts) != count + 1:
        raise ValueError("processor template changed the candidate suffix")
    offset, spans = 0, []
    for part in parts[:-1]:
        start = offset + len(part)
        offset = start + len(CANDIDATE_MARKER)
        spans.append((start, offset))
    return CANDIDATE_MARKER.join(parts), spans
