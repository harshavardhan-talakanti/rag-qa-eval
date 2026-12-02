"""Optional LLM-as-judge scoring (only used when OPENAI_API_KEY is set)."""
from __future__ import annotations

import json
import re

RUBRIC = (
    "You are a strict grader of a question-answering system. Score two things from 1 (bad) to 5 (excellent):\n"
    "- correctness: does the ANSWER agree with the REFERENCE answer?\n"
    "- faithfulness: is every claim in the ANSWER supported by the CONTEXT?\n"
    'Reply with JSON only: {"correctness": <int>, "faithfulness": <int>, "reason": "<one sentence>"}'
)


def parse_scores(text: str) -> dict | None:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        return {
            "correctness": int(data["correctness"]),
            "faithfulness": int(data["faithfulness"]),
            "reason": str(data.get("reason", "")),
        }
    except (ValueError, KeyError, TypeError):
        return None


def judge_answer(client, model: str, question: str, reference: str, answer: str, context: str) -> dict | None:
    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": RUBRIC},
            {
                "role": "user",
                "content": f"QUESTION: {question}\nREFERENCE: {reference}\nCONTEXT: {context}\nANSWER: {answer}",
            },
        ],
    )
    return parse_scores(resp.choices[0].message.content or "")
