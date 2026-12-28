"""Long-generation tasks (configs/protocol.toml [long_generation]; docs/05_end_to_end.md).

The benchmarks' outputs rarely fill the 2048-token budget. These prompts do: each document asks for k GSM8K
*training* problems to be solved in one response, each restated, worked step by step and closed with
"Answer: <number>". k is set per model so that most outputs reach 1500-2048 tokens (the workspace pilot,
research 20261227-ws-long-generation-evaluation): 18 for SDAR and Fast-dLLM v2, 24 for Nemotron.

Problems come from fixed, disjoint ranges of the train split, apart from the pilot's (items 0-59 and 1000-3239):
k = 18 uses items 4000-4449, k = 24 uses items 5000-5599; 25 documents each.

Scoring (`process_results`): the response's "Answer: N" lines, in order, against the problems' gold numbers
(after "####", commas removed). `problem_acc` = correct / k (an unanswered problem is wrong); `answered_frac` =
answers given / k (at most k).

`longgen_essay`: ten explanatory-article prompts (the pilot's), a content check for cost per token. No ground truth;
`words` is informational.
"""

from __future__ import annotations

import re

MULTI = ("Solve each of the following {k} problems. For each problem, restate it briefly, show your reasoning step "
         "by step, and finish with a line \"Answer: <number>\".\n\n{t}")
WORDS = {18: "eighteen", 24: "twenty-four"}
DOCS = 25
START = {18: 4000, 24: 5000}
ANSWER = re.compile(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)")

ESSAY_TOPICS = [
    "how public-key cryptography works and where it is used",
    "the history and engineering of suspension bridges",
    "how vaccines train the immune system",
    "the causes and consequences of the 1929 stock market crash",
    "how modern CPUs execute instructions out of order",
    "the water cycle and how climate change affects it",
    "how search engines crawl, index and rank web pages",
    "the economics of renewable energy adoption",
    "how the human memory system encodes and retrieves information",
    "the design trade-offs of relational and document databases",
]
ESSAY = ("Write a detailed explanatory article of about 1500 words on {t}. Use a title, a short introduction, "
         "six sections with headings, each of several paragraphs, and a conclusion.")


def gold(answer: str) -> str:
    return answer.split("####")[-1].strip().replace(",", "")


def _multi(ds, k: int):
    import datasets  # noqa: PLC0415

    start = START[k]
    docs = []
    for i in range(DOCS):
        rows = [ds[start + i * k + j] for j in range(k)]
        docs.append({"doc": i, "k": k, "first_item": start + i * k, "problems": [r["question"] for r in rows],
                     "answers": [gold(r["answer"]) for r in rows]})
    return datasets.Dataset.from_list(docs)


def process_docs_18(ds):
    return _multi(ds, 18)


def process_docs_24(ds):
    return _multi(ds, 24)


def doc_to_text(doc) -> str:
    body = "\n\n".join(f"Problem {j + 1}. {q}" for j, q in enumerate(doc["problems"]))
    return MULTI.format(k=WORDS[doc["k"]], t=body)


def doc_to_target(doc) -> str:
    return ", ".join(doc["answers"])


def _number(s: str) -> float | None:
    try:
        return float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None


def score(response: str, answers: list[str]) -> tuple[int, int]:
    """(answered, correct): the response's "Answer: N" lines, in order, against `answers`."""
    got = [_number(x) for x in ANSWER.findall(response)]
    correct = sum(1 for a, b in zip(got, answers) if a is not None and a == float(b))
    return min(len(got), len(answers)), correct


def process_results(doc, results) -> dict:
    answered, correct = score(results[0], doc["answers"])
    k = len(doc["answers"])
    return {"problem_acc": correct / k, "answered_frac": answered / k}


def process_docs_essay(ds):
    import datasets  # noqa: PLC0415

    return datasets.Dataset.from_list([{"doc": i, "topic": t} for i, t in enumerate(ESSAY_TOPICS)])


def doc_to_text_essay(doc) -> str:
    return ESSAY.format(t=doc["topic"])


def process_results_essay(doc, results) -> dict:
    return {"words": float(len(results[0].split()))}
