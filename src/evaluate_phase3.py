"""Phase 3 run: score retrieval on the labelled questions.

Prints the metrics as JSON. The questions were written by the same
person as the corpus, so treat the numbers as a sanity check that
retrieval works, not as a benchmark against other systems.
"""

import json
from pathlib import Path

from .retrieval import Index, answer, load_passages


QUESTIONS_PATH = Path("data/questions.json")


def evaluate():
    index = Index(load_passages())
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))

    answerable = [q for q in questions if q["expected"] is not None]
    unanswerable = [q for q in questions if q["expected"] is None]

    top1_correct = 0
    recall_at_3 = 0
    final_answer_correct = 0
    reciprocal_rank_total = 0.0
    details = []

    for item in answerable:
        results = index.search(item["question"], top_k=3)
        headings = [result["heading"] for result in results]

        if headings and headings[0] == item["expected"]:
            top1_correct += 1
        if item["expected"] in headings:
            recall_at_3 += 1
            rank = headings.index(item["expected"]) + 1
            reciprocal_rank_total += 1 / rank

        # Final filtered answer (score + matched-words gate) can drop
        # a passage that ranking recall@3 counted; record both.
        final = answer(item["question"], index=index)
        final_headings = [p["heading"] for p in final["passages"]]
        if item["expected"] in final_headings:
            final_answer_correct += 1
        details.append({
            "question": item["question"],
            "expected": item["expected"],
            "returned": headings,
            "final_answer_headings": final_headings,
            "best_score": results[0]["score"] if results else 0.0,
        })

    refused_correctly = 0
    for item in unanswerable:
        result = answer(item["question"], index=index)
        if result["refused"]:
            refused_correctly += 1
        details.append({
            "question": item["question"],
            "expected": None,
            "refused": result["refused"],
            "best_score": result["best_score"],
        })

    total = len(answerable)
    return {
        "corpus_passages": len(index.passages),
        "answerable_questions": total,
        "unanswerable_questions": len(unanswerable),
        "top1_accuracy": round(top1_correct / total, 4),
        "recall_at_3": round(recall_at_3 / total, 4),
        "final_answer_recall": round(final_answer_correct / total, 4),
        "mean_reciprocal_rank": round(reciprocal_rank_total / total, 4),
        "refusal_accuracy": round(
            refused_correctly / len(unanswerable), 4),
        "details": details,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
