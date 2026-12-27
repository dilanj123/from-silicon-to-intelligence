"""Phase 3: cited retrieval over the fault guide.

This is deliberately extractive. TF-IDF ranks the passages, and the
answer quotes them word for word with a file and line citation.
No language model writes new sentences, so an answer can only say
what the corpus says. Weak matches are refused, not answered.

Plain standard-library Python on purpose: the method is the point,
not the library.
"""

import math
import re
from collections import Counter
from pathlib import Path


# Where the corpus lives, relative to the repository root.
CORPUS_PATH = Path("docs/knowledge/fault-guide.md")

# Words that carry no topic, so they are ignored when matching.
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "my", "of",
    "on", "or", "should", "so", "that", "the", "this", "to", "what",
    "when", "why", "with",
}

# Below this cosine score we refuse rather than guess. Chosen from
# the labelled questions in data/questions.json: answerable questions
# score well above it, out-of-scope ones well below.
MIN_SCORE = 0.08


def stem(word):
    """Trim simple plurals, so stages and stage match."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def words(text):
    """Split text into lowercase topic words."""
    found = re.findall(r"[a-z0-9]+", text.lower())
    return [stem(word) for word in found if word not in STOP_WORDS]


def load_passages(path=CORPUS_PATH):
    """Split the markdown corpus into one passage per ## heading.

    Each passage keeps its heading and its first and last line
    numbers, so a citation points at the exact lines quoted.
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()

    passages = []
    heading = None
    start_line = None
    body_lines = []

    def finish(end_line):
        if heading is None:
            return
        text = " ".join(line.strip() for line in body_lines if line.strip())
        passages.append({
            "heading": heading,
            "source": str(path),
            "start_line": start_line,
            "end_line": end_line,
            "text": text,
        })

    for number, line in enumerate(lines, start=1):
        if line.startswith("## "):
            finish(number - 1)
            heading = line[3:].strip()
            start_line = number
            body_lines = []
        elif heading is not None:
            body_lines.append(line)
    finish(len(lines))

    return passages


class Index:
    """TF-IDF vectors for every passage, built once."""

    def __init__(self, passages):
        self.passages = passages

        # How many passages each word appears in. Rare words are
        # more informative, so they get a higher weight.
        document_count = Counter()
        for passage in passages:
            for word in set(words(passage["heading"] + " " + passage["text"])):
                document_count[word] += 1

        total = len(passages)
        self.idf = {}
        for word, count in document_count.items():
            self.idf[word] = math.log((1 + total) / (1 + count)) + 1

        self.vectors = []
        for passage in passages:
            # The heading counts twice: it names the topic.
            text = passage["heading"] + " " + passage["heading"]
            text = text + " " + passage["text"]
            self.vectors.append(self.vector(text))

    def vector(self, text):
        """Turn text into a TF-IDF vector, scaled to length 1."""
        counts = Counter(words(text))
        vector = {}
        for word, count in counts.items():
            if word in self.idf:
                # 1 + log(count): repeats help, but with diminishing
                # returns, so one word cannot dominate.
                vector[word] = (1 + math.log(count)) * self.idf[word]

        length = math.sqrt(sum(value * value for value in vector.values()))
        if length == 0:
            return {}
        scaled = {}
        for word, value in vector.items():
            scaled[word] = value / length
        return scaled

    def search(self, question, top_k=3):
        """Return the best-matching passages, best first.

        Each result is the passage plus its cosine score, which is
        just the dot product because both vectors have length 1.
        """
        query = self.vector(question)
        if not query:
            return []

        scored = []
        for passage, vector in zip(self.passages, self.vectors):
            score = 0.0
            for word, value in query.items():
                score += value * vector.get(word, 0.0)
            scored.append((score, passage))

        # Sort by score, then heading, so ties are deterministic.
        scored.sort(key=lambda item: (-item[0], item[1]["heading"]))

        results = []
        for score, passage in scored[:top_k]:
            result = dict(passage)
            result["score"] = round(score, 4)
            passage_words = set(words(
                passage["heading"] + " " + passage["text"]))
            result["matched_words"] = len(set(query) & passage_words)
            results.append(result)
        return results


def first_sentences(text, count=2):
    """The first few sentences of a passage, quoted exactly."""
    sentences = re.split(r"(?<=[.!?]) ", text)
    return " ".join(sentences[:count])


def answer(question, index=None, top_k=3):
    """Answer by quoting retrieved passages, or refuse.

    Returns a dict with the quoted passages and their citations,
    or refused=True when nothing matches well enough.
    """
    if index is None:
        index = Index(load_passages())

    results = index.search(question, top_k=top_k)
    # One shared word is not evidence, however strong: an
    # out-of-scope question mentioning only "temperature" must be
    # refused, not answered from the thermal passage. Require at
    # least two matched topic words. (Lexical limit, stated in the
    # README: two overlapping words can still mislead.)
    good = []
    for result in results:
        if (result["score"] >= MIN_SCORE
                and result["matched_words"] >= 2):
            good.append(result)

    if not good:
        best = results[0]["score"] if results else 0.0
        return {
            "question": question,
            "refused": True,
            "best_score": best,
            "passages": [],
            "text": "I do not have a passage that answers that. "
                    "The corpus only covers the nine telemetry "
                    "scenarios, leakage, quantisation and retrieval.",
        }

    quoted = []
    lines = []
    for result in good:
        quote = first_sentences(result["text"])
        citation = (f"{result['source']}:"
                    f"{result['start_line']}-{result['end_line']}")
        quoted.append({
            "heading": result["heading"],
            "quote": quote,
            "citation": citation,
            "score": result["score"],
        })
        lines.append(f'"{quote}" [{citation}]')

    return {
        "question": question,
        "refused": False,
        "best_score": good[0]["score"],
        "passages": quoted,
        "text": "\n".join(lines),
    }
