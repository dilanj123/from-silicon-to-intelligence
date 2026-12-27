"""Ask the fault guide a question from the command line.

Example:
    python3 -m src.ask "why is the FIFO nearly full?"
"""

import sys

from .retrieval import answer


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python3 -m src.ask "your question"')
        raise SystemExit(2)

    question = " ".join(sys.argv[1:])
    result = answer(question)
    print(result["text"])
