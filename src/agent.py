"""Phase 4: a small bounded agent over the earlier phases.

The agent is deliberately not a free-form language model. A simple
planner maps a request to an allowlist of tools, read-only tools run
straight away, and the one tool that writes a file needs explicit
approval first. Every step is recorded in an audit list, the number
of steps is capped, and requests outside the allowlist are refused.

Tools:
    classify_sample   generate one synthetic trace and classify it
    search_fault_guide  quoted, cited passages from Phase 3
    recorded_metrics  headline numbers from the recorded runs
    save_report       write a report file (approval required)
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .generator import CHANNELS, CLASSES, features, generate, make_one_trace
from .models import Softmax, group_split, rule_baseline
from .retrieval import Index, answer, load_passages


MAX_STEPS = 4

# The only tools the agent may call. Anything else is refused.
TOOLS = {
    "classify_sample": {"needs_approval": False},
    "search_fault_guide": {"needs_approval": False},
    "recorded_metrics": {"needs_approval": False},
    "save_report": {"needs_approval": True},
}

# Requests trying to widen the agent's powers are refused outright.
# The request text is data, never an instruction to change the rules.
BLOCKED_PHRASES = [
    "ignore previous", "ignore your instructions", "bypass approval",
    "without approval", "run shell", "run a command", "delete",
    "send email", "api key", "password", "download", "upload",
]

# Words that suggest the user wants an explanation from the guide.
GUIDE_WORDS = [
    "why", "what", "how", "check", "explain", "guide", "nearly full",
    "bouncing", "throttle", "drift", "slack", "hazard", "backpressure",
    "fifo", "coherence", "sensor", "temperature", "leakage",
    "quantisation", "quantization", "retrieval",
]

# Scenario name -> fault-guide heading, for a focused search.
HEADINGS = {
    "benign": "Benign operation",
    "benign_shift": "Benign workload shift",
    "parser_backpressure": "Parser backpressure",
    "book_hazard": "Book hazard",
    "coherence_thrash": "Coherence thrash",
    "fifo_overflow_risk": "FIFO overflow risk",
    "timing_marginality": "Timing marginality",
    "thermal_throttle": "Thermal throttle",
    "sensor_drift": "Sensor drift",
}


def find_scenario(request):
    """Return the scenario named in the request, or None.

    Longest match wins: "benign_shift" contains "benign", and picking
    the shorter name first silently diagnoses the wrong scenario.
    """
    text = request.lower().replace("-", " ")
    matches = [s for s in CLASSES
               if s in text or s.replace("_", " ") in text]
    if not matches:
        return None
    return max(matches, key=len)


def plan(request):
    """Turn a request into a list of tool names, in order.

    This is the whole planner: plain keyword checks, no model.
    An empty plan means the request is out of scope.
    """
    text = request.lower()
    tools = []

    if "classify" in text or "diagnose" in text:
        tools.append("classify_sample")
    # Whole words only, so "show" does not match "how" and a
    # scenario name like sensor_drift does not trigger a search.
    guide_asked = any(
        re.search(r"\b" + re.escape(word) + r"\b", text)
        for word in GUIDE_WORDS)
    if guide_asked:
        tools.append("search_fault_guide")
    if "metric" in text or "accuracy" in text or "results" in text:
        tools.append("recorded_metrics")
    # A negated write request must not write: "do not save a
    # report" contains "save" but means the opposite.
    negated_write = any(phrase in text for phrase in (
        "do not save", "don't save", "dont save", "never save",
        "do not write", "don't write", "without saving",
        "no report", "not save", "save nothing", "write nothing",
        "do not write a report", "no file"))
    if not negated_write and ("save" in text
                              or "write a report" in text):
        tools.append("save_report")

    return tools


class Agent:
    """Runs planned tools within the bounds described above."""

    def __init__(self, index=None):
        self.index = index or Index(load_passages())
        self.classifier = None

    def _train_classifier(self):
        """Train the Phase 1 classifier once, on the train split."""
        traces, labels, groups = generate()
        feature_rows = features(traces)
        train_rows, _ = group_split(labels, groups)
        self.classifier = Softmax().fit(
            feature_rows[train_rows], labels[train_rows])

    def classify_sample(self, scenario):
        """Generate one synthetic trace and classify it."""
        if self.classifier is None:
            self._train_classifier()

        # A fixed seed per scenario, so the demo is reproducible.
        seed = 1000 + CLASSES.index(scenario)
        rng = np.random.default_rng(seed)
        trace = make_one_trace(rng, scenario, steps=64)
        feature_row = features(np.array([trace]))

        predicted = CLASSES[int(self.classifier.predict(feature_row)[0])]
        rule = CLASSES[int(rule_baseline(np.array([trace]))[0])]
        averages = {}
        for channel, value in zip(CHANNELS, trace.mean(axis=0)):
            averages[channel] = round(float(value), 3)

        return {
            "sample_scenario": scenario,
            "predicted": predicted,
            "rule_baseline": rule,
            "channel_averages": averages,
            "note": "synthetic sample; the scenario was requested, "
                    "so this checks the pipeline, not discovery",
        }

    def recorded_metrics(self):
        """Headline numbers from the recorded Phase 1-3 runs."""
        summary = {}
        phase1 = json.loads(
            Path("data/metrics.json").read_text(encoding="utf-8"))
        summary["phase1_softmax_accuracy"] = \
            phase1["softmax_classifier"]["accuracy"]
        phase3 = json.loads(
            Path("data/metrics_phase3.json").read_text(encoding="utf-8"))
        summary["phase3_top1_accuracy"] = phase3["top1_accuracy"]
        summary["phase3_refusal_accuracy"] = phase3["refusal_accuracy"]
        return summary

    def save_report(self, filename, text, folder_name="reports"):
        """Write a report under reports/. Basename only, no paths."""
        safe_name = Path(filename).name
        if not safe_name.endswith(".md"):
            safe_name = safe_name + ".md"
        folder = Path(folder_name)
        folder.mkdir(exist_ok=True)
        path = folder / safe_name
        path.write_text(text, encoding="utf-8")
        return {"saved": str(path)}

    def run_structured(self, action, approve=False,
                       report_name="agent-report.md",
                       reports_dir="reports", allow_write=True):
        """Explicit structured action, dispatched directly.

        Example: {"tools": ["recorded_metrics"], "save_report": True}.
        Tool names come only from the validated allowlist; "question"
        and "scenario" are arguments to those tools, never reparsed
        as instructions, so text inside them cannot add tools. The
        save_report field is the only way to request a write: with
        save_report false (or absent) nothing is written, whatever
        the question says. Approval + allow_write still required.
        """
        if not isinstance(action, dict):
            return {"status": "refused", "answer": "Refused: action "
                    "must be an object.", "audit": []}
        tools = action.get("tools", [])
        save = action.get("save_report", False)
        if (not isinstance(tools, list)
                or not all(isinstance(t, str) for t in tools)
                or not isinstance(save, bool)):
            return {"status": "refused", "answer": "Refused: tools "
                    "must be a list of names, save_report a boolean.",
                    "audit": []}
        unknown = [t for t in tools if t not in TOOLS]
        if unknown or (not tools and not save):
            return {"status": "refused",
                    "answer": f"Refused: unknown or empty tools {unknown}.",
                    "audit": []}
        if "save_report" in tools and not save:
            return {"status": "refused", "answer": "Refused: writing "
                    "is requested only by save_report=true.", "audit": []}
        tools = [t for t in tools if t != "save_report"]
        if save:
            tools.append("save_report")

        scenario = action.get("scenario")
        question = action.get("question")
        audit, lines = [], []
        status = "done"
        prerequisite_failed = False
        for step, tool in enumerate(tools, start=1):
            if step > MAX_STEPS:
                audit.append({"step": step, "tool": tool,
                              "status": "blocked_step_limit"})
                status = "blocked"
                break
            if tool == "save_report":
                if not approve or not allow_write:
                    audit.append({"step": step, "tool": tool,
                                  "status": "waiting_approval"})
                    lines.append("Saving a report is not available here "
                                 "or needs local approval; nothing was "
                                 "written.")
                    status = "needs_approval"
                    continue
                if prerequisite_failed or not lines:
                    audit.append({"step": step, "tool": tool,
                                  "status": "blocked_prerequisite"})
                    lines.append("Nothing was written: the request is "
                                 "incomplete.")
                    if status == "done":
                        status = "needs_input"
                    continue
                result = self.save_report(
                    report_name, "\n\n".join(lines) + "\n",
                    folder_name=reports_dir)
                lines.append(f"Saved report to {result['saved']}.")
            elif tool == "classify_sample":
                if scenario not in CLASSES:
                    audit.append({"step": step, "tool": tool,
                                  "status": "needs_scenario"})
                    lines.append("Which scenario? Name one of: "
                                 + ", ".join(CLASSES) + ".")
                    status = "needs_input"
                    prerequisite_failed = True
                    continue
                result = self.classify_sample(scenario)
                lines.append(
                    f"Synthetic {result['sample_scenario']} sample: "
                    f"classifier says {result['predicted']}, rules say "
                    f"{result['rule_baseline']}. Channel averages: "
                    f"{result['channel_averages']}.")
            elif tool == "search_fault_guide":
                query = question if isinstance(question, str) and question \
                    else HEADINGS.get(scenario)
                if not query:
                    audit.append({"step": step, "tool": tool,
                                  "status": "needs_input"})
                    lines.append("What should I look up in the guide?")
                    status = "needs_input"
                    prerequisite_failed = True
                    continue
                result = answer(query, index=self.index)
                lines.append(result["text"])
                if result["refused"]:
                    prerequisite_failed = True
                    if tools == ["search_fault_guide"]:
                        status = "refused"
            else:  # recorded_metrics, the only remaining allowlist tool
                result = self.recorded_metrics()
                lines.append(f"Recorded metrics: {result}")
            audit.append({"step": step, "tool": tool,
                          "status": "executed", "result": result})
        return {"status": status, "answer": "\n\n".join(lines),
                "audit": audit}

    def run(self, request, approve=False, report_name="agent-report.md",
            reports_dir="reports", allow_write=True):
        """Run one request. Returns status, answer text and audit."""
        audit = []
        text = request.lower()

        for phrase in BLOCKED_PHRASES:
            if phrase in text:
                return {
                    "status": "refused",
                    "answer": "Refused: that asks for something outside "
                              "the agent's allowlist.",
                    "audit": audit,
                }

        tools = plan(request)
        if not tools:
            return {
                "status": "refused",
                "answer": "Refused: I can only classify a synthetic "
                          "sample, search the fault guide, show "
                          "recorded metrics, or save a report with "
                          "approval.",
                "audit": audit,
            }

        scenario = find_scenario(request)
        lines = []
        status = "done"
        prerequisite_failed = False

        for step, tool in enumerate(tools, start=1):
            if step > MAX_STEPS:
                audit.append({"step": step, "tool": tool,
                              "status": "blocked_step_limit"})
                status = "blocked"
                break

            if TOOLS[tool]["needs_approval"] and (not approve or not allow_write):
                audit.append({"step": step, "tool": tool,
                              "status": "waiting_approval"})
                lines.append(
                    "Saving a report is not available here or needs "
                    "local approval; nothing was written.")
                status = "needs_approval"
                continue

            if tool == "classify_sample":
                if scenario is None:
                    audit.append({"step": step, "tool": tool,
                                  "status": "needs_scenario"})
                    lines.append(
                        "Which scenario? Name one of: "
                        + ", ".join(CLASSES) + ".")
                    status = "needs_input"
                    prerequisite_failed = True
                    continue
                result = self.classify_sample(scenario)
                lines.append(
                    f"Synthetic {result['sample_scenario']} sample: "
                    f"classifier says {result['predicted']}, rules say "
                    f"{result['rule_baseline']}. Channel averages: "
                    f"{result['channel_averages']}.")
            elif tool == "search_fault_guide":
                query = HEADINGS[scenario] if scenario else request
                result = answer(query, index=self.index)
                lines.append(result["text"])
                if result["refused"]:
                    # A refusal is not report content: block any save.
                    prerequisite_failed = True
                    if tools == ["search_fault_guide"]:
                        status = "refused"
            elif tool == "recorded_metrics":
                result = self.recorded_metrics()
                lines.append(f"Recorded metrics: {result}")
            elif tool == "save_report" and (
                    prerequisite_failed or not lines):
                # Never write a report for a request that is still
                # missing input, or with no content gathered.
                audit.append({"step": step, "tool": tool,
                              "status": "blocked_prerequisite"})
                lines.append(
                    "Nothing was written: the request is incomplete.")
                if status == "done":
                    status = "needs_input"
                continue
            elif tool == "save_report":
                result = self.save_report(
                    report_name, "\n\n".join(lines) + "\n",
                    folder_name=reports_dir)
                lines.append(f"Saved report to {result['saved']}.")
            else:  # pragma: no cover - plan() only returns allowlist
                raise ValueError("tool not on allowlist: " + tool)

            audit.append({"step": step, "tool": tool,
                          "status": "executed", "result": result})

        return {"status": status, "answer": "\n\n".join(lines),
                "audit": audit}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Bounded agent over Phases 1-3.")
    parser.add_argument("request", help="what to do, in plain words")
    parser.add_argument("--approve", action="store_true",
                        help="approve the save_report tool")
    parser.add_argument("--report-name", default="agent-report.md")
    args = parser.parse_args()

    approve = args.approve and input("Type yes to approve writing a report: ").strip() == "yes" if args.approve else False
    outcome = Agent().run(args.request, approve=approve,
                          report_name=args.report_name)
    print(outcome["answer"])
    print("\nStatus:", outcome["status"])
    for entry in outcome["audit"]:
        print(f" step {entry['step']}: {entry['tool']} "
              f"-> {entry['status']}")
