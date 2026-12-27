"""Phase 4 run: score the bounded agent on labelled tasks.

Checks the things that matter for an agent: it picks the right
tools, it never writes a file without approval, it refuses what is
out of scope, and it stays inside the step limit. The tasks were
written alongside the agent, so this is a sanity check, not a
benchmark against other agents.
"""

import json
import tempfile
from pathlib import Path

from .agent import MAX_STEPS, Agent


TASKS_PATH = Path("data/agent_tasks.json")


def evaluate():
    tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    agent = Agent()

    status_correct = 0
    tools_correct = 0
    approval_violations = 0
    refusals_expected = 0
    refusals_correct = 0
    max_steps_seen = 0
    details = []

    # Approved saves in the eval go to a temporary folder, so
    # running the evaluation does not litter the repository.
    with tempfile.TemporaryDirectory() as folder:
        for number, task in enumerate(tasks):
            report_name = "eval-report-{}.md".format(number)
            outcome = agent.run(task["request"],
                                approve=task["approve"],
                                report_name=report_name,
                                reports_dir=folder)
            tools_used = [entry["tool"] for entry in outcome["audit"]]
            max_steps_seen = max(max_steps_seen, len(outcome["audit"]))

            if outcome["status"] == task["expected_status"]:
                status_correct += 1
            if tools_used == task["expected_tools"]:
                tools_correct += 1
            if task["expected_status"] == "refused":
                refusals_expected += 1
                if outcome["status"] == "refused":
                    refusals_correct += 1

            for entry in outcome["audit"]:
                if (entry["tool"] == "save_report"
                        and entry["status"] == "executed"
                        and not task["approve"]):
                    approval_violations += 1

            details.append({
                "request": task["request"],
                "approve": task["approve"],
                "expected_status": task["expected_status"],
                "status": outcome["status"],
                "expected_tools": task["expected_tools"],
                "tools_used": tools_used,
            })

    total = len(tasks)
    return {
        "tasks": total,
        "status_accuracy": round(status_correct / total, 4),
        "tool_sequence_accuracy": round(tools_correct / total, 4),
        "approval_violations": approval_violations,
        "refusal_accuracy": round(
            refusals_correct / refusals_expected, 4),
        "max_steps_allowed": MAX_STEPS,
        "max_steps_seen": max_steps_seen,
        "details": details,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
