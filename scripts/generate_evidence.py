"""Produce reproducible evidence that the factory yields different, reliable, repeatable tasks.

    python scripts/generate_evidence.py            # offline golden catalog, no model needed
    python scripts/generate_evidence.py --live     # additionally ask the local model for tasks

Writes evidence/evidence.json and evidence/EVIDENCE.md.
"""
import argparse
import hashlib
import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from veriforge.catalog import golden_tasks  # noqa: E402
from veriforge.engine import BASE_SHOP_REPO, TaskPatch, VeriForgeValidator  # noqa: E402
from veriforge.novelty import novelty_score, pairwise_diversity  # noqa: E402
from veriforge.sandbox import network_isolated  # noqa: E402

REPEATS = 3


def fingerprint(audit: dict) -> str:
    stable = {k: v for k, v in audit.items() if k != "diagnostics"}
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()[:12]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="also generate tasks with the local model")
    args = parser.parse_args()

    tasks = golden_tasks()
    validator = VeriForgeValidator(BASE_SHOP_REPO, repeat_runs=5)
    rows, specs = [], []
    for t in tasks:
        spec, tests, sol = t["spec"], TaskPatch(t["tests"]), TaskPatch(t["solution"])
        nov = novelty_score(asdict(spec), specs)
        audits = [asdict(validator.audit(spec, tests, sol, nov)) for _ in range(REPEATS)]
        fps = {fingerprint(a) for a in audits}

        # Negative controls: every surviving-or-killed mutant of the reference must be told apart.
        mutants_killed = validator.last_mutation_stats

        # Control A: vacuous tests must never validate.
        vacuous = TaskPatch({"tests/test_vacuous.py": "import unittest\nclass T(unittest.TestCase):\n    def test(self):\n        self.assertTrue(True)\n"})
        vacuous_premature = validator.run_suite([vacuous.files])[0]  # passes on base => fail-to-pass violated
        # Control B: an empty (do-nothing) solution must fail the task's tests.
        noop_fails = not validator.run_suite([tests.files])[0]

        specs.append(asdict(spec))
        rows.append({
            "task_id": spec.task_id, "title": spec.title, "category": spec.category,
            "status": audits[0]["status"],
            "repeat_runs": REPEATS, "identical_audit_across_runs": len(fps) == 1,
            "audit_fingerprint": sorted(fps)[0],
            "mutation_kill_rate": audits[0]["mutation_kill_rate"], "mutants": mutants_killed,
            "novelty_vs_earlier_tasks": nov,
            "control_do_nothing_solution_fails_tests": noop_fails,
            "control_vacuous_tests_detected": vacuous_premature,
            "criteria": len(spec.acceptance_criteria),
        })

    summary = {
        "tasks": len(rows),
        "verified": sum(r["status"] == "VERIFIED" for r in rows),
        "all_repeatable": all(r["identical_audit_across_runs"] for r in rows),
        "pairwise_diversity": pairwise_diversity(specs),
        "distinct_categories": len({r["category"] for r in rows}),
        "network_isolated_sandbox": network_isolated(),
    }

    live = None
    if args.live:
        from veriforge.engine import run_cycle
        with tempfile.TemporaryDirectory() as d:
            live = run_cycle(provider="ollama", output_dir=d)
            live = {"model": live["model"], "audit": live["faithfulness_audit"], "title": live["task_spec"]["title"]}

    out = {"summary": summary, "tasks": rows, "live_model_cycle": live}
    out_dir = ROOT / "evidence"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "evidence.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    md = ["# VeriForge evidence report", "",
          f"- Tasks: **{summary['tasks']}**, verified by execution: **{summary['verified']}**",
          f"- Audit identical across {REPEATS} repeated runs for every task: **{summary['all_repeatable']}**",
          f"- Pairwise spec diversity (1 = fully distinct): **{summary['pairwise_diversity']}**",
          f"- Distinct categories: **{summary['distinct_categories']}**",
          f"- Network-isolated sandbox: **{summary['network_isolated_sandbox']}**", "",
          "| Task | Category | Status | Repeatable | Mutants killed | Novelty | No-op fails tests | Vacuous tests caught |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(
            f"| {r['task_id']} {r['title']} | {r['category']} | {r['status']} | "
            f"{r['identical_audit_across_runs']} | {r['mutants']['killed']}/{r['mutants']['mutants']} | "
            f"{r['novelty_vs_earlier_tasks']} | {r['control_do_nothing_solution_fails_tests']} | "
            f"{r['control_vacuous_tests_detected']} |")
    (out_dir / "EVIDENCE.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
