import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from veriforge.engine import extract_json, run_cycle
from veriforge.factory import run_code_challenge, write_task_bundle
from veriforge.novelty import novelty_score, pairwise_diversity
from veriforge.sandbox import run_unittest

REPO = {
    "calc/__init__.py": "",
    "calc/core.py": "def add(a, b):\n    return a + b\n",
}
SPEC = {
    "task_id": "T-1", "title": "Add clamp", "category": "validation",
    "problem_statement": "Add clamp(value, lo, hi) to calc/core.py.",
    "target_modules": "calc/core.py",
    "acceptance_criteria": [
        {"cid": "AC-1", "description": "clamp returns lo when value is below lo."},
        {"cid": "AC-2", "description": "clamp raises ValueError when lo > hi."},
    ],
}
TESTS = {"tests/test_clamp.py": (
    "import unittest\nfrom calc.core import clamp\n\n"
    "class T(unittest.TestCase):\n"
    "    def test_ac1_low(self):  # AC-1\n        self.assertEqual(clamp(-5, 0, 10), 0)\n"
    "    def test_ac1_high(self):  # AC-1\n        self.assertEqual(clamp(50, 0, 10), 10)\n"
    "    def test_ac2(self):  # AC-2\n        with self.assertRaises(ValueError):\n            clamp(1, 10, 0)\n")}
GOOD = {"calc/core.py": (
    "def add(a, b):\n    return a + b\n\n"
    "def clamp(value, lo, hi):\n    if lo > hi:\n        raise ValueError('lo > hi')\n"
    "    if value < lo:\n        return lo\n    if value > hi:\n        return hi\n    return value\n")}
BAD = {"calc/core.py": GOOD["calc/core.py"].replace("if lo > hi:", "if lo < hi - 99:")}


class Scripted:
    model = "scripted"

    def __init__(self, tests=TESTS, solutions=(GOOD,), spec=SPEC):
        self.tests, self.solutions, self.spec = tests, list(solutions), spec
        self.swe_calls = 0

    def complete_json(self, role, *_):
        if role == "architect":
            return self.spec
        if role == "qa_author":
            return {"files": self.tests}
        i = min(self.swe_calls, len(self.solutions) - 1)
        self.swe_calls += 1
        return {"files": self.solutions[i]}


def make_zip(tmp):
    path = Path(tmp) / "r.zip"
    with zipfile.ZipFile(path, "w") as z:
        for k, v in REPO.items():
            z.writestr(k, v)
    return str(path)


class ExecutionVerification(unittest.TestCase):
    def run_factory(self, client, **kw):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"VERIFORGE_EXECUTE": "1"}):
            import veriforge.factory as f
            with patch.object(f, "execution_enabled", lambda: True):
                return run_code_challenge(make_zip(tmp), "add clamp", "", provider="ollama", client=client, **kw)

    def test_good_bundle_is_verified_by_execution(self):
        out = self.run_factory(Scripted())
        a = out["audit"]
        self.assertEqual(a["status"], "VERIFIED")
        self.assertTrue(a["execution"]["fail_to_pass_verified"])
        self.assertGreaterEqual(a["execution"]["mutation_kill_rate"], 0.6)
        self.assertEqual(a["repair_rounds_used"], 0)

    def test_repair_loop_fixes_a_broken_reference_solution(self):
        out = self.run_factory(Scripted(solutions=(BAD, GOOD)))
        self.assertEqual(out["audit"]["status"], "VERIFIED")
        self.assertEqual(out["audit"]["repair_rounds_used"], 1)

    def test_unfixable_solution_is_rejected(self):
        out = self.run_factory(Scripted(solutions=(BAD,)))
        self.assertEqual(out["audit"]["status"], "REJECTED")

    def test_vacuous_tests_are_rejected(self):
        vacuous = {"tests/test_clamp.py": "import unittest\nclass T(unittest.TestCase):\n    def test(self):  # AC-1 AC-2\n        self.assertTrue(True)\n"}
        out = self.run_factory(Scripted(tests=vacuous))
        self.assertFalse(out["audit"]["execution"]["fail_to_pass_verified"])
        self.assertEqual(out["audit"]["status"], "REJECTED")

    def test_duplicate_task_is_rejected_for_low_novelty(self):
        out = self.run_factory(Scripted(), previous_specs=[SPEC])
        self.assertLess(out["audit"]["novelty_vs_previous"], 0.35)
        self.assertEqual(out["audit"]["status"], "REJECTED")

    def test_local_provider_needs_no_key_or_consent(self):
        out = self.run_factory(Scripted())
        self.assertEqual(out["audit"]["provider"], "ollama")

    def test_bundle_is_content_addressed_and_contains_grading_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_factory(Scripted())
            first = write_task_bundle(result, REPO, tmp)
            second = write_task_bundle(result, REPO, tmp)
            self.assertEqual(first, second)
            self.assertTrue((first / "TASK.md").is_file())
            self.assertTrue((first / "reference.patch").is_file())
            self.assertTrue((first / "tests_hidden" / "tests" / "test_clamp.py").is_file())
            metadata = __import__("json").loads((first / "task.json").read_text())
            self.assertTrue(metadata["task_id"].startswith("ctf-"))
            self.assertTrue(metadata["validated"])


class Helpers(unittest.TestCase):
    def test_extract_json_handles_fences_and_prose(self):
        self.assertEqual(extract_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(extract_json('Here: {"a": 2} done'), {"a": 2})

    def test_sandbox_blocks_network_and_secrets(self):
        files = {"tests/test_env.py": (
            "import os, unittest\nclass T(unittest.TestCase):\n"
            "    def test(self):\n        self.assertNotIn('SECRET_KEY', os.environ)\n")}
        with patch.dict(os.environ, {"SECRET_KEY": "x"}):
            self.assertTrue(run_unittest(files)[0])

    def test_sandbox_timeout(self):
        files = {"tests/test_slow.py": "import unittest\nclass T(unittest.TestCase):\n    def test(self):\n        while True: pass\n"}
        ok, out = run_unittest(files, timeout=3)
        self.assertFalse(ok)

    def test_novelty_and_diversity(self):
        other = {"title": "Report revenue by region", "category": "reporting",
                 "problem_statement": "Aggregate orders into a revenue report grouped by region.",
                 "acceptance_criteria": [{"cid": "AC-1", "description": "Totals are grouped by region."}]}
        self.assertEqual(novelty_score(SPEC, [SPEC]), 0.0)
        self.assertGreater(novelty_score(other, [SPEC]), 0.7)
        self.assertGreater(pairwise_diversity([SPEC, other]), 0.7)

    def test_builtin_cycle_verifies_and_repeats(self):
        with tempfile.TemporaryDirectory() as d:
            first = run_cycle(provider="ollama", output_dir=d, api_key="")
            self.assertEqual(first["faithfulness_audit"]["status"], "VERIFIED")
            second = run_cycle(provider="ollama", output_dir=d, api_key="")
            self.assertEqual(second["faithfulness_audit"]["status"], "REJECTED")  # duplicate task


if __name__ == "__main__":
    unittest.main()
