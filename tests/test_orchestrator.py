import importlib.util
import os
import tempfile
import unittest
from unittest.mock import patch

from tests.test_execution import BAD, GOOD, Scripted, make_zip

HAS_LANGGRAPH = importlib.util.find_spec("langgraph") is not None


@unittest.skipUnless(HAS_LANGGRAPH, "pip install langgraph to run the graph tests")
class GraphOrchestration(unittest.TestCase):
    def run_factory(self, client):
        from veriforge.factory import run_code_challenge
        import veriforge.factory as f

        with tempfile.TemporaryDirectory() as tmp, patch.object(f, "execution_enabled", lambda: True):
            return run_code_challenge(make_zip(tmp), "add clamp", "", provider="google_ai_studio", client=client)

    def nodes(self, out):
        return [step["node"] for step in out["audit"]["orchestration"]["trace"]]

    def test_happy_path_visits_every_stage_once(self):
        out = self.run_factory(Scripted())
        self.assertEqual(out["audit"]["status"], "VERIFIED")
        self.assertEqual(out["audit"]["orchestration"]["engine"], "langgraph")
        self.assertEqual(
            self.nodes(out), ["architect", "qa_author", "ref_swe", "check", "execute", "finalize"]
        )

    def test_failed_reference_goes_through_repair_then_reverifies(self):
        out = self.run_factory(Scripted(solutions=(BAD, GOOD)))
        self.assertEqual(out["audit"]["repair_rounds_used"], 1)
        self.assertEqual(
            self.nodes(out),
            ["architect", "qa_author", "ref_swe", "check", "execute", "repair", "execute", "finalize"],
        )

    def test_repair_rounds_are_bounded(self):
        out = self.run_factory(Scripted(solutions=(BAD,)))
        self.assertEqual(out["audit"]["status"], "REJECTED")
        self.assertEqual(self.nodes(out).count("repair"), 2)  # VERIFORGE_REPAIR_ROUNDS default

    def test_no_execution_skips_straight_to_finalize(self):
        from veriforge.factory import run_code_challenge

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"VERIFORGE_EXECUTE": "0"}):
            out = run_code_challenge(make_zip(tmp), "add clamp", "", provider="google_ai_studio", client=Scripted())
        self.assertEqual(self.nodes(out), ["architect", "qa_author", "ref_swe", "check", "finalize"])
        self.assertEqual(out["audit"]["status"], "STATIC_CHECKS_PASSED")


if __name__ == "__main__":
    unittest.main()
