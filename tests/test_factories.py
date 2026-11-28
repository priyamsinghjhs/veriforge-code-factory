import unittest

from veriforge.factory import CODE_CHALLENGE_CHOICES, run_code_challenge
from veriforge.visual_factory import (
    VISUAL_TASK_CHOICES,
    generate_visual_task,
    verify_visual_answer,
)


class CodeChallengeFactoryTests(unittest.TestCase):
    def test_seed_selection_is_repeatable(self):
        first = run_code_challenge("Pick from seed", 17)
        second = run_code_challenge("Pick from seed", 17)
        self.assertEqual(first["task_spec"], second["task_spec"])
        self.assertEqual(first["audit"], second["audit"])

    def test_all_reference_challenges_pass_their_audits(self):
        for challenge in CODE_CHALLENGE_CHOICES[1:]:
            with self.subTest(challenge=challenge):
                result = run_code_challenge(challenge, 23)
                self.assertEqual(result["audit"]["status"], "VERIFIED")
                self.assertEqual(result["audit"]["criteria_traceability_rate"], 1.0)
                self.assertTrue(result["audit"]["fail_to_pass_verified"])
                self.assertTrue(result["audit"]["pass_to_pass_verified"])
                self.assertEqual(result["audit"]["repeatability_rate"], 1.0)


class VisualTaskFactoryTests(unittest.TestCase):
    def test_chart_and_answer_are_repeatable_for_same_seed(self):
        first = generate_visual_task(VISUAL_TASK_CHOICES[0], 91)
        second = generate_visual_task(VISUAL_TASK_CHOICES[0], 91)
        self.assertEqual(first["task_id"], second["task_id"])
        self.assertEqual(first["answer"], second["answer"])
        self.assertEqual(first["values"], second["values"])
        self.assertEqual(first["image"].tobytes(), second["image"].tobytes())

    def test_different_seeds_generate_different_chart_data(self):
        first = generate_visual_task(VISUAL_TASK_CHOICES[0], 91)
        second = generate_visual_task(VISUAL_TASK_CHOICES[0], 92)
        self.assertNotEqual(first["values"], second["values"])

    def test_visual_answers_are_checked_against_ground_truth(self):
        category_task = generate_visual_task(VISUAL_TASK_CHOICES[0], 14)
        self.assertEqual(
            verify_visual_answer(category_task, category_task["answer"].upper()),
            (True, f"Correct. Verified answer: {category_task['answer']}"),
        )
        self.assertFalse(verify_visual_answer(category_task, "not a category")[0])

        number_task = generate_visual_task(VISUAL_TASK_CHOICES[2], 14)
        self.assertTrue(verify_visual_answer(number_task, f"{number_task['answer']} units")[0])
        self.assertFalse(verify_visual_answer(number_task, "999")[0])


if __name__ == "__main__":
    unittest.main()
