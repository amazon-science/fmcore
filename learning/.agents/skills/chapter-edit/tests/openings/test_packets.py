"""Check the test material. These checks do not score a worker's response."""

from fractions import Fraction
import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest

import prepare


def brief(case):
    return prepare.packet(case, prepare.SKILLS)["assignment.md"].decode()


class PacketTests(unittest.TestCase):
    def test_bus_stopping_point(self):
        original, moved, repeated = prepare.bus_versions()
        original_prefix = prepare.through_control(original)
        moved_prefix = prepare.through_control(moved)
        self.assertEqual(original_prefix, prepare.through_control(repeated))
        self.assertEqual(original_prefix, moved_prefix.replace(prepare.BUS_PURPOSE + " ", ""))
        self.assertNotIn(prepare.BUS_PURPOSE, original_prefix)
        self.assertTrue(moved_prefix.endswith(prepare.BUS_PURPOSE + " " + prepare.BUS_CONTROL))
        self.assertEqual([text.count(prepare.BUS_PURPOSE) for text in (original, moved, repeated)], [1, 1, 2])
        self.assertEqual(brief("bus-read-1"), brief("bus-read-2").replace(prepare.BUS_PURPOSE + " ", ""))
        for case in ("bus-read-1", "bus-read-2"):
            self.assertIn(prepare.BUS_CONTROL + "\n\n" + prepare.BUS_QUESTION, brief(case))
            self.assertNotIn("In each test,", brief(case))

    def test_reader_gets_only_the_passage_and_question(self):
        for case in prepare.LEARNER_CASES:
            with self.subTest(case=case):
                # No skills checkout is available to build a cold reader's packet.
                files = prepare.packet(case, Path("/unavailable"))
                self.assertEqual(set(files), {"assignment.md"})
                text = files["assignment.md"].decode()
                for hidden in (".agents/", "correct=", "feedback-", "<!--", "proposal.md", case):
                    self.assertNotIn(hidden, text)
                self.assertIn("P1. ", text)

    def test_region_changes_only_the_fact_in_the_passage(self):
        common = None
        for case, rule in prepare.REGION_DRAWS.items():
            text = brief(case)
            self.assertTrue(text.endswith(prepare.REGION_QUESTION + "\n"))
            self.assertEqual(text.count(rule), 1)
            without_rule = text.replace(rule, "")
            if common is None:
                common = without_rule
            self.assertEqual(common, without_rule)
            for cue in ("10/12", "70%", "5/6", "83.3", "denominator", "weight", "pool"):
                self.assertNotIn(cue, text)
        counts = re.findall(r"had (\d+) returned orders? out of (\d+) orders", prepare.fixture("region-body.md"))
        stores = [(int(returns), int(orders)) for returns, orders in counts]
        self.assertEqual(len(stores), 2)
        returns = sum(pair[0] for pair in stores)
        orders = sum(pair[1] for pair in stores)
        self.assertEqual(Fraction(returns, orders), Fraction(5, 6))
        self.assertEqual(sum(Fraction(r, n) for r, n in stores) / len(stores), Fraction(7, 10))

    def test_reference_changes_one_policy_at_one_use(self):
        original, changed = brief("references"), brief("references-2")
        self.assertEqual(original.replace("Compare (b) with (c)", "Compare (a) with (c)"), changed)
        self.assertNotEqual(original, changed)
        self.assertEqual(changed.count('correct="B"'), 1)
        choices = changed.split("Which interval does the operator measure?\n\n")[1].splitlines()
        self.assertEqual(choices[1], "- Order received to posters ready")

    def test_engagement_pair_holds_later_material_fixed(self):
        options = prepare.fixture("dispatch-options-2.md")
        for version in (1, 2):
            case = f"dispatch-engagement-{version}"
            self.assertTrue(brief(case).endswith(prepare.fixture(f"dispatch-scene-{version}.md") + "\n" + options))
        self.assertNotEqual(brief("dispatch-engagement-1"), brief("dispatch-engagement-2"))

    def test_service_control_changes_only_ready_sentences(self):
        baseline, control = brief("service-note-1"), brief("service-note-2")
        repeated = (
            "All 4 translations are already ready in both trials. "
            "The service starts immediately with the requests that are already ready."
        )
        self.assertEqual(baseline.replace(repeated, "The service starts immediately."), control)

    @unittest.skipUnless(shutil.which("quarto") or shutil.which("pandoc"), "Quarto/Pandoc unavailable")
    def test_rendered_list_structure(self):
        command = ["pandoc"] if shutil.which("pandoc") else ["quarto", "pandoc"]

        def blocks(name):
            result = subprocess.run(
                command + ["--from=markdown", "--to=json"], input=prepare.fixture(name),
                capture_output=True, text=True, check=True,
            )
            return json.loads(result.stdout)["blocks"]

        def lists(body):
            return [b for b in body if b["t"] in {"BulletList", "OrderedList"}]

        self.assertIn("BulletList", [b["t"] for b in blocks("dispatch-scene-1.md")])
        self.assertNotIn("BulletList", [b["t"] for b in blocks("dispatch-scene-2.md")])
        loose, clean = blocks("dispatch-options-1.md"), blocks("dispatch-options-2.md")

        self.assertEqual([b["t"] for b in lists(loose)], ["BulletList", "OrderedList", "OrderedList"])
        self.assertEqual([b["t"] for b in lists(clean)], ["BulletList", "OrderedList", "BulletList"])
        self.assertEqual(len(lists(loose)[0]["c"]), 2)
        self.assertIn("bench-test", json.dumps(lists(loose)[0]["c"][1]))
        self.assertNotIn("bench-test", json.dumps(lists(clean)[0]))
        self.assertIn("bench-test", json.dumps(clean[0]))


if __name__ == "__main__":
    unittest.main()
