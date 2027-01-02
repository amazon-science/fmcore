"""Check the test material. These checks do not score a worker's response."""

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import prepare


def brief(case):
    return prepare.packet(case, prepare.SKILLS)["assignment.md"].decode()


class DeliveredPassageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.room = Path(temp.name)
        self.passage = self.room / "visible.md"
        self.output = self.room / "packets"

    def run_cli(self, *options):
        return subprocess.run([sys.executable, "-B", prepare.__file__, self.output, *options],
                              cwd=self.room, capture_output=True, text=True)

    def test_exact_visible_bytes_and_prior_in_every_packet(self):
        raw = "Álvaro measures 4 μs.\r\n\r\nWhich wait is longer?".encode()
        self.passage.write_bytes(raw)
        prior = "  You know fractions.\nYou use µs. "
        result = self.run_cli("--delivered-passage", self.passage, "--prior", prior)
        self.assertEqual(result.returncode, 0, result.stderr)
        intro = (prior + " Read the passage below through its final exercise. Answer that exercise "
                 "in your own words and show your calculation. Identify the first piece of information "
                 "you needed but could not get from the passage, if any.\n\n").encode()
        packet = intro + raw
        manifest = json.loads((self.output / "manifest.json").read_bytes())
        self.assertEqual(manifest["published_passage_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(manifest["cases"], {"delivered-passage": {"assignment.md": hashlib.sha256(packet).hexdigest()}})
        self.assertEqual(manifest["repeats"], 5)
        for i in range(1, 6):
            room = self.output / "delivered-passage" / str(i)
            self.assertEqual([p.name for p in room.iterdir()], ["assignment.md"])
            self.assertEqual((room / "assignment.md").read_bytes(), packet)

    def test_input_errors_leave_no_packet(self):
        input_args = ["--delivered-passage", self.passage]
        self.passage.write_text("Question?")
        for options in (input_args, [*input_args, "--prior", " \t "], ["--prior", ""],
                        [*input_args, "--case", "design", "--prior", "You use fractions."],
                        ["--delivered-passage", self.room / "missing.md", "--prior", "You use fractions."]):
            with self.subTest(options=options):
                self.assertIn("error:", self.run_cli(*options).stderr)
                self.assertFalse(self.output.exists())
        for body in (b"", "\u00a0 \r\n".encode(), b"\xff"):
            with self.subTest(body=body):
                self.passage.write_bytes(body)
                self.assertNotEqual(self.run_cli(*input_args, "--prior", "You use fractions.").returncode, 0)
                self.assertFalse(self.output.exists())

    def test_refuses_existing_output(self):
        self.passage.write_text("New prose.")
        self.output.mkdir()
        receipt = self.output / "manifest.json"
        receipt.write_bytes(b"prior evidence")
        self.assertNotEqual(self.run_cli("--delivered-passage", self.passage, "--prior", "Read.").returncode, 0)
        self.assertEqual(receipt.read_bytes(), b"prior evidence")

    def test_known_hidden_answer_markup(self):
        for marker in ('::: {.exercise-mcq correct = "B"}', '::: .feedback-correct', '::: {.feedback-incorrect}',
                       ':::: {.predict-reveal}', '::: fillin-feedback', '::: {.order-feedback}', '{B|A: red|B: plum}',
                       '::: {.callout-note title="Worked answer" collapse="true"}', '<!-- later feedback -->',
                       '<HTML lang="en">', '<details><summary>Work</summary>Answer</details>',
                       '<div class="order-feedback">', '<span hidden>', '<section style="display: none">'):
            with self.subTest(marker=marker):
                self.passage.write_text("What happens next?\n\n" + marker + "\n")
                result = self.run_cli("--delivered-passage", self.passage, "--prior", "You know fractions.")
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.output.exists())

    def test_visible_markup_and_worked_arithmetic_survive(self):
        text = ('A worked example gives 7/10. The variable correct=4 records 4 correct answers.\n'
                '::: {.callout-note collapse="false"}\nA visible <em>example</em>.\n:::\n'
                'The literal `<details>` tag appears in the following example.\n'
                '```html\n<details>\n```\nWhat changes with the new draw?\n\n')
        self.passage.write_bytes(text.encode())
        result = self.run_cli("--delivered-passage", self.passage, "--prior", "You read code.", "--repeats", "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.output / "delivered-passage/1/assignment.md").read_bytes().endswith(text.encode()))

    def test_default_cli_uses_standard_cases_and_assigned_files(self):
        result = self.run_cli("--repeats", "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = json.loads((self.output / "manifest.json").read_bytes())
        self.assertEqual(set(manifest), {"repeats", "cases"})
        cases = set(prepare.CASES) | set(prepare.LEARNER_CASES)
        self.assertEqual(set(manifest["cases"]), cases)
        for case in cases:
            expected = prepare.packet(case, prepare.SKILLS)
            self.assertEqual(manifest["cases"][case],
                             {name: hashlib.sha256(data).hexdigest() for name, data in expected.items()})
            for name, data in expected.items():
                self.assertEqual((self.output / case / "1" / name).read_bytes(), data)


class PacketTests(unittest.TestCase):
    def test_original_review_and_excerpt_reach_the_same_auditor(self):
        cases = [prepare.packet(f"audit-input-{i}", prepare.SKILLS) for i in (1, 2)]
        role = ".agents/skills/chapter-edit/prompts/comment-resolution.md"
        self.assertEqual([set(c) for c in cases], [{"assignment.md", role}] * 2)
        self.assertEqual(cases[0][role], cases[1][role])
        complete, excerpt = [c["assignment.md"].decode() for c in cases]
        self.assertEqual(complete.split("Complete original return")[0],
                         excerpt.split("The full original message")[0])
        self.assertIn("Verify the location against S2.", complete)
        self.assertNotIn("S2", excerpt)
        self.assertIn("Selected excerpt", excerpt)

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
