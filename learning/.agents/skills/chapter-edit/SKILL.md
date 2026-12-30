---
name: chapter-edit
description: Manual invocation only. Edit a written chapter for clarity, teaching order, notation, and semantic coloring.
disable-model-invocation: true
---

# Edit a textbook chapter

Run only when the user explicitly requests `chapter-edit`. Use the supplied chapter index and its includes. A single invocation covers audit, decisions, repairs, coloring, and verification. Honor an explicitly narrower section or passage. Deliver verified edits and a summary in chat; the user should never have to read a worker report to learn what remains unresolved.

## 1. Read the chapter and assign reviewers

Read the index, chapter plan when available, and sections in include order. Reuse complete unchanged text already in context. Establish the audience, reader question for each section, running example and fixed inputs, earlier prerequisites, shared terms and notation, source callouts, figures, and any content that depends on later sections. Record any pre-existing working edits before assigning files; compare the work with the actual starting draft, including uncommitted content.

Use [writing-rules](../writing-rules/SKILL.md) for prose and citations, [source-integrity](../source-integrity/SKILL.md) for evidence, [quarto-conventions](../quarto-conventions/SKILL.md) for structure, [visualization-rules](../visualization-rules/SKILL.md) for figures, and [exercise-syntax](../exercise-syntax/SKILL.md) for exercise markup. Keep accepted results, conditions, units, quoted wording, equations, source headers, code, diagrams, links, IDs, and exercise answers protected. Workers may flag defects in these elements. A change to a technical claim or the chapter’s scope needs evidence and authority under the user’s request.

Assign each section and review family to a named owner for this run, including who checks the fading progression, numerical claims, and source evidence. Keep each worker’s resumable handle with its assignment. Give wording reviewers the section goal, relevant plan excerpt, notation, earlier result, adjacent prose, and exact protected material. Give comprehension readers only their learner context as described below. Use independent assignments in parallel as capacity permits. With a small section a single worker can do both reviews: run the learner check first, before revealing the plan, expected answer, or other findings. Keep both sets of results identifiable.

## 2. Audit before editing

All assignments in this phase are read-only. The main agent tracks the following coverage for every in-scope section. Return concrete findings, “checked, no finding,” or a named gap for each family. Report which families genuinely do not apply and why.

| Review | What to test |
|---|---|
| Wording and format | Use the [section-review prompt](prompts/section-review.md). Inspect banned phrases, the 12 word-level judgments, clear actors and referents, sentence boundaries, citations, concept headings, emphasis, captions, table text, and consistency of terminology. Preserve a justified repeated technical term. Use mechanical scans to locate candidates and inspect their actual uses. |
| Comprehension | Use the [comprehension-reader prompt](../writing-rules/prompts/comprehension-reader.md). Supply learner-visible text and figures in order only through each checkpoint. Choose a clean worker context for a cold read. Require an answer or calculation with its supporting words, or the first unavailable premise. Check the expectation and reveal, running-example continuity, analogy limits, forward references, transition logic, and whether a figure can be understood where it occurs. |
| Fading and evidence | For a procedural goal, identify where a complete example was taught, what the learner must choose or compute next, and where the worked feedback can be found. Preserve meaningful prediction and self-explanation pauses. If no interactive exercises exist yet, check that the prose prepares an achievable later task for `chapter-exercises`. Flag unsupported facts, changed denominators, symbol conflicts, or examples that depend on unstated conditions. |

Give every finding a stable ID for the run. Record section, heading and quoted passage, rule or reader task, actual failure, smallest proposed fix, and acceptance check. Distinguish a local wording issue from a factual question or a change in teaching order. Keep the decisions and coverage with the main agent; for work spanning compaction or sessions, retain them in ignored `.cache/` run files and link them from the handoff. An auditor can return zero findings.

## 3. Decide before assigning repairs

The main editor reconciles overlapping reports and decides **accept**, **narrow**, or **reject**, giving a reason or revised scope for each ID. An unclear result takes priority over a cosmetic edit. Test the finding against the intended reader, the shared rules, and the earlier and later passages. For a disputed fact, check the original passage. If the research run leaves a gap, resume the relevant research worker using the [deep factual search follow-up procedure](../deep-factual-search/SKILL.md#follow-up-questions-about-the-same-research); personally verify any evidence returned. A reviewer’s recommendation alone cannot establish a fact. If an essential original or author decision is unavailable, mark the issue unresolved and continue with independent repairs.

For example, accept a finding that a rate changes its denominator without explaining the sampling rule. Narrow an overlong proposed rewrite to the missing assumption and its calculation. Reject a suggestion to replace a repeated technical term with a synonym when both occurrences deliberately name the same quantity. Record the reason so a later pass can distinguish an intentional use from an overlooked finding.

## 4. Resume workers for approved repairs

Return each accepted or narrowed ID to the same section worker. Specify file ownership, authorized change, protected content, and the check it must pass. Give each file one writer at a time. Section workers can edit prose, transitions, and caption wording within scope. Keep moves within the original subsection and container. If the remedy would cross a heading, alter an answer, or change a claim, return it to the main editor for a separate decision. The main agent owns shared notation, cross-section dependencies, and the final color map.

If a worker cannot resume, recover its section assignment, audit, decisions, and current draft before delegating to a replacement. Record the reassignment. If the harness cannot delegate, disclose the limitation and distinguish main-agent audit and repair from independent review. On a retry, compare the current text with the approved change first; do not reapply a repair already present. If the starting text changed concurrently, reconcile the difference before proceeding. Preserve other authors’ edits.

## 5. Verify the chapter and finalize coloring

1. The main editor inspects the actual before/after passages or diff for each returned ID. Verify a mechanical change directly. For a reader failure, rerun the original question and the affected neighboring or dependent passage. For independent retesting use a fresh reader if the previous worker now knows the answer. Send a failed or incomplete repair back to its owner during this invocation. Stop retrying when a specific missing input or author decision prevents progress and identify it.
2. Read the revised chapter in include order. Check that each section delivers its planned result and that the next section can rely on it. Reconcile names, prior assumptions, notation, running-example values, sources, and transitions. Preserve valid local symbols; the main editor resolves verified cross-section notation gaps. Check that new emphasis, shorter sentences, or worked-example hints have not obscured the main inference or disclosed an exercise answer early.
3. Apply [semantic coloring](coloring.md) after prose, teaching and notation repairs are stable. Recheck affected introductions if a subsequent fix moves a definition. Respect the requested scope.
4. Render the chapter index through `quarto-website`. Inspect diagnostics, include order, anchors, source links, figures and captions, colored terms and equations, and affected exercises. Compare protected content with the starting draft. A successful render can still contain a code-cell error. When a visual or render check cannot be completed, identify it explicitly.
5. Finish only when every in-scope section and rule family is accounted for and every finding is **verified**, **rejected with reason**, or **unresolved with reason**. Link merged duplicate findings to the surviving ID. A worker’s “done” is a repair report; verification belongs to the main editor. Report the index, verified changes, important rejected suggestions, independent-reader and render results, and every unresolved item in chat.

For a later explicitly requested edit after exercises, check affected questions, answers, markup, and prerequisite passages first. Expand to a full prose pass when the user requests it or a documented change has chapter-wide effects. The editor does not automatically start another chapter stage.
