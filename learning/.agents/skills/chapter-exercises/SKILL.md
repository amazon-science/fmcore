---
name: chapter-exercises
description: Manual invocation only. Add and validate interactive exercises in a written chapter.
disable-model-invocation: true
---

# Chapter exercises

Run this stage when the user explicitly invokes `chapter-exercises` on a chapter index or a specified part of a chapter. The main agent owns the operation, the independent checks and the final deliverable. A section author owns the assigned questions. A different, independent reader attempts their final forms. Carry the requested operation through verification in one invocation.

## Required skills

Apply [exercise syntax](../exercise-syntax/SKILL.md), [writing rules](../writing-rules/SKILL.md) and [Quarto conventions](../quarto-conventions/SKILL.md). Reuse complete unchanged guidance already in context.

Select the operation from the request. **Check** inspects existing questions, answers, teaching prerequisites and render behavior, reports findings, and leaves the files untouched. **Add** creates missing exercises in the requested scope and preserves valid existing ones. **Regenerate** replaces exercises only when the user explicitly requests replacement. Count existing valid exercises toward the budget. For a check-only request, inspect the requested sections and their current rendered controls, using an isolated render if needed. Report prerequisites, answers, and defects, then stop before any add or replacement step. Retain the local-answer and feedback mechanisms in all authoring modes.

## STEP 0: Read Index & Catalog Sections

Read the index and its included sections in teaching order, the relevant section objectives and planned practice from `TEXTBOOK-PLAN.md` when available, and any named passage or budget in the request. Inventory existing questions, worked solutions, reflection prompts, figures and closing retrieval. Record the current chapter revision and protected material before assigning edits. Report the operation, chapter and section scope in chat.

Choose the applicable [section budget and placement](exercise-design.md#per-section-budget). In add mode, count existing valid items before assigning missing ones. The standard budget for an introduction, 6 body sections and closing is 19–26 items overall. For a different chapter length or scoped request, use the applicable section budgets or a stated user override. Check-only work may inspect an existing closing or part-chapter item even though the closing receives no new questions.

## STEP 1: Process Sections (Parallel Subagents When Available)

Assign one [section author](prompts/section-author.md) per introduction or body section in scope. Run independent sections concurrently when workers are available, with one writer per file at a time. Each brief identifies the operation, file and section span, learner, objective, worked example and locator, misconception, source qualifications, protected material and exercise budget. Include the actual passage and figure or their accessible paths, and point to the applicable type in the [exercise design guide](exercise-design.md). The worker needs the section’s inputs, design rules and return format. Keep decisions about other sections, cold readers and final validation with the parent.

If section authors are unavailable, apply the same author assignment yourself one section at a time. You still need a separate clean learner to claim an independent check. For an update affecting an existing item, the updater can apply [Verify a final item](#verify-a-final-item) directly to the affected scope.

For a full or resumable run, save the author assignments and learner packets separately under `.cache/chapter-exercises/<run-id>/`. Use [saved-brief delivery and recovery](../deep-factual-search/SKILL.md#save-and-deliver-the-assignment). Record the current revision, owner, resumable handle, permitted file, item, active brief and result. On restart inspect the actual files and returned work, retry undelivered briefs and resolve a changed baseline before accepting a patch. Confirm the old writer has stopped before authorizing another in the same file. An empty reply leaves an assignment pending. A replacement learner receives only its verified unanswered packet.

Inspect each author’s actual file or review return. For a new or disputed item, identify what the learner must infer from the changed condition, the supporting demonstration, the proposed key and the fact that rules out its nearest alternative. Keep the key and design notes in the parent’s records. For a comparison section, try removing the compared names. If the entire set remains answerable without using the documented distinction the section promises, record the missing objective and arrange an in-scope repair. Report the per-section inventory in chat. Preserve unrelated text, source headers, figures, code and existing valid exercises when applying authorized repairs.

## STEP 2: Skip the Closing Section

Leave closing retrieval questions to the writer and editor. Check their dependencies when a changed exercise or passage affects them. Report an out-of-scope issue in chat.

## Verify a final item

Use this procedure for each final graded item in scope, including one made doubtful by a later update to its premises. Identify the final stem locator, exact chapter and rendered revision, and which preceding passage, quantities, figure or other delivered asset its answer depends on.

1. **Prepare the actual unanswered packet.** Render or locate the matching render. Open the item with answers reset and reveals closed. Follow the [shared comprehension-reader procedure](../writing-rules/prompts/comprehension-reader.md#dispatch-one-question) to capture the genuine prerequisites, ordered learner-visible prefix, readable figures or learner-accessible descriptions, exact stem and displayed choices. Inspect the packet that will actually be sent against the unanswered view. Exclude keys, feedback, author rationale, later solutions, raw HTML/QMD and data attributes. Check that the reader’s conversation and available packet contain no inherited answer. A fresh browser can still expose an answer in its source or in the image description.
2. **Obtain an independent solve.** Send only the reader assignment and safe packet to a different, clean learner. Ask for the answer in displayed words, the supported steps, the closest alternative and any allowed counterexample. The same learner may take successive checkpoints in teaching order while solutions remain withheld. If the answer was exposed, use a fresh reader after correcting the packet. If the chapter itself gave away the answer, report where it occurred, preserve the learner’s observation and repair it within the authorized scope. State which items remain unverified if independence or essential input cannot be established.
3. **Adjudicate the reasoning.** Reproduce the inference from the final visible wording. Compare it with the key and verify consequential facts and limiting conditions against the original evidence. Check whether the packet omitted an available premise, the reader made a calculation error, or the chapter or test question omitted a condition. A valid counterexample reopens a purportedly unique answer even when the reader selected the keyed choice. For a sufficiency claim, try a permitted case in which the proposed condition holds. For an ordering, check that only the keyed sequence satisfies the dependencies. For feedback, test what appears for the displayed correct choice and for plausible wrong choices. Name the displayed choice in fill-in feedback.
4. **Resolve and retest within the operation.** Check-only mode records the defect, its evidence and the smallest proposed correction. In an authorized editing operation, repair in scope and retest the actual final item. Give every concern an explicit outcome including justified retention, verified repair or unresolved. A repaired packet needs a new independent result; a materially changed item needs a new packet. A protected key or missing source can leave a question unresolved. Report that result even when its browser control works.
5. **Record what remains valid.** Keep the item locator, unanswered packet, checked source and render revision, relevant figure or other asset identity, reader’s independent return, source check, and parent decision. A substantive change to the premise, stem, options, key, feedback or a relied-on passage or asset reopens the item and its dependents. This also applies to late parent edits. A purely visual control change can retain a supported arithmetic solution while reopening the browser check. Record the justification when carrying a check forward. If the affected items cannot be identified reliably, extend verification through the affected section or chapter and report scope limits in chat.

## STEP 3: Final Validation Pass (MANDATORY)

After the final wording and render are ready, [independently verify each final graded item in scope](#verify-a-final-item). Inspect its markup against [exercise syntax](../exercise-syntax/SKILL.md) and the authored items against the [exercise design guide](exercise-design.md). Compare the complete section changes with the protected material and applicable operation. An out-of-scope item or failed independent assignment stays visible in the results.

On the final rendered page, inspect each question in its unanswered state. Try the displayed choices against the independently verified key, check correct and incorrect feedback, reveal and reset, and reload an answered item to test saved state. For an ordering exercise, try the correct and an incorrect sequence. Check that mathematical notation and controls remain usable at the tested widths. Recheck controls affected by a repair.

Report the exercise inventory and section coverage, independent answer results, final-version render and browser checks, and each outstanding defect or unverified item in chat. Claim completion only after each applicable requirement passes on the delivered version.

For the final full-chapter render, run the [shared chapter check](../quarto-website/SKILL.md#check-a-chapter) with `--stage exercises`. Inspect newly introduced words in stems, choices and revealed feedback in reading order, applying the [first-introduction checks](../chapter-edit/coloring.md#verify-each-introduction) to affected terms. The ordinary chapter must remain readable when the reader skips an exercise. In a scoped exercise operation, report preexisting issues outside scope separately.

## Quality checklist

Apply the checks below to the requested operation and scope, using the applicable budget. In check-only mode report all findings without editing.

**Exercise coverage**

- [ ] Introduction has 1-2 exercises, all placed at the END of the section (not in the middle)
- [ ] Each content section has 3-4 exercises
- [ ] Closing section has NO new exercises
- [ ] Standard full-chapter exercise count: 19–26 for 6 body sections, or the applicable budget for a different scope.

**Exercise quality**

- [ ] Every final graded item has an independent solution and checked feedback against the delivered version. Subsequent changes and their dependencies have been retested.
- [ ] Every MCQ tests conceptual understanding, not trivial recall
- [ ] Every MCQ has 4 plausible options (1 correct + 3 distractors reflecting misconceptions)
- [ ] Every MCQ has both `.feedback-correct` and `.feedback-incorrect` divs
- [ ] Every Prediction Prompt is placed BEFORE the result it predicts
- [ ] Every Ordering exercise has 4-6 steps (not more)
- [ ] Every Fill-in exercise blanks the conceptually important step (not routine algebra)
- [ ] All feedback connects back to the section's specific concepts

**Placement**

- [ ] Exercises are distributed across subsections (not clustered at the end)
- [ ] Roughly one exercise every 400-500 words
- [ ] MCQs appear after concept explanations
- [ ] Prediction Prompts appear before surprising results
- [ ] Ordering exercises appear after process/algorithm descriptions
- [ ] Fill-in exercises appear after worked examples

**Formatting**

- [ ] All exercises use the correct Quarto div syntax (`::: {.exercise-TYPE ...}` ... `:::`)
- [ ] Outer exercise `:::` delimiters are separated from adjacent content by a blank line, and the file ends with one newline
- [ ] The `correct` attribute uses capital letters matching list order (A, B, C, D)
- [ ] Options use Quarto bullet list syntax (`- text`), NOT HTML, NOT standalone paragraphs, NOT lettered paragraphs
- [ ] Options are on consecutive lines with NO blank lines between them
- [ ] Options do NOT have letter prefixes (`A)`, `B)`, `A.`, `B.`) — labels are auto-assigned
- [ ] Each fill-in exercise has exactly 1 blank using `{LETTER|A: text|B: text|C: text}` without bold or italics
- [ ] Fill-in blanks do NOT share a numbered list item with LaTeX that contains braces (e.g., `$x^{10}$`)
- [ ] Ordering `correct` attribute is a comma-separated letter sequence (e.g., `"C,A,D,B"`)

**Preservation**

- [ ] Existing valid exercises were preserved in add mode; replacement occurred only in explicitly authorized regenerate mode
- [ ] Each exercise has the prerequisites it tests; where independence is a goal, check the demonstrated step, the learner’s attempt, and the answer with feedback.
- [ ] Existing self-explanation and faded-example prompts were preserved or converted in place with their instructional content intact.
- [ ] All "Common Misconception" callout-warning blocks are preserved
- [ ] All "Think Hard" callout-note blocks are preserved
- [ ] All other chapter content is unchanged


## TODO: Optional OpenRouter feedback

Future feature for a learner's short free-text explanation. On explicit request for feedback, send the question, worked answer, rubric, and learner response using the reader's own OpenRouter browser key. Consider `openrouter/free` and ask the judge to identify the first unsupported step. Keep an offline worked answer available. This is a deferred design note; the current exercise workflow uses its existing local question types and feedback.
