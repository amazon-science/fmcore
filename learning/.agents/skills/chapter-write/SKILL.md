---
name: chapter-write
description: Manual invocation only. Write a Quarto chapter from its TEXTBOOK-PLAN.md.
disable-model-invocation: true
---

# Write a textbook chapter

Run this stage when the user explicitly requests `chapter-write`. The usual input is a completed `<Topic>/<Chapter>/TEXTBOOK-PLAN.md` (or the specific versioned plan the user names) and optionally a specific section or passage. Deliver the editable Quarto chapter or the requested revision. A later chapter stage starts only when explicitly selected.

## Required skills

Read [writing-rules](../writing-rules/SKILL.md) as the prose standard for this assignment. Apply [source-integrity](../source-integrity/SKILL.md) to evidence, [quarto-conventions](../quarto-conventions/SKILL.md) to file structure and markup, and [visualization-rules](../visualization-rules/SKILL.md) to figures. Reuse complete unchanged instructions and source material already in context. Preserve existing exercise markup and semantic colors when revising a passage. Chapter-wide coloring and adding interactive exercises belong to their respective chapter stages.

## Inputs

Read the supplied `TEXTBOOK-PLAN.md`. Use the learning question, audience, running example, section order, source readings, and figure catalog. Older plans may call the learning question “User Query” or list a source folder without exact passages. Resolve those sources from the original URLs and verify the passages before relying on them. Use the requested section or passage as the scope when provided.

**The plan tells you WHERE to look. The sources tell you WHAT to write.** Verify attributed claims, wording, numbers, and equations against the original work. Use a worker's report to locate evidence. Distinguish a source's result from your assumptions and calculations for a teaching example.

## Step 0. Use the research handoff

### Recover the research run when available

Use the run explicitly supplied by the user or recorded in the current chapter handoff. Otherwise look under `.deep-factual-search/*/workers.md` for the exact `Chapter plan: <repo-relative plan path>` entry, using the actual filename, including a version suffix if supplied. Use the matching run after checking its angle assignments and parent session. If several runs match and the conversation does not identify the intended one, use the plan's original-source locators; clarify which run to resume only if that matters for an unresolved question. A fresh clone or older plan can be used without local run state.

### Check the evidence for each section

1. Identify the reader's question, the passages needed to answer it, and the prerequisites. Use the plan's reading list, including its source versions and figure locators. Recover missing originals through their public source identifiers. Inspect background, assumptions, units, qualifications, and the evidence behind the actual claim. Reuse complete unchanged material you have already read. For new sources, personally read the usable originals in full following the project’s 800-line default and recover clipped ranges.
2. If the evidence leaves a gap, follow [deep factual search’s follow-up procedure](../deep-factual-search/SKILL.md#follow-up-questions-about-the-same-research). Resume the same research worker for its assigned angle and ask the precise question. Check the returned file and lines yourself. For a genuinely new angle or a plan with no prior research assignment, use the shared assignment procedure if further research is necessary. If a prior assignment is known but its run is missing, try to recover its original worker from the parent session as the shared follow-up procedure specifies. When starting a new run, record the plan path in its `workers.md` using the same `Chapter plan:` entry. For an existing worker that cannot resume, follow the shared fallback and its disclosure. Retrieve PDFs through `transcribe` with the configured backend.
3. Record newly verified sources and usable locators in the section reading list and Source Processing Log when the plan needs an update. Keep a concise record of the original passages used for the section. Qualify or omit unsupported claims; identify material that remains blocked. Verify the section's citations and figure attribution before proceeding.

## Select the running example

Before drafting a new full chapter, assign one dedicated worker the [running-example prompt](prompts/running-example.md). Give it the exact plan path, learner background and goals, shared notation, and about one page of context per planned section. For each section include its topic, prerequisites, reader task, key mechanism or calculation, source constraints, and what the next section assumes. The worker may read the plan and cited material directly. Supply the plan’s proposed example as a candidate. Send **choose a case** when the choice is open. The worker returns 10 developed alternatives. Send **develop the fixed case** when the user has specified the case. If delegation is unavailable, report the limitation before drafting and ask how the user wants to proceed.

The main writer tests the finalists against the hardest section and the chapter in reading order. Select one case whose setting is familiar across countries and whose variables can demonstrate every main concept. Before drafting or reusing a planned figure, reconcile the selected case against the **entire plan**: hook, section questions and readings, example counts and units, notation, figures and captions, contrasts, pauses, closing and exercise handoff. Keep useful sources even if a planned example changes. Verify the arithmetic from the stated inputs. Update affected plan entries together, including the Source Image Catalog; label unverified or missing items. If the hardest section still needs another setting, flag it and resolve the choice before that section. Record the accepted case, stable assumptions and variations in the plan so a resumed writer can reuse them. Summarize the choice and its hardest tradeoff in chat. Keep the full candidate comparison local. On a resumed draft or a scoped revision, reuse the accepted case. If the user has explicitly fixed the case, honor it and use the worker to develop its section mapping or resolve a specific weakness rather than choosing a replacement.

For example, a plan built around waiting times may assign a histogram of minutes to its opening. If the selected case instead counts damaged items in a delivery, relabeling that histogram would misrepresent its data. Replace or redesign the opening figure, define the counted unit and denominator, and check that the later interval, comparison, and retrieval question use the same observations. The old source can still support the statistical method even if its figure no longer teaches the opening case. If the user fixed the waiting-time case, instead adapt its variables across the sections and keep its original units.

Keep the same situation throughout. For a meaningful contrast, change a parameter, perspective, or condition inside it first. When a genuinely different case is needed to show transfer, explain why, state what relationship stays the same, and return to the running example afterward.

## Step 1. Set up the files and opening

Use `<Topic>/<Chapter>.qmd` as the index and its sibling `<Chapter>/` directory for `TEXTBOOK-PLAN.md`, numbered `_NN-name.qmd` sections, and `images/`. Give each section file one labeled `##` heading. Put its collapsible source callout immediately after that heading. Put each quoted `{{< include >}}` on its own line in the index, in teaching order. On revision, use the existing index, labels, and include paths. Limit changes to the requested passage and genuine dependencies.

Open with a case the intended reader can understand. Supply the decision or puzzle, observations, inputs, and constraint. Work through enough of it for the reader to predict or explain a result. Use the verified opening figure from the catalog, or make one from the example using verified material. Store the asset under the chapter’s `images/` and use a path relative to the index. Use `fletcher-diagram` for new diagrams and Python for data plots. Identify the quantities, axes, or connected parts the reader will encounter; the caption should explain how the figure answers the opening question and credit the source when borrowed.

For a figure that requires creation or substantial revision, delegate the figure assignment using the [figure-worker brief](../visualization-rules/SKILL.md#briefing-a-figure-worker). Keep the final decision on its accuracy, timing, and teaching purpose with the writer.

Place the technical figure in or immediately after the hook, before the overview. Read only through its caption: can the reader explain the figure using what has been taught so far? If essential evidence or an appropriate figure is missing, use Step 0 to resolve that specific gap. Identify any part that remains blocked and continue with supported material.

Build the overview from that opening result. Aim for 500–900 words across 4–7 paragraphs in a full introduction. Identify the questions the chapter will answer and why they follow in that order. Include the plan's learning objectives, concept map, and notation table where specified. When designing these for a new plan, use a map for relationships that benefit from a visual overview and a notation table for symbols reused across sections. A notation entry gives the symbol, definition, domain or valid values, and an example; define it in the text where first needed.

## Step 2. Draft one section at a time

Use the teaching order and reader questions in the plan. Write from verified passages and preserve source conditions. Choose from the running example, derivation, second worked case, source figure, misconception callout, or “Think Hard” question according to what this section must teach. State what a later case changes and why the result follows. Keep source evidence distinguishable from invented example inputs and arithmetic. Where an essential assumption or calculation is missing, resolve it before relying on its result.

Give the first worked case enough detail for the learner to reproduce it. Label the purpose of a group of steps when that purpose is easily missed. At a difficult transition, pause before the reveal and ask for one prediction, choice, or reason. Give the learner the information needed to answer. Then show the answer, the step that establishes it, and why a plausible competing answer would differ. Use another representation of the same case if it helps resolve the initial misconception. A feeling of surprise alone does not verify an explanation.

When a later concept uses this result, briefly recall the needed quantity or assumption at the point of use. The exercise stage can ask the reader to perform an already demonstrated step independently. For example, first show how to find the total number of observations in the running case. Later vary the counts and ask the reader to supply the denominator before revealing the worked answer. For independent application, give a later case where choosing the method is itself the task. Mark a suitable point in the existing section plan or handoff for the exercises stage. For a definition with no procedural goal, a recognition or explanation check can suffice. Keep all explanations needed for the first encounter available. Work through the chapter in its own reading order; scheduling reviews on later days is outside this stage.

For a full main section use at least 1,500 words of explanatory prose, normally 1,500–2,000. This includes a full introduction and closing unless the user supplied a different budget. Count prose separately from source tables, code, and references. Expand an underdeveloped section with a missing worked step, a boundary case, or a meaningful consequence. Honor the specified scope of a passage-level revision without expanding it to the full-section target.

## Step 3. Test and repair the section before moving on

- Test each section by answering its planned reader question from the text available at that point. Check the first use of terms, inputs to each calculation, the scope of stated results, and the connections between adjacent sentences. Use the chapter's existing reader-state checks or verifier if it has them. Run deterministic checks for questions with exact answers, numbers, symbols, and links.
- Record a specific failure before repairing a passage. Name the question the reader cannot answer, quote the relevant words, and identify the missing information, unclear reference, or interruption. Revise that passage and its necessary neighbors within the requested scope.
- Compare the proposed repair with the last accepted draft using the same checks. Keep it when it resolves the failure, preserves supported claims and the answers to already passing reader questions, and stays within scope. Read the changed sequence and check its dependent passages. If it introduces another problem, revise the candidate again or retain the last accepted draft. Stop when the checks pass or a specific missing input prevents progress.

Before handoff, dispatch a read-only worker with the shared [comprehension-reader prompt](../writing-rules/prompts/comprehension-reader.md) for the draft or requested excerpt. Use a fresh conversation without inherited answers. Give the intended prior knowledge, the learner-visible text in include order only through the point being tested, the figure if already visible, and the actual question. Use the prompt’s dispatch template for one specific question. Copy the reader assignment and the numbered, learner-visible packet into the worker’s clean context. Keep the parent-only examples and evaluation rubric out. Use the safe-input procedure even for older chapters with exercises. Keep the expected answer, plan, later explanations, and audit notes with the main writer. For several checkpoints, send successive prefixes in order or use separate fresh readers. Ask for an answer, the words or calculation that support it, and the first unavailable premise, if any.

Compare the response with the intended answer and original sources. Distinguish a draft failure from a reader’s arithmetic error. Repair the smallest passage that supplies the missing distinction. Retest failed questions and their dependencies; use a fresh reader if an earlier reader has since seen the answer. If independent reading is unavailable, run the local checks and disclose the missing independent test. The detailed wording audit belongs to the explicitly selected editing stage.

## Step 4. Close and render

In `_99-closing.qmd`, return to the opening question and state what the reader can now explain, calculate, or decide. Use the planned takeaways, completed concept map, retrieval questions with answers, common mistakes, and verified further readings. Preserve section-local explanations of essential prerequisites. If the plan calls for a substantial refresher, put it in `_98-math-background.qmd` and reference it where the reader first needs it.

From the repository root render the actual chapter index with `quarto render "<Topic>/<Chapter>.qmd"` in the project environment. Check diagnostics as well as the exit status, since the project permits code-cell errors in a render. Inspect the opening figure and caption, include order, source links, equations and symbol definitions, cross-references, and any existing code or interactive exercise blocks affected by the change. Confirm that a scoped revision preserves unrelated passages, labels, and markup. Fix issues within scope and repeat the affected checks. If rendering or inspection is unavailable, report what remains unverified.

Before delivery, read the chapter in include order from the learner's perspective. Explain how the running example and the reader's task change from each section to the next. Resolve contradictions in numbers, prerequisites, figure labels, or terminology. After a repair, check its neighboring paragraphs and the later section that uses its result. In a scoped revision, check the affected reading sequence. A clean vocabulary scan alone cannot pass this check.

In chat, give the index or excerpt path, the reader questions checked, material evidence gaps, and render outcome. Distinguish an issue that was fixed from one the author still needs to decide. End the writing stage here unless the user explicitly requested another stage.
