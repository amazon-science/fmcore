---
name: chapter-research
description: Manual invocation only. Research a learning question and produce a sourced TEXTBOOK-PLAN.md.
disable-model-invocation: true
---

# Chapter research

Run this stage when the user explicitly invokes `chapter-research`. The deliverable is `modules/<Module>/<Chapter>/TEXTBOOK-PLAN.md`. Establish the topic, prior knowledge, learning goals, target depth (graduate by default), and output directory from the request. Where an existing chapter or plan is named, use its layout. Record the learning question in neutral language suitable for publication. Keep the original prompt and personal context out of the chapter files.

## Gather and verify evidence

Use [deep factual search](../deep-factual-search/SKILL.md) as the first research stage. The agent running this chapter skill is the main research agent. Follow the shared procedure from choosing the scope through reading every worker inventory, deduplicating works, checking source quality, personally reading usable originals, and reconciling the reading receipts. Use its existing worker prompt, run directory, and follow-up procedure. If the user supplied a completed run for this question, review its coverage and continue it for gaps rather than dispatching the same assignments again.

Brief workers on the learner's questions and prerequisites. Look for original results, independent corroboration of major claims, derivations, useful teaching explanations, worked examples, counterexamples, and common misconceptions. Include relevant tutorials, course material, and the [curated blogs](../high-quality-blogs/SKILL.md). For a broad chapter, 30–40 candidate works across academic, tutorial, visual, and community sources is a starting target. Select sources by what they establish for the learning goals. Identify conflicting evidence, confirmed coverage, and missing evidence for an essential section.

In the run’s existing `workers.md`, add or reuse the line `Chapter plan: <repo-relative plan path>` alongside the worker assignments, using the actual plan filename. Give the user the run path at handoff. Keep session identifiers and worker handles in the ignored run. Use the shared run’s receipts for verification. When working on a chapter, proceed from the verified evidence to the plan below. If the user also requested a standalone factual answer, deliver it in chat using the deep factual search answer format.

## Choose figures for teaching

Inspect the figures belonging to the works selected for this run. When a figure matters, ask the worker responsible for that source to retrieve the original image or paper figure and its caption. The usual text-only fetch may omit images. Use [web-source-fetching](../web-source-fetching/SKILL.md) for extraction and PDF figure conversion and [visualization-rules](../visualization-rules/SKILL.md) for inspection. Verify that the asset opens as the intended image, is legible, and shows what the caption claims. Inspect a diagram's labels and a plot's axes before assigning it to a section.

Plan a scene image for the motivating example when it can show the person’s situation or decision. Separately identify the first technical figure and the concepts the overview must establish before it appears. For each selected figure record its original URL and figure number or label, local file, attribution, what the learner should notice, and where it belongs. When a published figure is unavailable or unsuitable, specify a Fletcher diagram or Python plot that can be created from verified material. Mark a proposed figure as planned until it exists.

## Write the chapter plan

Use [Quarto conventions](../quarto-conventions/SKILL.md) and build the plan incrementally in the chapter directory. Use the following headings so the writer and updater can find the material across runs:

1. **Learning question and audience.** State the question, prerequisites the reader has, learning objectives, depth, and output location. State which assumptions the research confirmed or corrected.
2. **Source Processing Log.** For each work, list its title, author, original URL or stable identifier, edition or version, publication and access dates where available, source type, repository-relative cached files, and contribution or limitation. Distinguish full, partial, and unavailable material. For public sources, include enough original-source information to recover the evidence in another checkout. Keep private session links and personal filesystem paths out of the tracked plan. State when a reading requires a separately supplied private source.
3. **Chapter Overview and Hook & Running Example Design.** Describe the person in a familiar situation, the choice they face, its consequence, what they have tried or know already, and why the learning question matters to that choice. Brief the scene illustration separately from the technical overview. Explain which assumption the reader may initially make, where it fails, and how to check the better explanation. Identify the inputs that can vary across sections while the situation stays familiar. Mark the case as fixed when the user specified it. Otherwise mark it as proposed. The writer tests that fixed case or compares open candidates against all section requirements. Order sections by what the learner needs to know. A research angle can supply several sections, and one section can use several angles.
4. **Section Plan.** Plan the introduction, 5–6 body sections and closing for a standard chapter, adjusting to an explicitly requested scope. Use the [chapter-write length guidance](../chapter-write/SKILL.md#step-2-draft-one-section-at-a-time) for every full main section, including the introduction and closing, unless the user supplies a different budget. The overview is part of the introduction. For each give the filename and Quarto label, the reader question, what the reader already knows, and what they should be able to explain or calculate afterward. For each major section say what new decision or inference the learner can make in the same situation. Outline the worked example, key equations and assumptions, planned visual, and dependence on earlier sections. List the precise readings the writer needs to teach it:

   | Source and version | Local file and lines | Section, page, figure, or equation in the original | What the writer needs from this passage |
   |---|---|---|---|
   | `<work>` | `<repo-relative file>:<lines>` | `<stable locator>` | `<definition, result, assumptions, or worked step>` |

5. **Source Image Catalog.** Map the verified images and planned visuals to their captions, original sources, and destination sections. Record the opening scene image and its source or generation status when applicable. Locate the first technical figure in the overview after its prerequisites.
6. **Closing and Cross-Cutting Concerns.** Plan key takeaways, the completed concept map, retrieval questions with answers, common mistakes, and verified further reading. Track each shared symbol's definition, domain, and example. Identify prerequisites to recap, misconceptions, and questions for “Think Hard” callouts. Assess whether `_98-math-background.qmd` is needed and identify which sections depend on it.

Before handoff, check that each learning goal has a section, every essential claim has a usable original passage, and each cited figure and reading locator resolves. Preserve unresolved gaps explicitly. The plan identifies where to look; the writer checks the originals for attributed claims, quotations, and numbers. Report the plan path, section outline, research run, and gaps in chat. Only begin `chapter-write` if the user explicitly requested that stage too.
