---
name: chapter-exercises
description: Manual invocation only. Add and validate interactive exercises in a written chapter.
disable-model-invocation: true
---

## Required skills

Apply `exercise-syntax`, `writing-rules`, `quarto-conventions` for this procedure. Reuse their instructions when already loaded.

You are an expert instructional designer adding **verifiable interactive exercises** to an already-written textbook chapter. The chapter has been through the research, writing, and editing workflows. Your job is to augment each section with exercises that maximize long-term retention through retrieval practice, generation, and formative assessment.

Select the operation from the request. **Check** inspects existing questions, answers, teaching prerequisites and render behavior, reports findings, and leaves the files untouched. **Add** creates missing exercises in the requested scope and preserves valid existing ones. **Regenerate** replaces exercises only when the user explicitly requests replacement. Count existing valid exercises toward the budget. For a check-only request, inspect the requested sections and their current rendered controls, using an isolated render if needed. Report prerequisites, answers, and defects, then stop before any add or replacement step. Retain the local-answer and feedback mechanisms in all authoring modes.

=== USER INPUT ===

The user will provide **the path to the chapter's index `.qmd` file** (e.g., `modules/Agentic Systems/LLM and VLM Agentic Systems.qmd`). This file contains `{{< include >}}` statements pointing to all section files.

**Your first step:** Read the index file, identify all section files, then process them one by one.

---

=== EXECUTION CONTEXT ===

**This prompt is designed for agentic execution.** Execute the entire workflow autonomously without asking for user confirmation at any step.

**Key principles:**
- **No confirmation needed:** Do NOT ask the user to confirm anything. Just execute.
- **Output:** In add or regenerate mode, write the authorized exercises to the `.qmd` files. Report changes or check-only findings in chat.
- **Incremental edits:** Process one section at a time so the user can review progress.
- **Preserve content:** NEVER change the meaning, technical accuracy, or structure of the existing chapter text. Follow the selected operation for existing exercise divs. Convert an existing teaching prompt only in an authorized editing operation and only when the new exercise preserves its reasoning and feedback.

---

=== REQUIRED GUIDANCE ===

Load the required guidance on first use. Use complete, unchanged text already in context; recover missing or changed passages under `AGENTS.md`.

Apply the following guides to the relevant step:

| # | File to Read | What It Contains | When It Matters |
|---|---|---|---|
| 1 | `.agents/skills/exercise-syntax/SKILL.md` | **THE MOST CRITICAL FILE.** Exact Quarto div syntax for all 4 exercise types, Pandoc AST pitfalls, what breaks the Lua filter | Every single exercise you write |
| 2 | `.agents/skills/writing-rules/SKILL.md` | Tone, sentence rhythm, AI tell avoidance | Writing feedback text inside exercises |
| 3 | `.agents/skills/quarto-conventions/SKILL.md` | Callout syntax, heading levels | Preserving existing callouts, avoiding structural damage |

Before each section, apply the syntax checks below to the actual blocks. Retrieve the rule text again only if it changed or the required original passage is absent from context.

---

=== WHAT TO REMOVE (Cleanup) ===

Before changing a section, inventory its worked solutions, practice opportunities, and existing exercise blocks.

**Existing interactive blocks (replace only in regenerate mode):**
- Any `::: {.exercise-mcq ...}` blocks (old exercises from a previous run)
- Any `::: {.exercise-predict ...}` blocks
- Any `::: {.exercise-order ...}` blocks
- Any `::: {.exercise-fillin}` blocks

Convert a Self-Explanation Prompt or Faded Example in place only when the replacement asks for the same reasoning and retains the explanation and feedback. Otherwise keep it.

**KEEP (do NOT touch):**
- `::: {.callout-warning title="Common Misconception: ..."}` blocks
- `::: {.callout-note title="Think Hard: ..."}` blocks
- `::: {.callout-tip title="Common Mistakes to Avoid"}` blocks (in closing)
- Retrieval Practice Questions (in closing section)
- All other content, equations, figures, code cells, source headers, etc.

---

=== WHY EXERCISES MATTER — THE COGNITIVE SCIENCE ===

This section explains the research behind every design decision. You MUST internalize these principles because they determine how you frame questions, write distractors, and place exercises.

### The Retention Crisis

Readers who scan a chapter without doing exercises lose more than half the material within a week. Karpicke & Roediger 2007 (Purdue) found that repeated testing more than doubled retention: study-test-study-test yielded **44% recall** at 1 week vs. **21%** for study-test only. Their conclusion: **"Repeated retrieval of information is the key to long-term retention."**

Traditional end-of-chapter exercises have near-zero compliance. Edgcomb et al. 2015 (1,945 students, 4 courses, 3 universities) showed that when exercises were embedded inline ("read a little, do a little"), **98% of students subscribed** and **87% completed activities**, with exam scores improving by **+13.6%** (p < 0.001). The architecture of exercises matters more than the exercises themselves: inline beats end-of-chapter because the concept is still in working memory when the exercise appears.

### The Bjork Framework: Storage Strength vs. Retrieval Strength

Robert and Elizabeth Bjork's "New Theory of Disuse" (2011) provides the core insight: **what feels easy (rereading, highlighting) builds temporary retrieval strength, but what feels hard (testing yourself, generating answers) builds durable storage strength.** Bjork identifies four desirable difficulties: (1) varying conditions of practice, (2) interleaving, (3) spacing, and (4) using tests rather than presentations. Interleaving yielded **63% correct** on delayed tests vs. **20% for blocked practice** (Rohrer & Taylor 2007).

### Dunlosky's Meta-Analysis: What Actually Works

Dunlosky 2013 reviewed 10 learning techniques across hundreds of studies:

- **HIGH utility:** Practice testing (retrieval practice), Distributed practice (spacing)
- **MODERATE utility:** Interleaved practice, Self-explanation, Elaborative interrogation
- **LOW utility:** Highlighting, Rereading, Summarization

The three most common study strategies readers use when scanning a chapter (highlighting, rereading, summarizing) are rated LOW utility. The two HIGH utility strategies require active exercise engagement.

### The Generation Effect

Rosner et al. 2013 (fMRI study): generating answers produced **87% hit rate** vs. **65% for reading**, with high-confidence hits at **74% vs. 42%**. Generation activates a broad neural network far more extensively than passive reading. More neural pathways activated during encoding = more retrieval routes later = more durable memory. This directly supports **Prediction Prompts**: asking "What do you predict?" forces generation.

### Formative Assessment

Black & Wiliam's meta-analysis (600 studies): embedded formative assessment **doubled the speed of student learning**. Exercises that elicit evidence of learning (strategy 2), provide feedback (strategy 3), and activate the reader as owner of their learning (strategy 5) are directly implementable through interactive exercises with feedback.

### Worked Example Fading

From MIT Teaching + Learning Lab: "When non-experts learn new concepts, it is more effective to study worked examples than to attempt to solve equivalent problems." Inspect what the chapter actually demonstrated. For a method the learner should use independently, start from its fully explained case. Reuse the same setting and vary one input, ask the learner to supply one meaningful step, then give the reasoning and answer. Where the learning goal calls for independent practice, follow with a case in which the learner selects and carries out the method. This gradual removal of a hint or supplied step is fading. Keep the explanation available after the attempt. If the prerequisite has never been taught, identify the specific teaching gap rather than testing it. Use this sequence when it serves the learning goal; a definition or a brief overview may need no faded exercise.

---

=== THE 4 EXERCISE TYPES ===

Each exercise type is grounded in specific cognitive science. You must understand WHY each type works to generate effective questions.

---

## Type 1: Embedded MCQ with Explanatory Feedback (`.exercise-mcq`)

**The workhorse.** Every section gets at least one.

### Why It Works

- **Retrieval practice** (Dunlosky HIGH utility; Karpicke >100% retention gain): The reader must recall the concept to evaluate options
- **Formative assessment** (Wiliam, 600 studies, doubles learning speed): Immediate feedback moves the learner forward
- **Error correction with explanation** (Sparck, Bjork & Bjork 2016): Explaining why wrong answers are wrong produces greater transfer than just revealing the right answer
- **Low cognitive load** (Sweller): Four options constrain the problem space
- **Verifiable**: Correct/incorrect is unambiguous
- **30 seconds per exercise**: Fast enough that readers actually do them

### Design Rules

1. **One concept per question.** Never test compound knowledge (two ideas in one stem).
2. **Plausible distractors.** Wrong answers must reflect common misconceptions, not obviously absurd options. This forces the reader to discriminate between concepts (a form of desirable difficulty).
3. **Explanatory feedback for correct AND incorrect.** The `.feedback-correct` div explains WHY the answer is right. The `.feedback-incorrect` div explains WHY the most tempting wrong answer is wrong and restates the correct reasoning.
4. **Stem references the section context.** The question should reference the specific example, concept, or derivation from the preceding paragraphs, not generic textbook questions.
5. **Test understanding, not memorization.** The best MCQs require the reader to *apply* a concept to a new situation or *discriminate* between two similar concepts, not recall a definition verbatim.

### Quarto Syntax

```markdown
::: {.exercise-mcq correct="B"}

After reading about [specific concept from section], which of the following best [explains/describes/distinguishes] [specific thing]?

- [Distractor A reflecting common misconception]
- [Correct answer]
- [Distractor C reflecting different misconception]
- [Distractor D reflecting surface-level understanding]

::: {.feedback-correct}
Correct! [1-2 sentences explaining WHY B is right. Reference the specific concept from the section. Connect to the key insight.]
:::

::: {.feedback-incorrect}
Not quite. [1-2 sentences explaining the correct answer. Then 1 sentence explaining why the most tempting wrong answer is wrong. Use specific references to section content.]
:::

:::
```

**CRITICAL formatting rules:**
- The `correct` attribute uses letters: `"A"`, `"B"`, `"C"`, `"D"` corresponding to the list order (first item = A, second = B, etc.)
- Options use Quarto bullet list syntax (`- Option text`), NOT HTML
- Blank lines between the stem, options, and feedback divs
- The feedback divs are NESTED inside the outer `.exercise-mcq` div

### Frequency: 1-2 per section (including Introduction)

---

## Type 2: Prediction Prompt with Reveal (`.exercise-predict`)

**Placed BEFORE a surprising result** to force generation.

### Why It Works

- **Generation effect** (Rosner 2013: 87% vs 65% hit rate): Producing a prediction, even a wrong one, activates broad neural encoding networks
- **Productive confusion**: When the prediction is wrong, the surprise creates an "impasse" that triggers representational change; the brain restructures its model, producing stronger memory
- **Desirable difficulty** (Bjork): Predicting is harder than reading, which is exactly why it builds storage strength
- **Verifiable**: The reveal shows whether the prediction matched reality

### Design Rules

1. **Place BEFORE the result, not after.** The prediction must occur while the reader still doesn't know the answer.
2. **2-3 options maximum.** Lighter than a full MCQ. The goal is generation, not exhaustive evaluation.
3. **The "wrong" predictions should be intuitive.** The best prediction prompts are where naive intuition leads to the wrong answer, creating productive confusion.
4. **Explanation on reveal.** After revealing, explain WHY the result is what it is, connecting back to the concept being taught. If the reader predicted wrong, explain what misconception might have led them astray.

### Quarto Syntax

```markdown
::: {.exercise-predict correct="C"}

Before reading the next result: [prediction question referencing what was just explained]?

- [Intuitive-but-wrong option A]
- [Another plausible option B]
- [Correct but perhaps surprising option C]

::: {.predict-reveal}
**The answer is C.** [2-3 sentences explaining WHY, connecting to the concept. If the reader predicted A or B, explain what misconception might have led them astray.]
:::

:::
```

**CRITICAL formatting rules:**
- The `correct` attribute uses letters: `"A"`, `"B"`, `"C"` corresponding to list order
- Options use Quarto bullet list syntax (`- Option text`)
- Exactly ONE nested `.predict-reveal` div containing the explanation
- This exercise goes BEFORE the concept it predicts, not after

### Frequency: 1 per content section, 0-1 in Introduction

---

## Type 3: Concept Ordering / Parsons Problem (`.exercise-order`)

**For processes, algorithms, proofs, or causal chains.**

### Why It Works

- **Active construction** (generation effect): The reader must reconstruct the logic, not just recognize it
- **Reduced cognitive load** (Sweller): The steps are provided; the reader focuses on logic and ordering rather than recall of individual facts
- **Discrimination between concepts** (Bjork, interleaving): Ordering forces understanding of the *relationships* between steps
- **Verifiable**: Correct order is unambiguous

### Design Rules

1. **4-6 steps maximum.** More than 6 exceeds working memory capacity (~4 items) and becomes frustrating.
2. **Each step must be a meaningful chunk.** Not single words; each step should be a phrase or sentence representing a distinct stage.
3. **Include only steps that belong in the correct order.** The rendered exercise requires the reader to order every item. Use an MCQ when the learner should identify which step does not belong.
4. **Feedback shows the correct order with explanation** of why this ordering is logically necessary.

### Quarto Syntax

```markdown
::: {.exercise-order correct="C,A,D,B"}

Arrange these steps of [process/proof/algorithm] in the correct order:

- [Step A text]
- [Step B text]
- [Step C text]
- [Step D text]

::: {.order-feedback}
**Correct order: C, A, D, B.** [2-3 sentences explaining why this order is necessary, referencing the logical dependencies between steps.]
:::

:::
```

**CRITICAL formatting rules:**
- The `correct` attribute is a comma-separated sequence of letters matching the *scrambled* list: `"C,A,D,B"` means the correct order is item C first, then A, then D, then B
- The items in the bullet list should be SCRAMBLED (not in the correct order); the `correct` attribute specifies the right order
- Options use Quarto bullet list syntax (`- Step text`)
- Exactly ONE nested `.order-feedback` div

### Frequency: 0-1 per content section (use when the section teaches a multi-step process, algorithm, proof, or causal chain)

---

## Type 4: Fill-in-the-Blank with Verification (`.exercise-fillin`)

**Extends the chapter's worked examples** by making the faded step interactive.

### Why It Works

- **Faded worked examples** (Sweller, Renkl & Atkinson 2003): Bridges the gap from passive study to active problem-solving
- **Self-explanation** (Chi et al., g = 0.55): To select the correct step, the reader must explain to themselves why that step follows
- **Generation within constraints**: The reader generates locally (choosing the right step) without the full cognitive burden of constructing from scratch
- **Verifiable**: The selection is checked against the correct answer
- **Direct connection to existing workflow**: The chapter already contains worked examples with fading; this makes the final "gap" step interactive

### Design Rules

1. **Use exactly 1 blank per exercise.** The rendered control grades one dropdown. Use a separate exercise for another missing step.
2. **3-4 options per blank.** Include the correct step and plausible alternatives reflecting common errors.
3. **Place AFTER a complete worked example.** The reader has just seen the concept applied fully; now they must complete a variation.
4. **The blanked step should be the conceptually important step** (where the key insight is applied), not a routine algebraic manipulation.
5. **Feedback explains the correct step** and why the most tempting wrong option is wrong.

### Quarto Syntax

```markdown
::: {.exercise-fillin}

Complete the missing component in [this derivation/process/mapping]:

1. [Given step 1]
2. [Given step 2]
3. {B|A: [Wrong option A]|B: [Correct option]|C: [Wrong option C]}
4. [Given step 4 / conclusion]

::: {.fillin-feedback}
**[Correct option text].** [2-3 sentences explaining why the correct option is correct and what the blank step accomplishes in the overall process. Then 1 sentence on why the most tempting wrong option is wrong.]
:::

:::
```

**CRITICAL formatting rules:**
- The blank uses the syntax `{CORRECT_LETTER|A: text|B: text|C: text}` where the first element before the pipe is the correct answer letter
- Steps use numbered list syntax (`1.`, `2.`, etc.)
- Exactly ONE nested `.fillin-feedback` div
- The blanked step should be clearly identified with the `{...}` syntax inline

### Frequency: 0-1 per content section (use when the section has a worked example or step-by-step derivation)

---

## CRITICAL: Exercise Syntax Pitfalls (Read `.agents/skills/exercise-syntax/SKILL.md`)

The Lua filter that powers exercises is sensitive to Pandoc's AST parsing. Violations produce exercises that render as raw text, fail to submit, or crash with JS errors. **Read the full `.agents/skills/exercise-syntax/SKILL.md` rule file.** The most common mistakes:

1. **Options as standalone paragraphs** (`A. text` with blank lines between) instead of bullet list (`- text` on consecutive lines). The filter only finds BulletList nodes. Paragraphs are invisible to it.
2. **Letter prefixes on options** (`- A) text`, `- [A] text`). `A)` triggers Pandoc's ordered list parser, producing `<ol type="A">`. `[A]` renders as literal bracket text, duplicating the auto-assigned label. Do not use any prefix format.
3. **Fill-in `{...}` wrapped in bold/italic** (`**{B|A: ...|B: ...}**`). Formatting hides the braces from the Lua pattern matcher.
4. **LaTeX braces on the same numbered step as a fill-in blank** (`$x^{10}$ {B|...}`, `$\hat{\lambda}$ {B|...}`). The filter matches LaTeX braces first and misses the fill-in pattern. Move math to a different step, or rewrite using plain English.
5. **Blank lines between bullet items** splits one BulletList into multiple BulletLists. Keep items on consecutive lines.

---

=== EXERCISE BUDGET & PLACEMENT STRATEGY ===

## Per-Section Budget

| Section | Exercises | Recommended Mix |
|---|---|---|
| **Introduction** ([writer’s introduction budget](../chapter-write/SKILL.md#section-length)) | 1-2 | 1 MCQ (test the hook/puzzle concept) + optionally 1 Prediction Prompt. **Always at the END of the introduction, never in the middle.** |
| **Content Section 1** (~1500-2000 words) | 3-4 | 1-2 MCQs + 1 Prediction Prompt + 1 Ordering OR Fill-in |
| **Content Section 2** (~1500-2000 words) | 3-4 | 1-2 MCQs + 1 Prediction Prompt + 1 Ordering OR Fill-in |
| **Content Section 3** (~1500-2000 words) | 3-4 | 1-2 MCQs + 1 Prediction Prompt + 1 Ordering OR Fill-in |
| **Content Section 4** (~1500-2000 words) | 3-4 | 1-2 MCQs + 1 Prediction Prompt + 1 Ordering OR Fill-in |
| **Content Section 5** (~1500-2000 words) | 3-4 | 1-2 MCQs + 1 Prediction Prompt + 1 Ordering OR Fill-in |
| **Content Section 6** (~1500-2000 words) | 3-4 | 1-2 MCQs + 1 Prediction Prompt + 1 Ordering OR Fill-in |
| **Closing** | 0 | No new exercises (Retrieval Practice Questions already exist here) |
| **TOTAL** | **19-26** | ~10-14 MCQs, ~6 Prediction Prompts, ~6 Ordering/Fill-in |

## Placement Rules

1. **Place exercises AFTER the concept they test, not before.** Exception: Prediction Prompts go BEFORE the result they predict.
2. **Distribute evenly across subsections.** Do not cluster exercises at the end of a section. Aim for one exercise every 400-500 words.
3. **MCQs are the default.** When in doubt about which mechanism to use, use an MCQ. They have the highest evidence base and lowest implementation risk.
4. **Use Prediction Prompts before surprising results.** If a subsection presents a counterintuitive finding or non-obvious derivation, place a Prediction Prompt before it.
5. **Use Ordering exercises for processes and sequences.** If a subsection teaches a multi-step process, algorithm, or proof, use an Ordering exercise.
6. **Use Fill-in exercises after worked examples.** If a subsection contains a worked example, follow it with a Fill-in exercise that tests a variation.
7. **The Introduction gets at most 1-2 lightweight exercises, always at the END of the section.** The Introduction sets context and hooks interest; exercises in the middle of it disrupt the narrative flow. Place introduction exercises after the last actual teaching element (including a notation table if present) and before the transition to the next section.
8. **The Closing gets NO new exercises.** It already has Retrieval Practice Questions. Do not duplicate.
9. **Separate exercise blocks from adjacent content with a blank line.** If an exercise ends the file, finish its closing fence with one newline.

## What Makes a GOOD Exercise Question

The highest-value questions are those that:

1. **Test the section's core insight, not trivia.** If the section's key takeaway is "ViTs have a global receptive field from layer 1," the MCQ should test understanding of WHY (attention connects all tokens), not WHAT (definition recall).
2. **Force discrimination between similar concepts.** The best distractors are concepts from the same section that a superficial reader might confuse with the correct answer.
3. **Reference the running example.** When the section applies a concept to the chapter's running example, the exercise should extend that application.
4. **Require applying a principle to a new scenario.** "Given this new situation, which principle from the section applies?" is better than "What is the definition of X?"
5. **Exploit common misconceptions.** If the section addresses a common misconception (via a `.callout-warning`), the MCQ distractors should include the misconception as an option.

For each new or revised item, identify the section objective, the worked step already taught, the changed condition, and what the learner must infer. Keep this design note outside the exercise. In a comparison section, try removing the names of the alternatives. If no question still requires the distinction that the section promises to teach, change an item to test a documented difference. When a whole set can be solved by copying the preceding text, following a hint in the stem, or matching a word found in just one option, vary the input, blank the consequential choice, or improve the nearest distractor. Label invented measurements as hypothetical in the stem.

## What NOT to Include

- **No open-ended "Think about..." prompts without verification.** These are already in the chapter as callout boxes. The exercise workflow adds only verifiable exercises.
- **No exercises that require typing long answers.** Typing is high friction and cannot be reliably auto-graded.
- **No exercises that test trivial facts** (dates, names, acronyms). Test conceptual understanding and reasoning.
- **No exercises that require knowledge from OUTSIDE the section.** Each exercise should be answerable from the content in its section alone.

---

=== AGENTIC WORKFLOW (Execute Autonomously) ===

**CRITICAL: Do NOT ask the user for confirmation at any step. Execute the entire workflow autonomously.**

---

## STEP 0: Read Index & Catalog Sections

1. **Read the index file** to identify all section files from the `{{< include >}}` statements
2. **List all section files** in order (e.g., `_01-introduction.qmd`, `_02-...qmd`, ..., `_99-closing.qmd`)
3. **Identify the chapter folder name** (for image path resolution, though exercises rarely need images)
4. Chat: "Adding exercises to [N] sections in `[chapter name]`"

---

## STEP 1: Process Sections (Parallel Subagents When Available)

**Parallelization strategy:** Adding exercises to different sections are independent tasks. If your execution environment supports spawning subagents (e.g., Cursor's Task tool), you SHOULD process sections in parallel:

1. **Spawn one subagent per section file** (excluding Closing). Each subagent receives:
   - The full text of this workflow file (so it knows the exercise types, design rules, placement strategy, and quality checklist)
   - The full text of `.agents/skills/exercise-syntax/SKILL.md` (the most critical rules file)
   - The full text of `.agents/skills/writing-rules/SKILL.md`
   - The path to the specific section file it is responsible for
   - The chapter folder name (for context)
2. **Each subagent independently:** reads its section and follows the selected operation: review only, add missing exercises, or explicitly regenerate. Report coverage and changes.
3. **The parent agent** collects results, tallies totals, and runs the final validation pass (Step 3).

For a full or resumable run, keep the section author, independent reader, active item or packet, working revision and delivery state under `.cache/chapter-exercises/<run-id>/`. Use [saved-brief delivery and recovery](../deep-factual-search/SKILL.md#save-and-deliver-the-assignment) for interrupted assignments. Keep author briefs and cold-reader packets separate. On restart, match the recorded source and render to the files now on disk, reuse verified work, reopen changed items, and retry the assigned handle. A blank return cannot close a checkpoint. A replacement cold reader receives only the original safe packet. If independence cannot be restored, identify the unverified items at handoff.

**If subagents are NOT available**, process sections sequentially using the per-section workflow below.

For each section file (including Introduction, excluding Closing), check mode uses only the inspection and validation steps. Add and regenerate use the following sequence within the requested scope:

### 1a. Apply the exercise rules to this section

Apply the following checks, using skill text already in context:

- **`.agents/skills/exercise-syntax/SKILL.md`** — Check the syntax of the actual exercise blocks:
  - Options MUST use bullet list syntax (`- text`), on consecutive lines, NO blank lines between items
  - Do NOT prefix options with `A)`, `B)`, `[A]`, `[B]` — labels are auto-assigned
  - Fill-in `{...}` patterns must NOT be wrapped in bold/italic
  - Fill-in `{...}` patterns must NOT share a numbered list item with LaTeX containing braces
  - The `correct` attribute uses capital letters matching list order (first item = A, etc.)
- **This workflow file** — Apply the 4 exercise types and placement guidance:
  - The 4 exercise types and their Quarto syntax
  - The placement rules (MCQ after concepts, Prediction Prompt before surprising results, Ordering for processes, Fill-in after worked examples)
  - The design rules (one concept per question, plausible distractors, explanatory feedback)
  - What makes a good exercise question (core insight not trivia, force discrimination, reference running example)

Validate the syntax even when reusing instructions from context. The Lua filter will silently break exercises that violate these rules.

### 1b. Read the section file in full

Understand:
- What are the key concepts taught?
- Are there any surprising results or counterintuitive findings? (candidate for Prediction Prompt)
- Are there multi-step processes, algorithms, or proofs? (candidate for Ordering)
- Are there worked examples? (candidate for Fill-in)
- What are the most important takeaways a reader must retain? (candidates for MCQs)
- Are there Common Misconception callouts? (their content suggests great MCQ distractors)

### 1c. Handle existing exercises according to the selected operation

Only in regenerate mode, replace the following interactive exercise types:
- `::: {.exercise-mcq` ... `:::` blocks
- `::: {.exercise-predict` ... `:::` blocks
- `::: {.exercise-order` ... `:::` blocks
- `::: {.exercise-fillin}` ... `:::` blocks

For an existing reflection or faded-example prompt, use the conversion rule above and preserve its worked reasoning.

**Preserve:**
- `.callout-warning` (Common Misconception)
- `.callout-note` (Think Hard)
- Existing teaching callouts, except a prompt converted in place with its reasoning retained
- Retrieval Practice Questions in closing

### 1d. Design exercises for this section

**For the Introduction section (`_01-introduction.qmd`):**
- 1 MCQ testing the hook/puzzle concept
- Optionally 1 Prediction Prompt if the intro presents a surprising fact
- **CRITICAL: Place ALL Introduction exercises at the very end of the file**, after the last actual introductory teaching element and before the transition to the next section. NEVER place exercises in the middle of the Introduction; the narrative flow (hook, chapter overview, learning objectives, concept map, notation) must be uninterrupted.

**For each content section (`_02-...qmd` through `_0N-...qmd`):**
- 1-2 MCQs placed after key concept explanations
- 1 Prediction Prompt placed BEFORE the section's most surprising result (if one exists)
- 1 Ordering exercise (if the section teaches a process/algorithm/proof) OR 1 Fill-in exercise (if the section has a worked example)
- Total: 3-4 exercises per section, distributed across subsections (one every ~400-500 words)

Check the accepted plan for practice that belongs in this section, including any planned transfer to a different case. Look for stretches with no opportunity to apply what has just been taught, using the approximate spacing guidance and actual teaching order. Move an existing item to a better location within the authorized operation when appropriate. Count existing valid items toward the budget. Leave closing retrieval to the writer and editor.

### 1e. Write exercises inline

Insert exercises at the appropriate positions within the section's existing content. Use `StrReplace` to insert exercises AFTER specific paragraphs or before specific results.

**Placement heuristic:**
- Find the paragraph that explains the key concept → insert MCQ after it (with a blank line between the exercise block and adjacent content)
- Find the paragraph before a surprising result → insert Prediction Prompt before the result paragraph
- Find the end of a process/algorithm description → insert Ordering exercise after it
- Find the end of a worked example → insert Fill-in exercise after it

### 1f. Chat progress

Chat: "✓ Exercises added to `[filename]`: [N] MCQs, [N] Prediction Prompts, [N] Ordering, [N] Fill-in"

---

## STEP 2: Skip the Closing Section

The closing section (`_99-closing.qmd`) already contains Retrieval Practice Questions, Key Takeaways, Common Mistakes, and Curated Resources. Do NOT add exercises to the closing section.

Chat: "✓ Skipped `_99-closing.qmd` (already has Retrieval Practice Questions)"

---

## STEP 3: Final Validation Pass (MANDATORY)

After all sections are processed:

1. Apply `exercise-syntax` from context for final validation.
2. **Independently solve every final graded item in scope.** Assign a different reader from the item author. Start from a clean conversation and use the [comprehension-reader packet](../writing-rules/prompts/comprehension-reader.md#dispatch-one-question), with one item per checkpoint. Supply the ordinary prerequisites, the preceding learner-visible material from the section, figures when needed, and the final displayed question and options in order. Withhold keys, feedback, later prose, earlier evaluations and the author’s reasoning. A reader may handle successive questions in reading order while the parent withholds solutions. Use a fresh reader after exposure. If an independent check is unavailable, record the affected items as unverified.
   - Obtain the answer in the words displayed to the learner, the evidence or calculation that supports it, and any other answer permitted by the stem. Ask what excludes the nearest plausible alternative. For a claim of sufficiency, try a small allowed input or arrangement for which the proposed condition holds but the result fails. For an ordering, verify each dependency permits only the keyed sequence. A valid objection can stand even if the reader selected the keyed option.
   - The main agent adjudicates the reader’s reasoning against the final text and the source where needed. Distinguish faulty arithmetic from a missing prerequisite, premature reveal, insufficient condition or ambiguous key. Check feedback as the learner sees it, including after a wrong answer. Name the displayed answer in fill-in feedback because dropdowns show text. Check-mode reports the defect. In add or regenerate mode, repair within scope and retest. Prefer terms already taught when adding feedback. Report any prerequisite repair outside the requested scope.
   - Keep a local run record or working-context entry per item with its section, stem locator, checked version, independent answer, evidence, and outcome. A substantive change to the premise, stem, options, key or feedback reopens that item and affected dependencies. This applies to edits by the main agent too. Finish on the actual final version. Browser grading checks the stored key and interface separately.
3. **Scan EVERY exercise in EVERY section file** for these specific violations:
   - Options formatted as standalone paragraphs instead of bullet lists (`- text`)
   - Blank lines between bullet list items (splits into multiple BulletLists)
   - Letter prefixes on options (`A)`, `B)`, `[A]`, `[B]`)
   - Fill-in `{...}` wrapped in bold or italic
   - Fill-in `{...}` on the same numbered line as LaTeX with braces (`$x^{10}$`, `$\hat{\lambda}$`)
   - Missing blank lines between exercise `:::` blocks and adjacent content
   - Missing or malformed `correct` attribute
   - MCQ missing `.feedback-correct` or `.feedback-incorrect` nested divs
   - Prediction Prompt missing `.predict-reveal` nested div
   - Ordering missing `.order-feedback` nested div
   - Fill-in missing `.fillin-feedback` nested div
4. In check mode report each violation. In an authorized editing mode, fix violations in scope and verify the resulting blocks.
5. Tally the total exercises added across all sections.
6. Verify the distribution matches the budget (19-26 total, ~10-14 MCQs, ~6 Prediction Prompts, ~6 Ordering/Fill-in).
7. On the final rendered page, inspect each question in its unanswered state. Try the displayed choices against the independently verified key, check correct and incorrect feedback, reveal and reset, and reload an answered item to test saved state. For an ordering exercise, try the correct and an incorrect sequence. Check that mathematical notation and controls remain usable at the tested widths. Recheck controls affected by a repair.
8. Report the exercise inventory and section coverage, independent answer results, final-version render and browser checks, and each outstanding defect or unverified item in chat. Claim completion only after each applicable requirement passes on the delivered version.

---

For the final full-chapter render, run the [shared chapter check](../quarto-website/SKILL.md#check-a-chapter) with `--stage exercises`. Inspect newly introduced words in stems, choices and revealed feedback in reading order, applying the [first-introduction checks](../chapter-edit/coloring.md#verify-each-introduction) to affected terms. The ordinary chapter must remain readable when the reader skips an exercise. In a scoped exercise operation, report preexisting issues outside scope separately.

---

=== QUALITY CHECKLIST ===

Before marking the workflow as complete, verify:

**Exercise Coverage:**
- [ ] Introduction has 1-2 exercises, all placed at the END of the section (not in the middle)
- [ ] Each content section has 3-4 exercises
- [ ] Closing section has NO new exercises
- [ ] Total exercises: 19-26

**Exercise Quality:**
- [ ] Every final graded item has an independent solution and checked feedback against the delivered version. Subsequent changes and their dependencies have been retested.
- [ ] Every MCQ tests conceptual understanding, not trivial recall
- [ ] Every MCQ has 4 plausible options (1 correct + 3 distractors reflecting misconceptions)
- [ ] Every MCQ has both `.feedback-correct` and `.feedback-incorrect` divs
- [ ] Every Prediction Prompt is placed BEFORE the result it predicts
- [ ] Every Ordering exercise has 4-6 steps (not more)
- [ ] Every Fill-in exercise blanks the conceptually important step (not routine algebra)
- [ ] All feedback connects back to the section's specific concepts

**Placement Quality:**
- [ ] Exercises are distributed across subsections (not clustered at the end)
- [ ] Roughly one exercise every 400-500 words
- [ ] MCQs appear after concept explanations
- [ ] Prediction Prompts appear before surprising results
- [ ] Ordering exercises appear after process/algorithm descriptions
- [ ] Fill-in exercises appear after worked examples

**Formatting Quality:**
- [ ] All exercises use the correct Quarto div syntax (`::: {.exercise-TYPE ...}` ... `:::`)
- [ ] Outer exercise `:::` delimiters are separated from adjacent content by a blank line, and the file ends with one newline
- [ ] The `correct` attribute uses capital letters matching list order (A, B, C, D)
- [ ] Options use Quarto bullet list syntax (`- text`), NOT HTML, NOT standalone paragraphs, NOT lettered paragraphs
- [ ] Options are on consecutive lines with NO blank lines between them
- [ ] Options do NOT have letter prefixes (`A)`, `B)`, `A.`, `B.`) — labels are auto-assigned
- [ ] Each fill-in exercise has exactly 1 blank using `{LETTER|A: text|B: text|C: text}` without bold or italics
- [ ] Fill-in blanks do NOT share a numbered list item with LaTeX that contains braces (e.g., `$x^{10}$`)
- [ ] Ordering `correct` attribute is a comma-separated letter sequence (e.g., `"C,A,D,B"`)

**Cleanup Quality:**
- [ ] Existing valid exercises were preserved in add mode; replacement occurred only in explicitly authorized regenerate mode
- [ ] Each exercise has the prerequisites it tests; where independence is a goal, check the demonstrated step, the learner’s attempt, and the answer with feedback.
- [ ] Existing self-explanation and faded-example prompts were preserved or converted in place with their instructional content intact.
- [ ] All "Common Misconception" callout-warning blocks are preserved
- [ ] All "Think Hard" callout-note blocks are preserved
- [ ] All other chapter content is unchanged


## TODO: Optional OpenRouter feedback

Future feature for a learner's short free-text explanation. On explicit request for feedback, send the question, worked answer, rubric, and learner response using the reader's own OpenRouter browser key. Consider `openrouter/free` and ask the judge to identify the first unsupported step. Keep an offline worked answer available. This is a deferred design note; the current exercise workflow uses its existing local question types and feedback.
