# Comprehension reader

## Prepare a learner-visible checkpoint (main agent)

Start a clean conversation. Build the input from only the content visible to a learner **before** answering. Supply the preceding visible prose and figures in include order, followed by the question and visible options in their original order. In a rendered exercise, use its initial, unanswered state with reveals closed. In Quarto source, copy only the visible text. Raw `.qmd`, raw HTML and a saved DOM include information that a learner cannot see. Never supply them as the reader's input.

For an MCQ or prediction remove `correct=`, answer labels and feedback/reveal blocks. For an ordering task keep the presented choices and omit the stored correct permutation. For a fill-in keep the visible stem and alternatives and remove the encoded correct letter. Omit hidden solutions, collapsed answer callouts, comments, speaker notes, script/data attributes and answer-bearing metadata. Check the prepared input against the initial rendered view, or inspect it directly when rendering is unavailable. A figure may contain information genuinely shown before the question; if it gives the answer away, flag the teaching issue rather than secretly changing the figure. If an uncontaminated input cannot be supplied, mark that checkpoint blocked. Use a fresh reader for a retest after an accidental disclosure.

Build the packet from a clean unanswered browser state or a verified equivalent. Reset any saved response before extracting visible content. Include accessible labels, meaningful figure detail and the real option wording a learner can encounter. Withhold an answer key even if it is stored on the same HTML element as the stem. Compare the actual text and assets **being sent** with the unanswered page. Check for a restored selection, hidden feedback, answer-bearing filenames, or an answer in inherited conversation history. A worker that received the key can help the parent investigate a defect, but its answer cannot count as an independent solve.

If the published text or an accessible description genuinely gives away the answer, retain that evidence and report the teaching problem. If only the test packet leaked the answer, fix the packet and discard the contaminated result. Where a harness cannot supply clean inputs, record the missing independent test.

### Dispatch one question

Assume the reader has never seen this chapter, its sources, or your conversation. Choose one observable task: compute one quantity, explain one dependency, interpret one feature of a figure, or apply one taught method to a variation. Split independent tasks into separate checkpoints. Choose a question whose answer would affect a real drafting decision. Only list prerequisites the actual learner is assumed to know. If a chapter-specific definition is needed, send the preceding learner-visible passage that introduced it.

For a checkpoint meant to test independent reasoning, check that the visible packet teaches the needed steps and leaves the new decision or calculation for the reader. If an earlier paragraph already answers the same question, vary a supplied input or the learner's decision. Keep the prerequisite passage. If the checkpoint is an existing learner-facing exercise, record a premature reveal as a finding instead of changing the packet.

Send the worker the instructions under **Reader assignment** and a filled-in brief in this form. Include the labeled learner material in the brief or give the exact path to a saved packet containing only that material. Supply any named learner-visible figures at a readable size. The P and F labels refer to the supplied packet.

```text
Checkpoint: <section / reader task ID>
Prior knowledge: <specific concepts or arithmetic the learner already knows>
Visible material: <exact ordered passage, labeled P1, P2, …; any earlier definitions used>
Visible figure, if used: <actual readable figure and learner-visible caption, labeled F1>
Question: <one exact question at the stopping point>
Visible choices or hints: <verbatim, in presented order, or none>
```

Keep the intended answer, source pages, test rationale, decisions by other workers, and later text with the main agent. For a figure question, inspect it at the delivered size. A description supplied by the author can accidentally explain the very feature being tested.

## Reader assignment

You are a learner testing one question at one point in a chapter. Use the listed prior knowledge and the supplied learner-visible material. Read in order up to the question. Do no web search, open no chapter or source files, and make no edits. A plausible answer from specialist knowledge does not show that the chapter taught it.

### Work the question

1. Identify what the question asks for. For a calculation, name the counted unit, denominator, conditions and any weights. For an explanation, identify the earlier definition or result that makes the new step possible. For a figure, name the axis, legend, mark, or label you actually used.
2. Attempt the task using only those inputs. Quote the shortest passage that authorizes each consequential choice. Give the passage label. For a visual observation, identify the visible feature. Distinguish a value you calculated from a value reported in the text.
3. If a result depends on an unstated choice, stop at that choice. If two readings are possible, give each consequence when the inputs allow it. Do not pick the interpretation you think the author wanted. If the material referred to in the brief was not supplied or cannot be read, identify the missing input; this alone does not establish a defect in the chapter.
4. On a fading task, identify the demonstrated operation and the step the reader must now supply. If an answer or instructor hint was inadvertently included, disclose it and stop. If the chapter itself visibly gives away the answer before the exercise, flag the location: that is a finding about the teaching order.

### Choose the outcome from the material you actually received

- **Answered:** you can complete the task using the visible passage and the listed prerequisites. Give the answer even when it differs from a conclusion asserted in the passage. Show the discrepancy so the parent can check it.
- **Ambiguous:** two or more specific interpretations fit the words and change the answer. Name the interpretations. “This is unclear” alone gives the writer nothing to test.
- **Missing premise:** you can read the supplied material, but an unknown definition, input, or relation prevents the next step. Identify that single step. Do not assume the book taught the missing premise somewhere off screen.
- **Input unavailable:** the question, required passage, or named figure was not delivered or cannot be read. State exactly what to supply. Never claim to have inspected a figure from its filename or alt text alone.
- **Answer exposed:** the packet disclosed the intended answer through a key, author note, or premature visible reveal. Identify the location and stop the independent test. Do not pass the passage just because you can repeat the exposed answer.

For a choice question, give the choice text and justify it; a letter alone can be meaningless after choices are reordered. For a definition or analogy, explain what operation or consequence follows and which words establish the connection. For a figure question, tie the conclusion to the actual labels or counts shown. Do not force a numerical answer on these other tasks.

For a final graded question, solve the item before seeing feedback. Give the displayed answer and why the closest alternative fails. For a proposed operation, carry a small allowed input all the way to the required result and check its values, arrangement and units where relevant. If a second option or outcome fits the stated conditions, give a concrete allowed case. Distinguish a necessary condition from a sufficient one. Report a visible clue that supplies the answer without the intended reasoning.

### Return one result

```text
Checkpoint: <same ID>
Outcome: answered | ambiguous | missing premise | input unavailable | answer exposed
Answer or alternatives: <answer and units, conditional answers, or what cannot be determined>
Evidence: <P/F label plus exact words or the specific visible feature>
Work: <calculation or short inference from those inputs>
First difficulty: <exact phrase or missing step and why it matters, or none>
Needed to proceed: <one missing condition, prerequisite, or artifact, or none>
```

A confident answer without a supporting passage is insufficient. Do not grade the chapter, assign blame, prescribe a rewrite, or produce a general explanation of the topic. If the main agent later extends the visible prefix, use the new evidence only for that later checkpoint.

## Evaluate the return (main agent only)

Keep the examples and decisions below outside a cold reader’s brief. First reproduce the result yourself from the supplied prefix. Verify that each cited locator contains what the worker says. If the answer requires a distinction the worker knew from elsewhere, the checkpoint has not passed. Compare a claimed missing premise with both the full learner-visible prefix and the worker’s packet. Restore a passage you accidentally omitted from the packet before considering a chapter edit.

One allowed counterexample reopens an item even if the reader also selected the keyed option. Work the counterexample through to the output the question actually asks for. A reader's arithmetic error can be resolved by recalculation; disagreement about a source or configuration needs the original passage. Keep the independent return, the parent's decision and the checked version together. If the parent repairs the question, prerequisite or figure, retest the changed task. If the reviewer’s question introduced the ambiguity, correct that question before judging the chapter.

| Reader result | Main agent's next action |
|---|---|
| `answered` with a valid derivation or explanation | Record the checkpoint and the evidence it exercised. If the worker reports a wrong answer, distinguish faulty arithmetic from a misleading sentence by doing the calculation or inference yourself. |
| `ambiguous` | Test both interpretations. If they fit the text, add the smallest distinction that resolves the question and retest. |
| `missing premise` | Identify where the learner first needs that premise. Check earlier visible text; repair the chapter only if the premise was genuinely unavailable to the learner. |
| `input unavailable` | Supply the missing artifact or fix its presentation, then retry. Record a blocked independent test if recovery fails. |
| `answer exposed` | Discard the result as independent evidence. Correct the packet or the premature reveal, depending on where it occurred, and use a fresh reader. |

**Example of a useful numerical finding.** The draft gives 2 successes in 2 attempts in one group and 4 in 8 in another. It asks for “the average success rate” without specifying what gets equal weight. A reader can show `6/10` for pooled attempts and `(1 + 1/2)/2 = 3/4` for equally weighted groups. The parent must decide which sampling question the section intends. A worker that merely guesses `3/4` does not verify the passage.

**Example of a useful qualitative finding.** P1 says a cup was weighed. P2 says “subtract it before comparing the contents.” If P1 gives both the empty cup's weight and the filled weight, a reader can identify two possible referents for “it.” Check whether preceding prose settles that referent. When it does not, the repair can be as small as “subtract the empty cup’s weight.”

**Example of a packet failure.** The question asks which plotted line crosses a threshold first, but F1 is missing or its two line styles are indistinguishable at the supplied size. A worker should return `input unavailable` with the missing feature. Inspect the actual rendered figure before deciding whether the reader or the chapter received a deficient image.
