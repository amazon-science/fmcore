---
name: writing-rules
description: Opt-in rules for clear technical and teaching prose. Apply to an explicitly requested passage or from a selected writing, editing, or exercise workflow. Covers worked explanations, reader comprehension, vocabulary, emphasis, numbers, and citations.
disable-model-invocation: true
---

# Writing rules

Read this guide when the user explicitly selects it or an explicitly selected workflow assigns prose work under these rules. Apply it to the assigned text, including headings, examples, exercises, captions, and tables. Ordinary chat uses the communication rules in the project instructions. A writer uses these tests to draft; an editor uses them to identify specific passages that need repair. The chapter plan supplies the audience, learning goals, and scope.

## Engaging writing

Start from a question the intended reader has the background to ask. Give the information needed to predict an outcome, make a choice, or notice a discrepancy. Work the example far enough to deliver an answer. Introduce the formal name when having a name helps the reader use the result. A reader who already knows the mechanism may need only a short reminder.

For example, a bag contains 3 red balls and 2 blue balls. The reader draws a red ball and keeps it. Ask for the chance that the next ball is red. Show what changed: 2 red balls remain among 4, so the probability has fallen from 3/5 to 2/4. Returning the first ball would restore both original counts. The example gives the reader a reason to distinguish sampling with and without replacement.

Carry an example forward when the next concept lets the reader do something new with it. Add a contrasting case when it exposes an assumption or shows how the idea transfers. An unexpected result can stand on its own. Cut enthusiasm announcements, praise for the reader, and promises that a later section will be interesting. Keep an honest question, an instructive surprise, or a short direct address when it advances the explanation.

## Basic style and information flow

Give each paragraph a job the reader can name. Start a sentence from a familiar quantity or problem and connect it to the next piece of information. Keep the subject close to its verb. Name the actor when different actors could perform the action. Use the same technical term for the same concept; preserve established distinctions and meaningful repetition.

If “this” could refer to the operation, its input, or its result, name the referent. If a chain of nouns hides the relation between them, express that relation with a verb or a preposition. For example, “the clipped gradient updates the weights” identifies which gradient is used. A long condition can stay with its consequence when separating them would obscure their dependence.

## Mathematical and narrative prose

When explaining a mechanism or derivation, make the objects, operations, and conditions literal. This applies even in a paragraph with no equations. In a narrative passage, a familiar situation can supply motivation and a concrete choice. Keep the vocabulary accessible to the intended reader without removing mathematical detail. Natural contractions and direct address are appropriate where they read well.

Use an analogy only when you can state what corresponds to what and where the correspondence ends. Return to the real mechanism before drawing a conclusion. If the analogy implies a false operation or takes longer to teach than the concept, use a worked example instead.

## Emphasis and stress

Choose the lightest treatment that serves the reader. Keep existing semantic color, labels, and markup intact during prose-only revisions; the editing stage owns the chapter-wide color pass.

| Treatment | When it adds information |
|---|---|
| Italic term | Identify a term as it is defined; define it in the surrounding sentence. |
| Plain-language restatement | Translate a formal result into an observable consequence or a decision. |
| Short emphatic sentence | Land a specific result after a derivation. |
| Bold phrase | Help a reader find a consequential distinction on a later visit. |
| Summary sentence | State what a worked example now allows the reader to conclude. |
| Exact quotation | Preserve a source's wording when the wording itself matters; explain and attribute it. |
| Callout | Put a likely misconception, a prediction, or an optional explanation where it will be useful. |

Frequency alone does not determine emphasis. Repeated bold, identical callouts, or a restatement that only repeats the preceding sentence can conceal the result the reader needs.

## Recognizable AI phrasing

Inspect a suspicious phrase in its sentence before changing it. Apply the project's prohibition on em dashes in authored textbook prose. Preserve verbatim quotations, identifiers, code, and mathematical operators. Use these tests for word choices and sentence patterns:

| Symptom | Question and repair |
|---|---|
| “Research suggests” or “it has been shown” | Who established what, and under what conditions? Identify and cite the work. Qualify or omit a claim you cannot support. |
| “Highlighting the importance of…” at the end of a result | What inference does the tail add? Supply the actual comparison or reasoning, or end the sentence at the result. |
| Hype, decorative metaphors, stock openers, padded lists | What would the learner lose if you deleted the phrase? Name the specific mechanism, benefit, or limitation when one exists. |
| Unexplained hedges or certainty | Identify the missing measurement, uncertainty, assumption, or boundary. Keep qualifications that change the truth of the claim. |
| Abstract nouns, repeated sentence shapes, vague pronouns | Name the actor and action. Check several consecutive paragraphs for the same opener or closer. Revise where the repeated form conceals a different relation. |
| Word substitution just for variety | Check whether the substitution changes the technical meaning. A technical “attention mechanism” and the mathematical “domain of a function” have precise uses. Keep them. |

A passive sentence may keep the relevant quantity in view. A repeated term may protect a distinction. Contractions, punctuation counts, adjective lists, and similar signals cannot establish authorship. Judge the repair by clarity and technical accuracy.

## Equations, claims, and numbers

State the condition before the result that depends on it. Introduce a displayed equation as part of a sentence and punctuate it accordingly. At the point of use, give each new symbol a meaning and, when relevant, its domain, units, indexing convention, or denominator. Show the step the reader would otherwise have to guess. Interpret the result in the running example. Keep notation stable across sections.

Distinguish a measurement the source reports, a value assumed for teaching, and a result you calculate. For a calculated result, show the inputs, their sources when applicable, and the operation. Give the reference group, baseline, period, and uncertainty where they affect interpretation. Use the project's scientific-number conventions and retain consequential precision. For example, a change from 20% to 25% is 5 percentage points or a 25% increase relative to the initial rate. State which comparison answers the question.

## Forecasting counts and transitions

When the reader must track a set of cases or steps, give its size if known and distinguish the items clearly. Use a short list for parallel cases and a numbered sequence when order matters. Keep a linked calculation intact in prose when a list would hide the dependence. At a transition, identify the result that carries forward, the next question, and why it follows. Supply only the part missing from the adjacent prose or heading.

## Pedagogical coherence

Read each passage in the order the learner encounters it. A definition hidden in a later section cannot explain an earlier calculation. An unfamiliar term can be previewed when the reader can follow the passage without knowing its full definition. Several new terms, a long sentence, or several clauses are prompts to check whether the learner can still identify the action and its prerequisites. Keep a clear connected explanation. Repair a genuinely missing step before splitting paragraphs or adding signposts.

For a difficult section, make a reverse outline: describe what each paragraph actually lets the reader understand or do. Check the opening words of successive sentences for unexplained changes of subject. Compare a paragraph's start and finish to see whether it answers its own question. If 2 paragraphs can trade places, decide whether they are independent examples or whether a dependency has gone unstated. Useful topic labels such as “Notation” can remain short. The roadmap, actual order, figures, and closing should agree.

## Inline citations and checks before delivery

Place a linked citation beside the first meaningful use of a named work in each section and at later claims where attribution would otherwise be unclear. Preserve exact quotations and credit borrowed examples, figures, and explanatory framings. A source callout helps the reader locate the readings; the prose still identifies which result each work supports. Use the source's evidence within its stated scope. See [source-integrity](../source-integrity/SKILL.md).

Check factual matters directly: recalculate quantities, check names and units, resolve links and labels, and compare quotations against the original passage. For a prose judgment, identify the exact passage, the question the reader cannot answer, and what a repair should enable. A count or search hit can locate a candidate. Keep the original if the suggested repair changes meaning, discards a necessary condition, or makes the explanation harder to follow. Apply these checks to captions, table labels, and exercise feedback as well as paragraphs.
