---
name: writing-rules
description: Opt-in rules for clear technical and teaching prose. Apply to an explicitly requested passage or from a selected writing, editing, or exercise workflow. Covers worked explanations, reader comprehension, vocabulary, emphasis, numbers, and citations.
disable-model-invocation: true
---

# Writing rules

Read this guide when the user explicitly selects it or an explicitly selected workflow assigns prose work under these rules. Apply it to the assigned text, including headings, examples, exercises, captions, and tables. Ordinary chat uses the communication rules in the project instructions. A writer uses these tests to draft; an editor uses them to identify specific passages that need repair. The chapter plan supplies the audience, learning goals, and scope.

**Never use contractions in authored textbook prose.** Write the full form in narrative, invented dialogue, headings, captions, tables, exercises, and feedback. For example, write “you are,” “cannot,” and “we will.” When editing, check straight and curly apostrophes and read the surrounding words to choose the correct expansion. Preserve possessives such as “the buyer’s receipt.” If quoted source wording contains a contraction, use an exact excerpt without it or a faithful attributed paraphrase. Preserve source titles, identifiers, and code exactly.

## Before and after

**Never use mannered prose.** State what happens and who or what causes it. Keep the original technical meaning, conditions, and uncertainty. Use pairs like these when diagnosing a passage:

These are hypothetical exercises in revision. Use only the facts supplied in the first column. If those facts are unavailable in a real draft, flag the gap or remove the unsupported claim.

| Facts available to the writer | Before | After | What changed |
|---|---|---|---|
| The worked case assumes 4/5 and 80/100 favorable reviews. | “The review count is a dial worth turning.” | “Compare 4 favorable reviews out of 5 with 80 out of 100.” | The reader can vary the amount of evidence while holding its proportion fixed. |
| The survey asked whether the reviewer would buy again. Its record says 4 yes, 1 no. | “These ratings weave a compelling tapestry of opinion.” | “4 of the 5 reviewers would buy the item again.” | The sentence now reports the observation. |
| The statistic pools individual reviews; the groups have 8 and 2 observations. | “The improvement underscores the efficacy of pooling.” | “Pooling gives each review equal weight. A group of 8 reviews contributes 4 times as much as a group of 2.” | Explain what the calculation does. |
| The record identifies the mean as the quantity that increased after 2 additional reviews. | “After adding the reviews and recomputing the score, this increased.” | “The mean rating increased after the 2 new reviews.” | Name the quantity that changed. |
| Both groups have 80% favorable reviews and different sample sizes. | “Both options are **important** for comparison.” | “Both groups report 80% favorable reviews. **The groups differ in how many reviews support that estimate.**” | Emphasize the distinction the learner should notice. |
| The goal is estimation, and collection method and sample size affect uncertainty. | “The estimate will pin down the unknown rate.” | “The estimate gives a value for the rate. Its uncertainty depends on how the reviews were collected and how many there were.” | Replace an idiom and preserve the condition. |
| The original count was 5, the new count is 10, and no quality measurement is available. | “The count rose, highlighting a radical improvement in quality.” | “The count rose from 5 reviews to 10. These counts alone tell us nothing about quality.” | Separate an observation from an unsupported inference. |
| The illustrative result supplies only the 95% accuracy figure. | “The model achieved 95% accuracy, highlighting the effectiveness of our approach.” | “The model achieved 95% accuracy.” | In a worked example using hypothetical accuracy, give a named comparison only when it adds evidence. |
| The source attributes feature identification to attention. | “The utilization of attention mechanisms facilitates the identification of relevant features.” | “Attention mechanisms let the model identify relevant features.” | Replace inflated verbs; in context identify which features if that is the teaching point. |
| The derivation has already established the regularizing role. | “The loss function functions as a regularizer.” | “The loss function is a regularizer.” | Use the named mathematical role directly when it is established. |

### Citation formatting examples

At the first substantive mention of a specific work in each section, link its author(s), venue or publication type, and year to a verified paper, DOI, or official page. Use `et al.` for 3 or more authors. Use the preprint label when that is the version you verified. Later mentions can use the short name unless the source of a new claim would be unclear.

| Before | After (illustrative Markdown) |
|---|---|
| `PPO (Schulman et al., 2017)` | `PPO ([Schulman et al., arXiv 2017](https://arxiv.org/abs/1707.06347))` |
| `ReAct (ICLR 2023)` | `ReAct ([Yao et al., ICLR 2023](https://arxiv.org/abs/2210.03629))` |
| `TextGrad introduced a way to optimize with text feedback.` | `TextGrad ([Yuksekgonul et al., arXiv 2024](https://arxiv.org/abs/2406.07496)) uses textual feedback to guide optimization.` |
| `as shown by Christiano et al. (2017)` | `as shown by [Christiano et al. (NeurIPS 2017)](https://arxiv.org/abs/1706.03741)` |
| A quotation links only to the paper homepage. | Copy the wording from the original passage, identify the speaker or author, and give the page or section with the link. If the wording cannot be verified, use a supported paraphrase. |
| A borrowed figure is listed only in the section's source table. | Credit it in the caption: `Adapted from [author, year](verified-URL), figure N.` Identify any change that affects interpretation. Replace every placeholder before delivery. |

Look for bare author–year citations, venue–year tags, and named methods or datasets with no source on first use. Check that the linked work actually supports the claim. For a calculation, attach citations to the reported inputs and show which result you calculated.

## Engaging writing

Let the reader experience the decision before asking them to learn the method. Show who needs an answer, the information available to them, the cost of a bad or late answer, and what still puzzles them after a reasonable first attempt. One concrete detail can do this work: a parcel is needed before the buyer leaves on Friday. Two shops both quote a mean delivery time of 2 days. What else would you ask before ordering? The deadline gives the reader a reason to care about variation. Make any invented situation or timing clearly illustrative.

Give each major section a reason to come next. Use its result to change what the person can decide, or to identify the missing observation they now need. If an exercise would interrupt the moment a reader needs an explanation, finish the explanation and offer the variation later. Preserve the conditions, numbers and uncertainty that make the conclusion true.

Start from a question the intended reader has the background to ask. Give the information needed to predict an outcome, make a choice, or notice a discrepancy. Work the example far enough to deliver an answer. Introduce the formal name when having a name helps the reader use the result. A reader who already knows the mechanism may need only a short reminder.

For example, a bag contains 3 red balls and 2 blue balls. The reader draws a red ball and keeps it. Ask for the chance that the next ball is red. Show what changed: 2 red balls remain among 4, so the probability has fallen from 3/5 to 2/4. Returning the first ball would restore both original counts. The example gives the reader a reason to distinguish sampling with and without replacement.

Carry an example forward when the next concept lets the reader do something new with it. Add a contrasting case when it exposes an assumption or shows how the idea transfers. An unexpected result can stand on its own. Cut enthusiasm announcements, praise for the reader, and promises that a later section will be interesting. Keep an honest question, an instructive surprise, or a short direct address when it advances the explanation.

## Basic style and information flow

Give each paragraph a job the reader can name. Start a sentence from a familiar quantity or problem and connect it to the next piece of information. Keep the subject close to its verb. Name the actor when different actors could perform the action. Use the same technical term for the same concept; preserve established distinctions and meaningful repetition.

If “this” could refer to the operation, its input, or its result, name the referent. If a chain of nouns hides the relation between them, express that relation with a verb or a preposition. For example, “the clipped gradient updates the weights” identifies which gradient is used. A long condition can stay with its consequence when separating them would obscure their dependence.

## Mathematical and narrative prose

When explaining a mechanism or derivation, make the objects, operations, and conditions literal. This applies even in a paragraph with no equations. In a narrative passage, a familiar situation can supply motivation and a concrete choice. Keep the vocabulary accessible to the intended reader without removing mathematical detail. Use direct address when it helps the reader follow the decision.

In mathematical prose, prefer “estimate,” “determine,” or “separate” to “pin down,” “nail down,” or “tease apart.” Name the inputs and outputs. When mapping a familiar method to a new one, explicitly pair its quantities and symbols. A compact table can do this more clearly than a clause with several parenthetical definitions. In narrative prose, give the person a recognizable decision and use the exact everyday word for the action. An idiom that needs local or cultural knowledge adds a second lesson. A familiar phrasal verb such as “add up” can stay when its meaning is clear. Math accuracy and simple English apply even when a mathematical claim has no displayed equation.

Use an analogy only when you can state what corresponds to what and where the correspondence ends. Return to the real mechanism before drawing a conclusion. If the analogy implies a false operation or takes longer to teach than the concept, use a worked example instead.

## Emphasis and stress

Choose the lightest treatment that serves the reader. Keep existing semantic color, labels, and markup intact during prose-only revisions; the editing stage owns the chapter-wide color pass.

| Treatment | When it adds information |
|---|---|
| Italic term | Identify a term as it is defined; define it in the surrounding sentence. |
| Plain-language restatement | Translate a formal result into an observable consequence or a decision. |
| Short emphatic sentence | State the specific result of a derivation in one short sentence. |
| Bold phrase | Help a reader find a consequential distinction on a later visit. |
| Summary sentence | State what a worked example now allows the reader to conclude. |
| Exact quotation | Preserve a source's wording when the wording itself matters; explain and attribute it. |
| Callout | Put a likely misconception, a prediction, or an optional explanation where it will be useful. |

Use the one-highlight test: if the reader highlighted one short passage here, which distinction or result would make the next inference possible? Put bold on those words. Keep an entire bold paragraph, a sequence of bold definitions, or several neighboring bold spans only if the reader can still tell what deserves attention; otherwise reduce them. Italics introduce a term or supply a light stress when it changes the reading. Reserve a callout for a misconception, prediction, or point the learner may revisit.

Frequency alone does not determine emphasis. Repeated bold, identical callouts, or a restatement that only repeats the preceding sentence can conceal the result the reader needs.

## Banned words and phrases

These uses make prose worse: they substitute praise for evidence, a metaphor for an operation, or a general impression for a checkable statement. Apply the list to authored prose, captions, headings, tables, and feedback. Check inflections and close variants. Preserve quotations, code, identifiers, and genuinely defined or literal uses, such as a road map, statistical significance, or financial leverage. When editing, record the replacement or the legitimate use. A search hit is a candidate for inspection.

| Banned use | Words and phrases to check | Repair |
|---|---|---|
| Sales language and unearned novelty | breakthrough, groundbreaking, paradigm shift, game changer, novel, innovative, inventive, unprecedented, transformative, revolutionary, best-in-class, state-of-the-art | State the actual difference, comparison, date, or achievement. |
| Praise and reaction supplied for the reader | commendable, compelling, powerful, impressive, remarkable, striking, dramatic, noteworthy, pivotal, crucial, vital, essential, critical, promising, interestingly, importantly, excitingly, surprisingly, notably | Show the consequence. For a surprise, state what one might expect and show the result that contradicts it. |
| Decorative language | delve into, tapestry, landscape, realm, beacon, testament to, vibrant, nestled, embark on, deep dive, shed light on, plays a vital role, navigate, resonate, seamless, synergy, multifaceted, intricate, meticulous, nuanced, comprehensive, enduring | State the object, action, or specific complication. Avoid idioms that need cultural knowledge. |
| Inflated or figurative verbs | utilize, showcase, underscore, highlight, leverage, facilitate, enhance, foster, bolster, garner, harness, unveil, empower, illuminate, catalyze, spearhead, streamline, underpin, endeavor, elucidate, boast | Name what actually happens. “Use,” “show,” and “change” often suffice. “Highlight the selected point on the plot” describes a literal action. |
| Business idioms used as explanations | plug-and-play, out of the box, under the hood, table stakes, through the lens of, the argument lands, a knob to turn, a hack, tweak, earns its keep, top up, pay off | State the default behavior, mechanism, requirement, parameter, or change. Keep literal actions such as turning a physical knob. |
| Unsupported generality | robust, effective, effectiveness, performance, potential, dynamic, interplay, paradigm, substantially, significantly, better, more accurate, increasingly important, in recent years, many researchers, studies have shown, research suggests, it is well known | Give the relevant mechanism, population, metric, baseline, uncertainty, or named source. Keep a precise technical meaning where it applies. |
| Filler and unearned certainty | obviously, clearly, evidently, trivially, of course, basically, fundamentally, certainly, essentially, very, extremely, fairly, quite, various, for various reasons, a number of, a large number of, a wide variety of, vast majority, aforementioned, new and novel, improved and modified | Delete the filler or give the missing step, count, or name. Use a justified approximation if precision is unavailable. |
| Overstating empirical evidence | prove, proves, proof, demonstrates the effectiveness, much recent interest | Name the observation and its scope. A mathematical proof or a verified benchmark comparison has its own precise meaning. |
| Loose technical metaphors | weights absorb evidence, a signal reaches the target, quantities drift apart, information leaks into a score, an optimization pipeline | Identify which quantity changes, how it is allocated or measured, and under which condition. Preserve established terms such as covariate drift, data leakage, or a defined attention sink. |
| Empty framing and closers | it is worth noting that, it is important to note, it should be noted, in essence, with that in mind, let us now turn to, it is also worth considering, highlighting the importance of, underscoring the need for, showcasing the potential of, paving the way for | Start with the information. Keep a transition only when it explains a real relationship. Check “moreover,” “furthermore,” and “additionally” where an opener merely pads consecutive paragraphs. |

A list with 3 entries is useful when all 3 differ. Drop a padded third synonym. Keep an established term across paragraphs. Replace a nominalization when it hides who acted, an agentless attribution when the identity matters, or a hedge when its uncertainty has no basis. A passive sentence may help the reader keep track of the measured quantity.

### Word-level review

Consider each check in authored text, including captions and exercise feedback. Judge the meaning in context. Keep a justified use and explain the reason if a worker proposes changing it.

| Check | Editorial judgment |
|---|---|
| 1. Evaluative adverbs | Replace “remarkably” with the expectation and the observation that differs from it. |
| 2. Hidden actors | In “the reviews were excluded,” name the exclusion rule or decision-maker if it changes the interpretation. A passive can keep the measured quantity in view. |
| 3. Uncertainty | Replace “arguably somewhat unstable” with the particular uncertainty. Retain qualifications supported by the evidence. |
| 4. Attribution | Replace “studies have shown” with the named work, linked source, and supported finding. |
| 5. Attention commands | Usually remove “note that” and show what changes when the reader uses the result. |
| 6. Demonstratives | If both the sample and the weights changed, identify which one “this” refers to. Keep an unambiguous pronoun. |
| 7. Restrictive clauses | “Reviews that mention price” selects a subset. Check whether adding commas would change the population. |
| 8. Unfinished lists | Replace “price, age, etc.” with the factors needed to reproduce the example. An explicitly illustrative list can end after its examples. |
| 9. Unnamed causes | Replace “for various reasons” with the relevant reason or state what remains unknown. |
| 10. Spelling | Use one spelling convention in authored prose. Preserve quotations and identifiers. |
| 11. Decimals | Use a leading zero for quantities below 1 and a consistent convention in comparisons. |
| 12. Precision | Compare like quantities at useful precision. Preserve source precision when rounding would hide a difference or change a conclusion. |

## Equations, claims, and numbers

State the condition before the result that depends on it. Introduce a displayed equation as part of a sentence and punctuate it accordingly. At the point of use, give each new symbol a meaning and, when relevant, its domain, units, indexing convention, or denominator. Show the step the reader would otherwise have to guess. Interpret the result in the running example. Keep notation stable across sections.

Distinguish a measurement the source reports, a value assumed for teaching, and a result you calculate. For a calculated result, show the inputs, their sources when applicable, and the operation. Give the reference group, baseline, period, and uncertainty where they affect interpretation. Use the project's scientific-number conventions and retain consequential precision. For example, a change from 20% to 25% is 5 percentage points or a 25% increase relative to the initial rate. State which comparison answers the question.

In a worked example, give the smallest calculation that settles the learner's question. For example: “Of 10 reviews, 8 recommend the item: 8/10 = 80%.” Explain collection conditions, uncertainty, or rounding here only if they change how to read that result. Put a necessary qualification beside the claim it limits; reserve secondary detail for later. Never invent measurements to make an example concise.

## Section headings

For a textbook section (`##`), name the concept being introduced. Prefer 1–4 words; stay under 12 words. Use a noun or noun phrase such as “Conditional probability.” Avoid full sentences, conclusions, or teaser questions as section titles. A subsection can use a concept label or a focused reader question, such as “What changes after the first draw?” Preserve existing cross-reference labels when wording changes.

## Forecasting counts and transitions

When the reader must track a set of cases or steps, give its size if known and distinguish the items clearly. Use a short list for parallel cases and a numbered sequence when order matters. For example, “Two choices determine the estimate: which reviews count and how much weight each gets.” The count lets the reader check whether both choices have been covered. Keep a linked calculation intact in prose when a list would hide the dependence. At a transition, identify the result that carries forward, the next question, and why it follows. Supply only the part missing from the adjacent prose or heading.

## Pedagogical coherence

Read each passage in the order the learner encounters it. A definition hidden in a later section cannot explain an earlier calculation. An unfamiliar term can be previewed when the reader can follow the passage without knowing its full definition. Several new terms, a long sentence, or several clauses are prompts to check whether the learner can still identify the action and its prerequisites. Keep a clear connected explanation. Repair a genuinely missing step before splitting paragraphs or adding signposts.

For a difficult section, make a reverse outline: describe what each paragraph actually lets the reader understand or do. Check the opening words of successive sentences for unexplained changes of subject. Compare a paragraph's start and finish to see whether it answers its own question. If 2 paragraphs can trade places, decide whether they are independent examples or whether a dependency has gone unstated. Useful topic labels such as “Notation” can remain short. The roadmap, actual order, figures, and closing should agree.

### Reader cognition on the first read

| Check | Test and repair |
|---|---|
| Show importance through consequences | Replace a declaration that a distinction is “crucial” with what someone would compute or decide incorrectly if they missed it. |
| Literal meaning and technical metaphors | Use a literal account of the mechanism. Where a metaphor or borrowed term is needed, name the correspondence and the point where it breaks down. |
| Competing meanings | Read only through the ambiguous word and ask what a learner would think it modifies or means. Replace it when the rest of the sentence forces a second reading. |
| Punctuation before a wrong reading | “Before counting the buyers checked the list” initially makes “the buyers” look like the object of “counting.” Write “Before counting, the buyers checked the list.” Reorder if punctuation alone leaves either reading plausible. |
| A subject that has receded | After discussing a second quantity, repeat the first quantity's name when returning to it. With a single clear referent, use a natural pronoun. |
| An unexpected reversal | Give the reader the original expectation and the condition that changes it. An explicit “but” or “however” helps when the reader would otherwise treat the new result as more evidence for the old one. |
| Repetition and parallel steps | Keep a reminder when a later inference uses it. Remove duplicated conclusions; align genuinely parallel instructions so the learner can see which input or operation differs. |

## Inline citations and checks before delivery

Place a linked citation beside the first meaningful use of a named work in each section and at later claims where attribution would otherwise be unclear. Preserve exact quotations and credit borrowed examples, figures, and explanatory framings. A source callout helps the reader locate the readings; the prose still identifies which result each work supports. Use the source's evidence within its stated scope. See [source-integrity](../source-integrity/SKILL.md).

Check factual matters directly: recalculate quantities, check names and units, resolve links and labels, and compare quotations against the original passage. For a prose judgment, identify the exact passage, the question the reader cannot answer, and what a repair should enable. A count or search hit can locate a candidate. For a section-level finding, also inspect the start and end of the neighboring paragraphs. Keep the original if the suggested repair changes meaning, discards a necessary condition, or makes the explanation harder to follow. Apply these checks to captions, table labels, and exercise feedback as well as paragraphs.
