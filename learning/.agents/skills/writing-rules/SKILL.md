---
name: writing-rules
description: Opt-in rules for clear technical and teaching prose. Apply to an explicitly requested passage or from a selected writing, editing, or exercise workflow. Covers worked explanations, reader comprehension, vocabulary, emphasis, numbers, and citations.
disable-model-invocation: true
---

# Writing rules

Read this guide when the user explicitly selects it or an explicitly selected workflow assigns prose work under these rules. Apply it to the assigned text, including headings, examples, exercises, captions, and tables. Ordinary chat uses the communication rules in the project instructions. A writer uses these tests to draft; an editor uses them to identify specific passages that need repair. The chapter plan supplies the audience, learning goals, and scope.

**Never use contractions in authored textbook prose.** Write the full form in narrative, invented dialogue, headings, captions, tables, exercises, and feedback. For example, write “you are,” “cannot,” and “we will.” When editing, check straight and curly apostrophes and read the surrounding words to choose the correct expansion. Preserve possessives such as “the buyer’s receipt.” If quoted source wording contains a contraction, use an exact excerpt without it or a faithful attributed paraphrase. Preserve source titles, identifiers, and code exactly.

**Use no em dashes in authored textbook prose.** This applies to narrative, invented dialogue, headings, captions, tables, exercises, and feedback. Choose a period for a new thought, a colon for an explanation, a semicolon for related complete clauses, or commas or parentheses for an aside. When drafting or editing, inspect each em dash in the requested scope. Preserve exact quotations, source titles, code, identifiers, and mathematical operators. Keep hyphens in compound words and en dashes in ranges.

## Before and after

**Never use mannered prose.** State what happens and who or what causes it. Keep the original technical meaning, conditions, and uncertainty. Use pairs like these when diagnosing a passage:

These are hypothetical exercises in revision. Use only the facts supplied in the first column. If those facts are unavailable in a real draft, flag the gap or remove the unsupported claim.

| Facts available to the writer | Before | After | What changed |
|---|---|---|---|
| Only temperature and pressure are recorded. | “The sensor records two readings—temperature and pressure.” | “The sensor records temperature and pressure.” | Name both quantities directly. Preserve an em dash when reproducing an exact source quotation. |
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

## Building and maintaining reader context

Gernot Heiser calls this discipline *maintaining user state*. At each point in a paper, the author keeps track of what the reader can reasonably understand. The following principles and systems examples closely adapt his guidance. The paragraph check below applies it to writing and reviewing a manuscript. [Gernot Heiser, “General Advice on Technical Writing”](https://gernot-heiser.org/style-guide.html#gen)

- **Prior knowledge.** Make reasonable assumptions about the initial state of the intended reader. A reviewer may know the discipline and still be new to this particular problem. State the audience and prerequisites before drafting. Let readers use what they already know and explain the particular system or meaning that is new to them. Ensure that at any point in the paper, you do not expect more knowledge from the reader than the union of the initial state and what you have told them so far.
- **Self-containment.** Make sure the paper or report is self-contained. Cite the original work and supply the premise the reader needs here. Do not expect readers to have read all the cited papers or to remember every relevant detail of a seminal one. State each premise needed for the argument in the manuscript itself. A supplement can provide the full data or derivation after the main text supplies enough to follow the claim. A chat, an agent handoff, an unpublished plan or a local file path is private working material. Verify the relevant material and include what can be shared in the manuscript. Refer to its actual section, figure or table. Keep the original citation for attribution.
- **Order of explanation.** Remember, the reader normally reads the work sequentially. It does not help them if a term you are using right now is explained 10 pages later. Define-before-use is as important in writing as it is in programming. Occasionally it is necessary to leave a detailed explanation for later. In this case you must provide a forward reference at the place where it is first used. However, this is only acceptable if an approximate understanding suffices at the point of the forward reference, and you can reasonably expect that approximate understanding to exist in the reader's mind. Examples are concepts that are widely used (and you use them consistently with the reader's expectation), or you have given at least a brief (potentially informal or anecdotal) explanation.
- **Memory.** If a term has been explained early on, and then not used for many pages, chances are that the reader has forgotten. A reader may return to a long report a week later. Give a short refresher at the next use. Heiser gives two examples. “In Section 2 we had defined gizmo to be something every cool kid wants. Now we will...” The reminder restores the meaning. “The concept of a trusted computing base has been introduced in Chapter 3. We will now have a closer look at the components of the TCB in our system.” The reminder reconnects the abbreviation with its full name. Recall the property needed for the next inference as well as the name when the reasoning depends on it.
- **Terminology.** Be consistent in your own terminology. Do not use two different terms interchangeably, unless they really have the same meaning, and you have made that point explicitly. Heiser gives *hypervisor* and *virtual-machine monitor* as historically interchangeable names. Some authors reserve *hypervisor* for the privileged part of the monitor. State the meaning used in the manuscript, mention a genuine alias once if helpful, then keep the chosen name. His capability example concerns distinct objects. One can describe using a capability to invoke an object, or adopt the convention of invoking a capability. Switching between these descriptions without explanation obscures the difference between the capability supplied and the object invoked through it.

When two concepts depend on each other, give an informal explanation of both, sufficient for the first inference, and put the formal definitions where they can now be understood. For a substantial body section, use 1–3 opening sentences to recall the question or prerequisite when the reader needs orientation. A brief closing can identify what the result now allows the reader to infer. Use that repetition where it restores context. A promise to explain something or a recap that adds no usable information can be cut. On a final pass compare the introduction’s promises and assumptions with the actual results. Explain the competing constraints before giving a design choice when those constraints make the choice intelligible. [Heiser, “Structure and coherence”](https://gernot-heiser.org/style-guide.html#struct)

### Supply the context for the next inference

At a difficult passage, use the audience and goal in the section brief. Identify privately what this reader already knows, what they should be able to work out next, and the particular premise they still need. A programmer may know how to compare two timestamps and still need to know which event starts the clock. Keep that distinction in the main text. Give a brief local gloss if familiarity varies. A refresher can be optional once a reader who skips it can still perform the task. [Google Technical Writing, Audience](https://developers.google.com/tech-writing/one/audience) · [Purdue OWL, Audience Analysis](https://owl.purdue.edu/owl/subject_specific_writing/professional_technical_writing/audience_analysis/index.html)

Read only through the point where the learner needs the fact. If the inference already follows, keep the passage. Otherwise:

1. **Move** a later explanation before the first sentence that depends on it. Remove the duplicate at its former position unless a reminder does new work there.
2. **Add** the smallest supported relationship still missing. Use an explicit hypothetical condition in a teaching example. Keep an unresolved question open when the evidence cannot answer it.
3. **Cut, combine or defer** a detail and read both neighbors. Retain a detail that changes the answer, limits the claim, makes the action intelligible, or gives the reader a reason to care. If it first helps with a later calculation, introduce it there. Two similar-looking conditions can both matter. Test what changes if only one is true.
4. **Stop** when the learner can make the intended inference and the next passage can use it. A justified “we cannot tell from these observations” is a valid inference. A shorter passage that silently changes the question fails this check.

At a paragraph break, say what the first paragraph established and what question that gives the reader. Look for the actual earlier event, object or result in the next paragraph's opening. Move that connection forward before adding a transition word. Check the meaning as well as the noun: an input and its processed output may need different names. Use this check at a caption, a worked result or a change of viewpoint when the next inference depends on it. A scene that already shows the problem can begin with the action itself. [Purdue OWL, On Paragraphs](https://owl.purdue.edu/owl/general_writing/academic_writing/paragraphs_and_paragraphing/index.html) · [Gopen and Swan, The Science of Scientific Writing](https://www.usenix.org/sites/default/files/gopen_and_swan_science_of_scientific_writing.pdf)

### Check each paragraph in reading order

1. **Establish the reader and their role.** The main writer records the intended reader, reasonable prerequisites, and the question they should be able to answer. In a motivating example, identify whose decision requires the chapter’s knowledge. Another person can experience the problem that prompts that decision. If you address the reader as “you,” keep that role stable. A named person or clearly identified role is sufficient for the other participants.
2. **Read through the first use.** For every in-scope paragraph, in order, identify its purpose, the premises it requires, and what it adds. At the sentence that first relies on a person, fact, term, symbol, unit, or assumption, identify the audience prerequisite or quote the earlier learner-visible words that supply it. Earlier words in the same paragraph count. A caption counts when the reader has already reached it. A future definition, hidden answer, source citation alone, or fact known only to the author cannot supply a missing premise. Open each forward reference to confirm the promised explanation is there. The current paragraph must already supply enough meaning for the inference the reader is asked to make now.
3. **Check changes of situation.** At a change of person, speaker, time, place, system, unit, or experimental condition, name what changed and the connection the reader needs. For a handoff, establish who passed which observation, object or instruction to whom and how the next person can use it. For a technical comparison, identify which conditions carry over and which have changed. Mark observations, hypotheses, and unknowns accurately. In a factual paper, an unsupported handoff or measurement remains an open question. In a teaching example, the writer can explicitly supply a hypothetical premise. For example, a shopkeeper reports a duplicate charge and an analyst looks up the sale. If the lookup depends on a transaction identifier, establish how the analyst obtained it. Add only the details that change how the paragraph is understood.
4. **Refresh and test the wording.** When returning after intervening material, repeat the term and the particular earlier property, result or condition this inference needs. If several people or objects could fit a pronoun, name the intended one. Preserve distinctions between a whole system, its components, the reader’s outcome, and its possible causes. Test a proposed deletion against the neighboring paragraphs. If it removes the only link identifying the source of an observation, keep or shorten that link. Remove sentences that only tell the reader the example is important.
5. **Give reviewers checkable work.** The main agent assigns contiguous paragraph spans with stable locators, the audience prerequisites, and the preceding visible text needed for the check. Keep the answer and private plan out of a cold read. For each paragraph the reviewer returns its locator, what it adds, and the earlier locator or stated prerequisite for each inference the reader must make. Mark it `supported`, `gap`, or `input missing` and list every distinct gap. For a gap, quote the first unsupported words, identify the missing relation, and suggest the smallest repair. The main editor checks the cited words and scope, supplies any accidentally omitted input, and retests the repaired passage and next dependent use. Reconcile paragraph coverage against the actual manuscript, including substantive captions and table explanations. Keep the review record outside the published prose.

At the first inference that depends on a new term, ask a reader to **use it**. What does one item represent here? Who has it, where is it held, and what can the next operation do with it? Ask only the question that matters to the passage. Inspect labels inside figures, notation rows and captions as well as prose. A reader may open feedback as soon as an exercise appears or skip the exercise entirely. Essential prerequisites must work on both paths. When several new names arrive together, first trace one operation in familiar words, then introduce the names as that operation needs them. A short reminder helps when an earlier result returns in a different setting.

## Engaging writing

Let the reader experience the decision before asking them to learn the method. Show who needs an answer, the information available to them, the cost of a bad or late answer, and what still puzzles them after a reasonable first attempt. One concrete detail can do this work: a parcel is needed before the buyer leaves on Friday. Two shops both quote a mean delivery time of 2 days. What else would you ask before ordering? The deadline gives the reader a reason to care about variation. Make any invented situation or timing clearly illustrative.

Give each major section a reason to come next. Use its result to change what the person can decide, or to identify the missing observation they now need. If an exercise would interrupt the moment a reader needs an explanation, finish the explanation and offer the variation later. Preserve the conditions, numbers and uncertainty that make the conclusion true.

Start from a question the intended reader has the background to ask. Give the information needed to predict an outcome, make a choice, or notice a discrepancy. Work the example far enough to deliver an answer. Introduce the formal name when having a name helps the reader use the result. A reader who already knows the mechanism may need only a short reminder.

For example, a bag contains 3 red balls and 2 blue balls. The reader draws a red ball and keeps it. Ask for the chance that the next ball is red. Show what changed: 2 red balls remain among 4, so the probability has fallen from 3/5 to 2/4. Returning the first ball would restore both original counts. The example gives the reader a reason to distinguish sampling with and without replacement.

Carry an example forward when the next concept lets the reader do something new with it. Add a contrasting case when it exposes an assumption or shows how the idea transfers. An unexpected result can stand on its own. Cut enthusiasm announcements, praise for the reader, and promises that a later section will be interesting. Keep an honest question, an instructive surprise, or a short direct address when it advances the explanation.

### What belongs in the motivating example

Show the situation as the person experiences it before giving the answer. Establish what they want to do, who or what supplies information, what they can already see, and what they still cannot decide. Make an unfamiliar interaction intelligible with one relevant action. For example, a buyer who cannot identify a part can show the seller the broken one. A question immediately followed by its answer can hide the interval when the buyer still lacked the information. Let the reader see what the person does or cannot do in that interval. A delay needs no invented emergency.

At a change of viewpoint, follow the same problem to the person who can address it. Name what they learned, what remains unknown, the decision they control and why investigating it could help. Introduce the choice before listing experimental conditions or referring to “both tests.” Distinguish a reported incident from a hypothetical comparison. State one plausible benefit and the corresponding cost in familiar words, then connect both to what the person would experience. Put arithmetic, instrumentation and specialist terms in the overview when they do not help the opening decision. Keep any condition needed to make the comparison fair.

When an opening sets a deadline, explain what depends on acting by that time. Hearing about a delay establishes awareness. It supplies a deadline only if an actual dependency makes the timing matter. If the same decision could wait until next week, supply a supported reason, choose a situation with a real consequence, or remove the deadline.

For an example of a missing connection, consider “By the time the doors open at 09:00 tomorrow, Mei must choose a setting for the service.” Knowing when a workshop opens does not explain why its organizer needs a service decision. Suppose the author explicitly makes the app part of the first class. The passage can then say, “At 09:00, the first class will use the app to identify the parts for assembly. Lina has asked Mei to test the settings beforehand because each group needs its answer before it can start.” If the workshop has no such dependency, drop the deadline. The person who reports a problem and the person responsible for changing a service may have different reasons to act.

Use the familiar technical detail that makes the choice intelligible. Move dimensions, notation, and calculations into `Chapter overview` or the first technical section when the opening decision can be understood without them. For example, this is an appropriate passage for the technical introduction, after the reader understands why shared weights might affect the wait:

> Suppose it takes 4,096 numbers for each request and produces 4,096 new numbers. Write the layer as `Y = X @ W`, with 1 row of `X` per request and a shared matrix `W` of $4{,}096 \times 4{,}096$ weights.

End the motivation by moving from this person’s observation to a question the reader can use in another case. Name the computation, choice, or mechanism they will learn to reason about and the observation that could distinguish the alternatives. Check that the quantities in the final question have been introduced. A first response, a pause during it, and completion are distinct events. If a new outcome enters the final question, explain its relationship to the original problem. A worked solution belongs after the question has been earned.

For a motivating comparison, check what **each** alternative changes and who can observe each outcome. If one alternative changes two things, the reader can compare the complete alternatives. If the chapter asks what one change achieves, include a comparison that actually isolates it. For example, if a shop introduces a discount and free delivery together, compare the same discount with and without free delivery to learn the effect of adding free delivery. The old price versus both changes still answers a separate question about the combined offer. Carry the same outcome through the body and work through the step that connects the example to the closing question.

### Cut details after drafting the scene

Use [the next-inference check](#supply-the-context-for-the-next-inference) on the drafted scene. Try the disputed clause with its neighbors. A detail can justify its place immediately by showing what a person is ready to do. For a detail that creates an expectation of later use, locate that use in the chapter. Keep the blocked action, the reason the problem reached the decision-maker, and the conditions that distinguish the options. [Purdue OWL, Concision](https://owl.purdue.edu/owl/general_writing/academic_writing/conciseness/index.html)

| Editing decision | Try the revision and check what survives |
|---|---|
| Keep the human consequence | “The reply has begun. She still cannot sew the first stitch.” The second sentence gives the wait a consequence the reader can picture. A single appearance can be enough. Ground tension in a real obstacle, an explicit hypothetical condition, or a puzzle the chapter can help resolve. [Narrative purpose](https://owl.purdue.edu/owl/general_writing/academic_writing/essay_writing/narrative_essays.html) · [Appeals to the reader](https://owl.purdue.edu/owl/general_writing/academic_writing/establishing_arguments/rhetorical_strategies.html) |
| Compress a handoff or move a detail | “An attendant copies the request identifier and forwards the report to the engineer” can become “The report reaches the engineer who runs the service.” This keeps the reason for the investigation. Introduce the identifier when the engineer needs to match records. If the reader must know how the engineer found this exact record *here*, retain that link here. [Eliminating Words](https://owl.purdue.edu/owl/general_writing/academic_writing/conciseness/eliminating_words.html) |
| Show the event | Replace “at the next collection” with “when the clerk next picks up the print orders.” Retain the required fields and deadline if those determine whether the person can act. Remove routine actions and modifiers. Preserve any condition that selects which people, orders or times count. [Changing Phrases](https://owl.purdue.edu/owl/general_writing/academic_writing/conciseness/changing_phrases.html) |
| Name the actor and action | In “there is a verification of the page by the clerk,” the clerk checks the page. Move an action out of an abstract noun when that makes it easier to follow. Keep passive wording when the recipient or result deserves attention and the sender is incidental. Delete instructions telling readers how to feel. [Avoid Common Pitfalls](https://owl.purdue.edu/owl/general_writing/academic_writing/conciseness/avoid_common_pitfalls.html) · [Paramedic Method](https://owl.purdue.edu/owl/general_writing/academic_writing/paramedic_method.html) |

When the overview introduces a diagram, quantity or formal rule, connect it to the action or outcome the learner just saw. In the closing, use the worked result to settle the original decision to the extent the evidence allows. [Purdue OWL on connecting evidence to a claim](https://owl.purdue.edu/owl/general_writing/common_writing_assignments/argument_papers/body_paragraphs.html)

### Keep the same term for the same concept

Record the chosen term, its meaning, the first learner-visible explanation and its locator for each recurring person, object, event and measurement. Use the existing private scene record during chapter work. If a source, figure or interface uses an alias the learner needs, introduce that alias once and explain its relationship to the chosen term. Carry the chosen term through the prose, labels, captions, tables, questions and feedback. On a scoped edit, track only the relevant terms and check their dependent uses. [Purdue OWL, Writing in Plain Style](https://owl.purdue.edu/owl/general_writing/writing_style/plain_style%20.html)

For example, “the same requests with the same arrivals” can mean “The same requests reach the service at the same times in both tests.” A request is an object. Its arrival time describes when the service receives it. Sending it, receiving it and starting it may happen at different times. Likewise, an app displays a link, the user opens the guide through it, and then the user can act. Name the event a measurement actually ends at. A record identifier matches events across logs but cannot synchronize their clocks.

Check in both directions. Did a new word rename a familiar thing? Did a familiar word acquire a different meaning? Flag specialist shorthand at its first unsupported use. If repetition sounds awkward, try deleting the duplicate mention, combining clauses, or using a pronoun with one clear antecedent. Keep the noun when any of those repairs would make the reader guess. A word count or automatic substitution cannot settle which referent the writer meant.

## Basic style and information flow

Give each paragraph a job the reader can name. Start a sentence from a familiar quantity or problem and connect it to the next piece of information. Keep the subject close to its verb. Name the actor when different actors could perform the action. Use the same technical term for the same concept; preserve established distinctions and meaningful repetition.

If “this” could refer to the operation, its input, or its result, name the referent. If a chain of nouns hides the relation between them, express that relation with a verb or a preposition. For example, “the clipped gradient updates the weights” identifies which gradient is used. A long condition can stay with its consequence when separating them would obscure their dependence.

### Make the relationship visible

Unless the user specifies a different audience, write for a third-year computer science undergraduate who has programmed and is new to the chapter’s specialty. This describes the starting knowledge. Keep the requested technical depth. Choose the most specific familiar word that preserves the claim. If the passage means calculations, say “calculations” or “computations.” If it means fetching values from memory, say “memory reads.” An umbrella word such as “work” is useful when it genuinely includes both and the reader knows which activities it covers. Introduce a specialist unit when the reader needs it.

Write a connected explanation in prose. Set items on separate lines when that helps the learner compare, find, or carry them out. Give a case a letter or Roman numeral when the reader will use that label to follow a later argument, proof, figure, or question and a short descriptive name would be harder to follow. Keep an established label when the reader needs to match it to the original. Before delivery, locate the use that justifies each label. If the prose always uses the names, keep the names.

Make the decisions in this order. First ask what the learner is doing at this point. Next choose whether to interrupt the paragraph. Only then choose a marker. A forecast such as “There are 2 ways to process the requests” can orient the reader without committing the author to a list.

| What the reader needs to do | Form to use | Test the writer can perform |
|---|---|---|
| Follow a person, a cause, or a short contrast | A paragraph, including a short series within a sentence | Read the passage aloud without markers. If the actions and their relationship are clear, carry on in prose. Preserve words such as *while*, *because* and *only if* when they carry the explanation. |
| Scan independent peers or compare alternatives with substantial conditions | Plain bullets, or bullets beginning with short descriptive names | Swap the items. If their meaning survives and separate lines make an actual distinction easier to find, use bullets. Even 2 alternatives can qualify. Reuse meaningful names that the reader already knows. |
| Carry out a procedure, trace dependent steps, or interpret a genuine ranking | An Arabic numbered list, `1.`, `2.`, `3.` | State what breaks if the learner swaps steps, or what the rank measures. When only the total matters, give the count in the lead-in. |
| Revisit distinct cases in combinations or follow references across a section | A consistent set such as `(a)`, `(b)`, `(c)` | Point to where the learner later needs each case. A comparison of (a) with (b), followed by (b) with (c), can justify labels. Writing “under (b)” purely to meet the rule creates circular justification. Prefer a short name if it is easier at both ends. |
| Track formal conditions, subparts, or an existing convention | `(i)`, `(ii)`, `(iii)` or the labels already in use | A proof can invoke condition (ii) separately from equation (2). Several conditions can hold together. Keep their labels stable within the argument. Roman numerals can also serve a major comparison when the user or an established source uses them. |
| Look up a term, or compare the same attributes for several cases | A term with its definition, or a table with named columns | If readers compare each schedule’s start rule, memory traffic, and completion event, align those attributes in columns. Keep the explanation of why one affects another in prose. |

Short names work inside a sentence or on separate lines. For a longer in-sentence series, parenthetical letters can clarify where parallel parts begin. First try ordinary syntax. For chapters, prefer the shorter construction the reader can still parse. Keep nesting shallow and consistent. Extra explanation can follow its item in a sentence or indented paragraph. When a premise has subparts that a later proof actually invokes, a nested list can be useful. Changing marker styles for visual variety makes readers look for a change in meaning.

**When a vertical list earns its space**, introduce exactly what the items represent. Say whether the reader chooses one, needs all, follows an order, or is seeing examples whenever the distinction matters. Put a shared condition before the list and a case-specific condition beside its case. Make the items grammatical peers and give each the same kind of information. A complete lead-in can introduce standalone sentences with a colon. Fragments can also complete a grammatical lead-in. Use consistent capitalization and punctuation within either form. After the list, a fresh sentence can draw an inference or pose the next question. A dangling qualifier makes its scope unclear. A closing sentence that merely counts the options again can be deleted.

If the alternatives sometimes produce the same result, give the condition under which they differ. For a policy that waits for an event, say what happens if it never occurs. [Purdue OWL on lists in prose and vertical lists](https://owl.purdue.edu/owl/research_and_citation/mla_style/mla_formatting_and_style_guide/mla_formatting_lists.html) · [Purdue OWL on seriation](https://owl.purdue.edu/owl/research_and_citation/apa_style/apa_formatting_and_style_guide/apa_headings_and_seriation.html) · [Parallel structure](https://owl.purdue.edu/owl/general_writing/mechanics/parallel_structure.html) · [Google Technical Writing on lists and tables](https://developers.google.com/tech-writing/one/lists-and-tables)

Choose punctuation by the relationship it makes readable. The following fragments show where each mark belongs.

| First words | Mark | Next words and purpose |
|---|---|---|
| “Measure 2 intervals” | `:` | “time to the first reply and time to the complete reply.” The lead-in names what the reader is about to see. A colon can also introduce the exact question someone asks. |
| “Both settings receive the same requests” | `;` | “only their start times differ.” Both clauses stand alone. Keeping them together marks the condition held fixed and the one that changes. Make the causal link explicit in words if the punctuation alone would leave it ambiguous. |
| “Each request has an identifier” | `()` | Add a short gloss such as “(a unique number)” before the final period if it helps. Read the sentence without the parenthesis. A necessary condition, measurement endpoint, or exception belongs in the main sentence. A typical aside takes 3–10 words, and a shorter exact label can suffice. |

For example, a text editor can save the same edits in either of 2 ways.

- **Save immediately.** Write each keystroke to storage as it arrives.
- **Wait for a pause.** Write the accumulated changes together.

The next paragraph can now ask why waiting for a pause reduces the number of writes and which changes remain unsaved during the wait. The editor checks whether the reader can identify the alternatives, what stays fixed, and which one the explanation concerns. A quota for punctuation or lists cannot test that.

**Keep labels for a genuinely branching comparison.** Suppose a later lesson varies 3 policies. Under (a) the service starts one ready request immediately. Under (b) it starts immediately and groups the compatible requests it can process at that instant. Under (c) it can briefly wait for more compatible requests before starting. A worked question can compare **(a) with (b)** to study grouping without a deliberate wait, then **(b) with (c)** to study allowing the wait. The question holds the requests, arrival schedule, hardware, and other applicable conditions fixed. Here the labels help the reader select the right comparison twice.

### Sentence length and openings

Choose sentence boundaries by reading the paragraph in order. When several short sentences describe one inference, name the condition, sequence, cause, or contrast that connects them. Join the clauses if expressing that relationship once makes it easier to follow. Put a qualification first when it limits the whole claim. Split at a change of actor, question, or inference if the reader would otherwise lose track of the main action. A short sentence can give a specific action or consequence emphasis once the reader knows why it matters. [Purdue OWL, *Strategies for Variation*](https://owl.purdue.edu/owl/general_writing/academic_writing/sentence_variety/index.html)

Choose the opening words for what the reader needs first. Start with the actor when responsibility changes, with the condition when it selects a case, or with the familiar quantity that the next step develops. Keep repeated technical terms and parallel openings when they let the learner compare cases. Use the punctuation guidance above when 2 clauses belong together. After a change, read both neighboring sentences and check the same actors, events, quantities, and strength of evidence. “After” establishes sequence. Replacing it with “because” requires evidence of cause. Sentence counts and punctuation quotas cannot establish that a paragraph reads well.

| Editorial decision | Before | After, or reason to keep it |
|---|---|---|
| Give a consequence its own sentence. | “The terminal accepts the payment. It asks the printer for a receipt. The printer has no paper. The customer gets no receipt. The payment still went through.” | “The terminal accepts the payment before it asks the printer for a receipt. If the printer has run out of paper, the customer leaves without a receipt. The payment still went through.” The short ending answers the customer’s concern. |
| Put a restriction where the reader first needs it. | “The 2 groups gave the same average rating. This was true only among customers who completed the survey.” | “Among customers who completed the survey, the 2 groups gave the same average rating.” The reader knows the population before comparing the ratings. |
| Keep a deliberate repetition. | “With 5 reviews, one new rating can move the average substantially. With 500 reviews, the same rating moves it much less.” | Keep both openings. The repeated “With” directs attention to the changed input. Varying the opening here would make comparison harder. |

Try the paragraph on a first read. When two sentences repeat an action, identify the fact or handoff each supplies. Keep a repeated actor or term that resolves a reference. Combine or cut a repeated proposition if nothing needed for the next inference is lost. For example, “The analyst has the receipt. The analyst can read the receipt. The receipt identifies the transaction to look up” can become “The analyst uses the transaction number on the receipt to look up the sale.” If the source of the receipt was unclear, retain the sentence explaining who sent it. At a consequential comparison, try parallel clauses or descriptive names, using labels only for a genuine later reference, then check that the distinguishing words are visible on a skim. A qualification essential to the comparison belongs in the main explanation.

#### Choose a sentence form for the inference

Suppose Mina needs a translated sorting rule to join her class exercise, and Ravi is timing the reply. First decide what the learner needs to notice. Sentence length alone tells you little about that choice. These 4 forms are alternatives for drafting a passage. Use the one that serves its purpose. [Purdue OWL, *Sentence Types*](https://owl.purdue.edu/owl/general_writing/academic_writing/sentence_variety/sentence_types.html)

| Form | Example | Reader’s task |
|---|---|---|
| Simple (1 independent clause and no dependent clauses) | “The first words appear.” | Notice the event that starts the next part of the explanation. |
| Compound (2 or more independent clauses and no dependent clauses) | “The first words appear, but Mina still cannot start sorting.” | Compare receiving some text with receiving enough information to act. |
| Complex (1 independent clause and at least 1 dependent clause) | “Until the sorting rule appears, Mina cannot start the exercise.” | Understand the condition that limits the main claim. |
| Compound-complex (at least 2 independent clauses and a dependent clause) | “When the first words appear, Ravi can stop the first clock, but the second must keep running.” | Apply the same event to both clocks once the text has introduced their endpoints. |

When adjoining sentences sound choppy, say how their claims relate before joining them. Use *and* for addition or *but* for a contrast between claims of similar weight. Let *if*, *until*, or *although* attach a condition, time limit, or concession to the main claim. Use *because* only when the evidence establishes the cause. Split at a genuine change of actor or question when combining would obscure it. A short sentence can keep an action or result in view. [Purdue OWL, *For Short, Choppy Sentences*](https://owl.purdue.edu/owl/general_writing/academic_writing/sentence_variety/for_short_choppy_sentences.html)

#### Repeated subjects and openings

Read the sequence and identify who acts in each sentence. If the same person appears twice because one fact only identifies them, attach that fact with *who*, *which*, or *that*. “Ravi runs the translation service. Ravi receives the instructor’s report” can become “Ravi, who runs the translation service, receives the instructor’s report.” Keep the repeated noun when it identifies a handoff. In “Mina tells the instructor which words appeared. The instructor sends Mina’s report to Ravi,” the recipient becomes the next actor. Repeating “the instructor” lets the reader follow the report. Keep established technical names for the same reason. [Purdue OWL, *For Repeated Subjects or Topics*](https://owl.purdue.edu/owl/general_writing/academic_writing/sentence_variety/for_repeated_subjects_or_topics.html)

A short modifying phrase can carry a secondary action when its actor is clear. Test the noun immediately following a phrase such as “waiting for the final instruction.” In “Waiting for the final instruction, the translation appeared too late,” the grammar makes the translation do the waiting. “Waiting for the sorting rule, Mina watched her group finish the first set” assigns the wait to Mina. If the timing is the point, write “Mina was still waiting for the sorting rule when her group finished the first set.” A time or place phrase can also set the scene before the actor appears, as in “During the exercise, Mina asked for a translation.” Use it when the reader needs that setting to interpret the action.

When several sentences begin alike, ask which input, actor, time, or expectation changes. Bring that element forward if it helps the reader follow the progression. Retain matching openings for genuinely parallel cases, such as “With 5 reviews” and “With 500 reviews.” Use a transition only when the relationship it names is supported. After changing an opening, read the sentence before and after it to check that the sequence still makes sense. [Purdue OWL, *For Similar Sentence Patterns or Rhythms*](https://owl.purdue.edu/owl/general_writing/academic_writing/sentence_variety/similar_sentence_patterns_or_rhythms.html)

Finally, check who or what the revised claim covers. “The requests that arrived before dispatch ran together” selects a subset. “The requests, which arrived before dispatch, ran together” presents early arrival as true of all the requests under discussion. Preserve that distinction when inserting a relative clause or moving commas. Use these repairs when they solve an identifiable reading problem. A paragraph can work well with a repeated form throughout.

## Mathematical and narrative prose

When explaining a mechanism or derivation, make the objects, operations, and conditions literal. This applies even in a paragraph with no equations. In a narrative passage, a familiar situation can supply motivation and a concrete choice. Keep the vocabulary accessible to the intended reader without removing mathematical detail. Use direct address when it helps the reader follow the decision.

In mathematical prose, prefer “estimate,” “determine,” or “separate” to “pin down,” “nail down,” or “tease apart.” Name the inputs and outputs. When mapping a familiar method to a new one, explicitly pair its quantities and symbols. A compact table can do this more clearly than a clause with several parenthetical definitions. In narrative prose, give the person a recognizable decision and use the exact everyday word for the action. An idiom that needs local or cultural knowledge adds a second lesson. A familiar phrasal verb such as “add up” can stay when its meaning is clear. Math accuracy and simple English apply even when a mathematical claim has no displayed equation.

Use an analogy only when you can state what corresponds to what and where the correspondence ends. Return to the real mechanism before drawing a conclusion. If the analogy implies a false operation or takes longer to teach than the concept, use a worked example instead.

## Emphasis and stress

Before finishing the motivating example, identify the exact words the reader should carry into the chapter. Use **1–3 deliberate uses of emphasis across the whole opening**, with **at least 1 in its final paragraph** on the general problem the reader will learn to solve. The other 0–2 can draw attention to a human consequence, a consequential constraint or the choice that changes the outcome. A use is a passage where the author deliberately makes a particular meaning stand out. Several devices acting on the same words count once. An ordinary comma, the last sentence, a bold option label, or a button name counts only if its treatment draws attention to that meaning. Check what becomes harder to notice when you read the passage with neutral wording and formatting.

In the rest of the chapter, use emphasis occasionally, where overlooking the point could change the reader’s interpretation, calculation, or decision. Examples include the condition that limits a result, the input that differs between 2 cases, and the consequence of a worked calculation. An ordinary paragraph or a whole subsection can remain plain. Keep existing semantic color, labels, and markup intact during prose-only revisions. The editing stage owns chapter-wide coloring.

| Treatment | When it adds information |
|---|---|
| Italic term | Identify a term as it is defined; define it in the surrounding sentence. |
| Plain-language restatement | Translate a formal result into an observable consequence or a decision. |
| Short emphatic sentence | State the specific result of a derivation in one short sentence. |
| Bold phrase | Help a reader find a consequential distinction on a later visit. |
| Summary sentence | State what a worked example now allows the reader to conclude. |
| Exact quotation | Preserve a source's wording when the wording itself matters; explain and attribute it. |
| Callout | Put a likely misconception, a prediction, or an optional explanation where it will be useful. |

Use the one-highlight test. If the reader remembers one phrase, which one would help them make the next inference? Put the substantive result in the main clause or in a short final sentence. A condition can come first so that it governs the conclusion. Repeat a technical term or a clause opening to make the one changed input stand out. Use a genuine question when the reader now has a choice they can investigate. Prefer italics for a word whose stress changes the interpretation, and bold when the reader needs to locate a distinction again. Keep underlining for links. Words, position and punctuation should still convey the meaning when styling is unavailable. [Purdue OWL on visual emphasis](https://owl.purdue.edu/owl/general_writing/academic_writing/adding_emphasis/index.html) · [Word choice and repetition](https://owl.purdue.edu/owl/general_writing/academic_writing/adding_emphasis/choice_and_arrangement.html) · [Sentence and clause position](https://owl.purdue.edu/owl/general_writing/academic_writing/adding_emphasis/sentence_and_clause_arrangement.html)

The [punctuation examples above](#make-the-relationship-visible) distinguish a colon that introduces the decisive detail from a comma that carries a condition into a claim. This project also uses a semicolon to keep related complete clauses together, and parentheses for a minor gloss. An importance announcement such as “crucially” rarely tells a learner which fact deserves attention. [Purdue OWL on punctuation and emphasis](https://owl.purdue.edu/owl/general_writing/academic_writing/adding_emphasis/punctuation_marks.html)

For example, suppose one editor saves every keystroke and another waits for a pause. “Both modes offer **automatic saving**” attracts attention to a feature they share. A more useful final question is “If the app closes while you are still typing, which edits are **still only in memory**?” The stressed phrase carries the specific choice into the general problem of recovering unsaved work.

Frequency alone does not determine emphasis. Repeated bold, identical callouts, or a restatement that only repeats the preceding sentence can conceal the result the reader needs.

## Banned words and phrases

These uses make prose worse: they substitute praise for evidence, a metaphor for an operation, or a general impression for a checkable statement. Apply the list to authored prose, captions, headings, tables, and feedback. Check inflections and close variants. Preserve quotations, code, identifiers, and genuinely defined or literal uses, such as a road map, statistical significance, or financial leverage. When editing, record the replacement or the legitimate use. A search hit is a candidate for inspection.

| Banned use | Words and phrases to check | Repair |
|---|---|---|
| Sales language and unearned novelty | breakthrough, groundbreaking, paradigm shift, game changer, novel, innovative, inventive, unprecedented, transformative, revolutionary, best-in-class, state-of-the-art | State the actual difference, comparison, date, or achievement. |
| Praise and reaction supplied for the reader | commendable, compelling, powerful, impressive, remarkable, striking, strikingly, dramatic, dramatically, noteworthy, pivotal, crucial, vital, essential, critical, promising, interestingly, importantly, excitingly, surprisingly, notably | Show the consequence. For a surprise, state what one might expect and show the result that contradicts it. |
| Decorative language | delve, delving, delve into, tapestry, landscape, realm, beacon, testament to, vibrant, nestled, embark on, deep dive, shed light on, plays a vital role, navigate, resonate, seamless, synergy, multifaceted, intricate, intricacies, meticulous, meticulously, nuanced, comprehensive, enduring | State the object, action, or specific complication. Avoid idioms that need cultural knowledge. |
| Inflated or figurative verbs | utilize, showcase, underscore, highlight, leverage, facilitate, enhance, foster, bolster, garner, harness, unveil, empower, illuminate, catalyze, spearhead, streamline, underpin, endeavor, elucidate, boast | Name what actually happens. “Use,” “show,” and “change” often suffice. “Highlight the selected point on the plot” describes a literal action. |
| Business idioms used as explanations | plug-and-play, out of the box, under the hood, table stakes, through the lens of, the argument lands, a knob to turn, a hack, tweak, earns its keep, top up, pay off | State the default behavior, mechanism, requirement, parameter, or change. Keep literal actions such as turning a physical knob. |
| Unsupported generality | robust, effective, effectiveness, performance, potential, dynamic, interplay, paradigm, substantially, significantly, better, more accurate, more robust, increasingly important, in recent years, many researchers, studies have shown, research suggests, it is well known | Give the relevant mechanism, population, metric, baseline, uncertainty, or named source. Keep a precise technical meaning where it applies. |
| Filler and unearned certainty | obviously, clearly, evidently, it is evident that, trivially, of course, basically, fundamentally, certainly, essentially, very, extremely, exceedingly, fairly, quite, various, for various reasons, a number of, a large number of, a wide variety of, vast majority, aforementioned, new and novel, improved and modified | Delete the filler or give the missing step, count, or name. Use a justified approximation if precision is unavailable. |
| Unsupported hedging | somewhat, relatively, rather, quite, arguably, presumably, potentially, it could be said that, it appears that, in some sense, to some extent | State the comparison, assumption, evidence, or remaining uncertainty. Keep a qualification when removing it would overstate what the source shows. |
| Overstating empirical evidence | prove, proves, proof, demonstrates the effectiveness, much recent interest | Name the observation and its scope. A mathematical proof or a verified benchmark comparison has its own precise meaning. |
| Loose technical metaphors | weights absorb evidence, a signal reaches the target, quantities drift apart, information leaks into a score, an optimization pipeline | Identify which quantity changes, how it is allocated or measured, and under which condition. Preserve established terms such as covariate drift, data leakage, or a defined attention sink. |
| Empty framing and closers | it is worth noting that, it is worth mentioning that, to that end, it is important to note, it should be noted, in essence, with that in mind, let us now turn to, it is also worth considering, highlighting the importance of, underscoring the need for, showcasing the potential of, paving the way for | Start with the information. Keep a transition only when it explains a real relationship. Keep “to that end” when the stated action serves an identifiable goal, and “therefore” when the next claim follows from the evidence. Check “moreover,” “furthermore,” and “additionally” where an opener merely pads consecutive paragraphs. |

A list with 3 entries is useful when all 3 differ. Drop a padded third synonym. Keep an established term across paragraphs. Replace a nominalization when it hides who acted, an agentless attribution when the identity matters, or a hedge when its uncertainty has no basis. A passive sentence may help the reader keep track of the measured quantity.

Before replacing an uncommon word, identify the property it names. Use the familiar word when it conveys the same claim. Keep a defined technical use and explain its meaning at first use.

| Word | Keep when the distinction matters | Repair a loose use |
|---|---|---|
| *Parsimonious* | A model uses few parameters or assumptions. State which ones matter in this comparison. | “A parsimonious description” can be “a simple description.” If the comparison establishes a specific parameter count, give it. |
| *Canonical* | A standard reference or a representation selected by an established rule. A “canonical form” needs the rule that selects it. | For an ordinary example, say “example.” For a reference implementation, name the reference. |
| *Monolithic* | A system is a single unit at the boundary under discussion, such as 1 deployable application. | If the claim is about size, give the size. If the claim is about an undivided file, say “one file.” |

Use the same test for terms borrowed across domains. “Posterior collapse” and “covariate drift” have established meanings. For “the service collapses under load,” give the observed change, such as declining throughput, only when the evidence establishes it. State the assumption a proof depends on in place of calling it “load-bearing.” Replace “enumerate” with “list” in ordinary instructions, and keep it when a procedure actually enumerates a set.

### Word-level review

Consider each check in authored text, including captions and exercise feedback. Judge the meaning in context. Keep a justified use and explain the reason if a worker proposes changing it.

| Check | Editorial judgment |
|---|---|
| 1. Evaluative adverbs | Replace “remarkably” with the expectation and the observation that differs from it. |
| 2. Hidden actors | In “the reviews were excluded,” name the exclusion rule or decision-maker if it changes the interpretation. A passive can keep the measured quantity in view. |
| 3. Uncertainty | If the record shows only timing, replace “The update presumably caused the queue to grow” with “The queue grew after the update. Its cause is unknown.” If the source establishes a cause, state its evidence. |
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

For a comparison used to support a decision, state what changed, what stayed fixed, the object and denominator counted, and the boundary of the observation where these affect the inference. Mark a value as hypothetical when it first appears, including in an exercise stem. For timing, identify the start, end and observer of each interval. Correlating records by an identifier does not synchronize clocks. Compare durations measured on a common clock or explain how different clocks were aligned. Distinguish time per item from the elapsed wait of one person, and allow for overlapping intervals. When carrying a result to another configuration, name and recheck the assumptions that made it true.

For example, suppose 4 individual jobs each take 3 ms of device time. If a group of 4 takes 8 ms and returns all results together, the group uses 2 ms of device time per item. Each result arrives 8 ms after dispatch, plus any wait before dispatch when measuring from arrival. These are illustrative assumptions. The division answers a resource-use question. A person waiting for a result experiences the elapsed interval.

## Section headings

For a textbook section (`##`), name the concept being introduced. Prefer 1–4 words; stay under 12 words. Use a noun or noun phrase such as “Conditional probability.” Avoid full sentences, conclusions, or teaser questions as section titles. A subsection can use a concept label or a focused reader question, such as “What changes after the first draw?” Preserve existing cross-reference labels when wording changes.

## Forecasting counts and transitions

A count can help the learner keep track of cases. Use the [comparison guidance](#make-the-relationship-visible) to choose how to present them. Track the actual names back to the decisions or calculations that use them.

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

At first substantive use, identify the exact passage that supports this sentence. Give a section, figure, table or versioned link where it helps the reader find the evidence. Credit the source of a borrowed example or explanatory framing as well as reported data. Distinguish a paper from a companion post and their respective authors. Reconcile the works actually used in the prose, tables and captions with the section source callout. If the page was updated, attach the date to the event it documents. Preserve explicit preliminary or version-dependent qualifications.

Check factual matters directly: recalculate quantities, check names and units, resolve links and labels, and compare quotations against the original passage. For a prose judgment, identify the exact passage, the question the reader cannot answer, and what a repair should enable. A count or search hit can locate a candidate. For a section-level finding, also inspect the start and end of the neighboring paragraphs. Keep the original if the suggested repair changes meaning, discards a necessary condition, or makes the explanation harder to follow. Apply these checks to captions, table labels, and exercise feedback as well as paragraphs.
