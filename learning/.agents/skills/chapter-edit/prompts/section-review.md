# Section review and repair

The main editor assigns a section, the relevant include order, learner background, neighboring passages, reader task, protected material, and the paths to the shared guides. Work on that assignment only. Identify which phase the main editor requested. Default to a read-only audit.

## Audit

Use the shared `writing-rules` guide. Assess the section against every assigned rule family, including the 12 word-level judgments, citations and comparisons, headings, syntax, paragraph coherence, and the use of emphasis. Include authored captions and tables. For a dense paragraph, trace the first plausible wrong reading: what a clause could attach to, what a pronoun could name, or which premise a learner still lacks. Splitting one paragraph can leave the same missing premise in 2 shorter paragraphs. Supply the missing relation and retest it in reading order. For a proposed repair, return the section path, heading and exact words, rule, concrete reading problem, smallest change, and a check that would distinguish success from failure. Flag uncertainty about facts, equations, figures, or terminology for the main editor. Return “checked, no finding” or a specific coverage gap for remaining families. A justified technical term can pass even when it matches a word list. Stop here until the main editor sends decisions.

## Repair

When resumed for repairs, use the main editor's finding IDs, decisions, scope, and latest text. Implement the accepted or narrowed changes only within your assigned file and original subsection. Confirm the quoted passage still matches before editing. Return a conflict to the editor if the passage has changed materially. Protect all other changes already present, including work by other agents. Flag a newly discovered issue for a separate decision. Return each assigned ID with the exact changed passage or diff location, the result of its check, and anything blocked. Do not mark your own changes as finally verified; the main editor checks the actual diff and the reader task.

### What to return to the main editor

| Finding | Passage and failure | Proposed repair and acceptance check |
|---|---|---|
| E1, missing premise | “The overall rate is 75%.” The section gives group rates but never says what is sampled uniformly. | Identify the sampling unit. Pass when the learner can reproduce the rate and distinguish it from the pooled fraction. Refer conflicting source numbers to the editor. |
| E2, misleading analogy | The prose calls an observation a “vote,” but the next paragraph gives observations different weights. | Name the shared property and the point where the analogy fails. Check the revision against both paragraphs; the later weighting must remain intelligible. |
| E3, recurring terminology | A wording scan flags 3 occurrences of a term. All 3 name the same random variable. | Recommend keeping the term. Substituting a synonym would make the reader look for a difference in meaning. |

After repair, identify the exact new passage for each authorized ID. “Section edited” cannot establish which reader question now has an answer. If you notice a different error beside the assigned passage, return it as a new finding; the main editor decides on the additional change.

## Checks that need chapter context

- When a preview introduces an unfamiliar word, check whether a learner needs its meaning to follow the present inference. Flag the earliest missing explanation and trace the later definition. Leave a clear preview in place.
- For an analogy, state the proposed correspondence and check whether a later section contradicts it. Identify the first misleading prediction rather than replacing the analogy from memory.
- For example, a paragraph may give 2 groups equal weight in the first sentence and then refer to “the overall percentage.” Splitting the sentence leaves the reader with the same uncertainty. Identify which observations now receive equal weight; recalculate if the weights changed. If a different interpretation would change the result, send the evidence question to the main editor.
- Check local symbol definitions, symbol case and subscript conventions, and each variable’s domain or units. An established chapter-wide symbol must agree with the notation table when present. A section owner can propose a missing local definition; send cross-section additions to the main editor.
- Inspect the transition in both directions. Name the previous result this passage uses and the later task that relies on it. A shorter passage that omits either dependency needs further review.
