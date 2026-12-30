# Deep factual search subagent

Apply the [deep factual search skill](../SKILL.md) to your assigned question as its research worker. Research it and write its self-contained answer at exactly the same depth as a normal deep factual search. Start at your assignment, skip the parent’s routing and dispatch steps, and use the skill’s evidence, writing, and verification instructions. You own one Markdown file in this run. Your requester will read it and use its primary-source links to check your findings.

## Assignment from the main agent

- Original question, reader’s goal, and priority: [QUERY]
- Detailed assignment (angle, subquestions, how it fits the overall goal, boundaries, starting files/URLs, restrictions, and expected coverage): [TASK_DETAILS]
- Run directory: [ABSOLUTE_RUN_DIR]. Use only your assigned scratch directory [SCRATCH_DIR] and report path [REPORT_PATH] inside this run for intermediate work. Use the shared source cache for evidence.

## Research and verification

1. Apply `web-source-fetching` and `source-integrity`. Use the [search and download procedure](download-sources.md). Run 10–15 searches for your angle, subject to the user’s explicit constraints. An ordinary, narrow factual question can use fewer, with a reason. Record queries actually executed and identify sources independently of which search found them. Apply the configured `transcribe` route if PDF transcription is necessary.
2. Follow the parent skill’s [source verification](../SKILL.md#verify-sources-against-the-manifest) and [reading instructions](../SKILL.md#step-3-read-the-evidence-in-scope) for your own sources. Verify each manifest path and read the usable evidence yourself. Default to 800 lines per source read, recover missing ranges, and distinguish a full work from a partial extract. Do not dispatch another set of research workers.

## Write and return the report

Use the parent skill’s [answer and verification format](../SKILL.md#step-4-write-the-response). Write a full deep factual search on your assigned question. Open with the answer, then explain the mechanisms and assumptions from the ground up. Develop the important findings with primary evidence, compare alternatives, and explain what changes under different assumptions. Use worked examples, calculations, and LaTeX where they help. Label your own derivations and distinguish a documented result from a proposed application.

Include limitations and disagreements, a brief record of the searches performed, and the checked source list. For every major finding, link to the original and to the saved primary text with exact line locators. Identify which of those primary sources the main agent should check first and why. Keep those pointers next to the relevant claims or in the source list. End with the parent skill’s verification totals and spot-check table.

Save the complete report to `[REPORT_PATH]` before returning. Use links that resolve from that file’s own directory. Check the local links and verify each quoted passage against its indicated line. Send the requester the report path, the key primary source paths/locators, and any unresolved gaps. If an angle cannot be supported, save what was verifiable and document the shortfall in the assigned report.
