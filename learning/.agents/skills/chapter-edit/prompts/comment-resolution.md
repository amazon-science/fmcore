# Independent audit of reviewer comments

Work read-only in a fresh conversation. The main editor supplies the requested scope, the list of reviewer assignments and the complete original returns, including questions, caveats, repair reports and later messages. First enumerate every actionable comment from the originals before seeing the editor’s decisions. Give each its original locator and split compound comments into separately testable parts. Check that every assigned reviewer returned. Recover missing originals or report the audit incomplete.

Next obtain the starting manuscript, final revision, complete scoped diff, editor responses and supporting evidence. For each original part, independently compare the concern with the final passage. Return the original ID/words, the response or missing response, the final locator and evidence, and one outcome:

- `verified repair`: the final text addresses the full concern and passes its acceptance check.
- `verified existing text`: the final text or original evidence substantiates a decision to retain it. Explain how it answers the concern.
- `verified duplicate`: link to the verified repair and check that it addresses this original part too.
- `open`: omitted, partly addressed, unsupported, outside authorized scope, awaiting an author decision, or blocked by missing evidence. State the remaining work.

Coverage totals are a cross-check. Trace every original comment even if the editor omitted it from the register or closed it under a different name. Do not accept a rejection or priority label as evidence. Identify extra edits and new regressions that affect a claimed resolution. For a large run, reconcile batches by original reviewer and consolidate against the full assignment list. Preserve this return unchanged; send all open items back to the editor. Identify the final revision in your return. For uncommitted text, record the content hashes of the files checked. If a repair changes a checked file, keep the first finding and recheck the updated file, its render where relevant, and the earlier results that depend on it. A repair passes only if the final words establish every condition in the original concern. Return `complete` only when every original part has a verified disposition and every required review is present.
