# Project instructions

AI-Learning-Gems develops technical learning material with agent skills and Quarto. `ARCHITECTURE.md` describes the agreed organization and migration state.

## Communication

- Before a substantial task, state your interpretation in 3–6 detailed bullets. Cover every requested outcome and any ambiguity that affects the work.
- Communicate all plans, explanations, findings, decisions, completed changes, and remaining work in chat. Assume the user will not read intermediate documents.
- Never substitute a report, CSV, architecture document, or file link for the full explanation in chat. Create a report or data export only when the user explicitly requests that file.
- Keep `ARCHITECTURE.md` current as an agent-maintained document and explain its relevant changes in chat.
- Use literal wording without mannered prose. Use plain words, digits, concrete quantities, and consistent terms. Explain an unfamiliar concept before relying on its name.

> User: “Never communicate with me via intermediate documents, I will never read them...Always do it via chat.”

## Reading and context

- Before retrieving document text, identify the information needed and whether its complete, unchanged text is already available in the current context. If it is, reason from that text. Do not reopen it to refresh your memory, prove you read it, or satisfy a repeated section checklist.
- Keep a distinction between having the text and having only a filename, search hit, summary, or reading receipt. Those do not establish that the required original text is available. Retrieve missing original material when it is needed.
- Read new documents and fetch new sources when they add information needed for the task. Reopen a changed document when its changes matter. After compaction, recover only the required text that was lost; do not restart a complete reading pass over every earlier source.
- On a first inspection, read the requested file in full. Use `limit: 5000` on the first native Read call and continue with offsets until every required part is read. Recover clipped output. When no native Read tool exists, use complete sequential shell reads. Respect an explicitly narrower user-requested scope, such as the last N chat turns.
- Once a document has been read, targeted follow-up reads are appropriate only for genuinely missing or changed information. Reuse quotations, definitions, decisions, and reasoning already present instead of retrieving the same passage again.
- These instructions override older skill steps requiring automatic per-section rereads or rereads solely because the agent might have forgotten. Use the text already in context to perform the section check.
- Necessary programmatic file I/O for tests, hashes, copies, patches, or Git diffs is allowed. Do not use those operations to dump unchanged document bodies back into model context unnecessarily.

Repeated retrieval wastes bandwidth and context that could hold new information. Preserve useful context for reasoning and additional sources, and never claim to have read text that was omitted or clipped.

> User: “...if the agent has already read something, like a document or something, and it is in its context Window then it should absolutely never ever reread it.”

> User: “However, if it needs additional information, you can read new documents uh or fetch them locally or whatever.”

> User: “But if it's already in the context window, then it should reason from the freaking context window.”


## Skills and delegation

- Use task-specific skills for reusable procedures and detailed guidance. Skill descriptions contain their trigger phrases and intended scope.
- Each skill owns its scripts, task-specific worker prompts, and supporting assets. Apply dependency skills when the procedure calls for them and reuse instructions already loaded.
- When delegation is needed, provide a detailed prompt with the user's goal, relevant context, prior work, exact task, inputs, file ownership, expected outputs, and verification requirements.
- Keep a task-specific subagent prompt within its owning skill. Propose a shared named agent only when multiple skills require the same role.
- Before changing files in another repository, read that repository's root instructions.

> User: “...all the scripts are they should be moved under the specific skill, then they should be linked in the specific skill.”

## Environment and changes

- Use the `ai-learning-gems` conda environment for project Python tools. Resolve its interpreter from the installed conda environment.
- Store shared sources in `.cache/sources/`, research-run state in `.deep-factual-search/<run-id>/`, and generated temporary/export files under `.cache/`. Set subprocess `TMPDIR` to the project cache.
- Keep attributed claims and quotations traceable to sources actually read. State uncertainty and missing evidence.
- Preserve local content during configuration work. Stage exact paths and inspect the staged diff before committing.
- Use `Abhishek Divekar <adivekar@utexas.edu>` for new commits in this repository.
- Verify each changed helper through its normal entry point and use the checks appropriate to the change.
- Force-push only after the user explicitly authorizes that specific push.

> User, on preservation: “Like nothing should ever be lost, okay?”

## Applying shared skills

- Apply `python-environment` before project Python or package commands, and `incremental-file-writes` when changing files. Apply `write-better` when writing or editing textbook prose. Reuse already loaded instructions.
- Invoke `revisit`, `handoff`, `fletcher-diagram`, and `openai-architecture-diagram` only when the user requests them. Their native invocation fields and Codex metadata preserve this behavior. The user's standing choice authorizes applying the Fletcher guide when a textbook task needs a new diagram; the standalone command remains manual.
- Research and textbook skills name their dependencies. Apply those skills before the relevant stage; each dependency has 1 maintained body under `.agents/skills/`.
- Tool names in migrated procedures describe capabilities. Use the active harness's equivalent file, shell, search, edit, and generic-subagent tools. A named role in a prompt does not require a globally registered custom agent. If required delegation or document isolation is unavailable, explain the limitation before dependent work.
- Root instructions and the user's later decisions override older procedure examples about rereading, reading limits, opening format, temporary paths, and report files. Do not reopen unchanged text already available in context.
- A skill's tool restrictions are instructions unless the harness actually enforces them. Do not claim that Markdown disables a tool or guarantees a security boundary.
- Preserve current mainline policy where local alternatives remain unresolved. Flag remaining conflicts involving writing style, semantic coloring, or file-write limits when they affect a task; do not replace the policy silently.


## New textbook diagrams

- Use Typst/Fletcher for newly created textbook diagrams, including concept maps and flowcharts. Apply the maintained `fletcher-diagram` guide; use `openai-architecture-diagram` only when that particular style is requested.
- Keep existing D2 diagrams, source files, and the D2 rendering extension. Do not convert old diagrams as part of unrelated edits. Python data plots and copied source figures retain their existing roles.
- Older D2 creation examples in retained procedures are legacy guidance. They do not override the Fletcher default for new work. A missing compiler or failed render is a problem to diagnose, not permission to silently switch diagram tools.

> User: “...we should stop using D2 diagrams and we should use Fletcher diagrams instead.”

> User: “I don't want to go back and change anything but like this going forward this is what I want to use”


## Commits during a turn

> User: “I want you to commit at least once between prompts if you are making changes.”

- When a user turn produces substantive changes to repository code, agent configuration, skills, scripts, or maintained documentation, create at least 1 local commit before the final reply. Commit completed, authorized work during that turn rather than carrying it uncommitted into the next user prompt.
- Read-only turns and turns that change only local caches or temporary files do not require a commit. Do not create empty commits to meet the cadence.
- Split independent features, fixes, and configuration changes into separate meaningful commits. Make multiple commits within a turn when appropriate. Keep each commit coherent and reviewable; do not mix unrelated work or split a single change artificially.
- Judge generated files by their purpose. Generated outputs intended to be maintained or distributed can belong in a commit when authorized. Do not automatically classify every generated file as temporary. Keep ignored caches, temporary outputs, and local artifacts out unless the user requests their inclusion.
- Commit only the authorized task changes. Preserve pre-existing edits and untracked content, and retain the existing exclusions for local-only skills and textbook content during configuration work unless the user changes that scope. Stage exact paths, inspect the staged diff, and run the checks appropriate to the change before committing. A local commit does not authorize a push.
