# Project instructions

AI-Learning-Gems develops technical learning material with agent skills and Quarto. `ARCHITECTURE.md` describes the agreed organization and migration state.

## Communication

- Before a substantial task, state your interpretation in 3–6 detailed bullets. Cover every requested outcome and any ambiguity that affects the work.
- Put analysis, findings, comparisons, and decisions in chat. Create a report or data export only when the user explicitly requests that file.
- Keep `ARCHITECTURE.md` current as an agent-maintained document and explain its relevant changes in chat.
- Use plain words, digits, concrete quantities, and consistent terms. Explain an unfamiliar concept before relying on its name.

## Reading and context

- Reason from document text and tool results already available in the current context. Never reread an unchanged document whose required text is still present there.
- Read new documents or retrieve new sources when additional information is needed. Reopen a document when it changed, required text was omitted, or compaction removed the needed text.
- On a first inspection, read the requested file in full. Recover any clipped output before relying on the file. Follow the user's scope and file-reading instructions.
- After compaction, recover only the missing context needed to continue. Preserve settled decisions.

## Skills and delegation

- Use task-specific skills for reusable procedures and detailed guidance. Skill descriptions contain their trigger phrases and intended scope.
- Each skill owns its scripts, task-specific worker prompts, and supporting assets. Apply dependency skills when the procedure calls for them and reuse instructions already loaded.
- When delegation is needed, provide a detailed prompt with the user's goal, relevant context, prior work, exact task, inputs, file ownership, expected outputs, and verification requirements.
- Keep a task-specific subagent prompt within its owning skill. Propose a shared named agent only when multiple skills require the same role.
- Before changing files in another repository, read that repository's root instructions.

## Environment and changes

- Use the `ai-learning-gems` conda environment for project Python tools. Resolve its interpreter from the installed conda environment.
- Store shared sources in `.cache/sources/`, research-run state in `.deep-factual-search/<run-id>/`, and generated temporary/export files under `.cache/`. Set subprocess `TMPDIR` to the project cache.
- Keep attributed claims and quotations traceable to sources actually read. State uncertainty and missing evidence.
- Preserve local content during configuration work. Stage exact paths and inspect the staged diff before committing.
- Use `Abhishek Divekar <adivekar@utexas.edu>` for new commits in this repository.
- Verify each changed helper through its normal entry point and use the checks appropriate to the change.
- Force-push only after the user explicitly authorizes that specific push.
