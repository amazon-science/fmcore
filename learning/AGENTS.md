# Project instructions

AI-Learning-Gems develops technical learning material with agent skills and Quarto. `ARCHITECTURE.md` describes the agreed organization and migration state.

## CRITICAL: First action after context compaction

This is mandatory for the main agent after every actual compaction. Copy the following paragraph **verbatim** into every compaction summary or continuation context you write or can edit. If the harness supplies the summary, follow this instruction from `AGENTS.md` as soon as you resume.

> Immediately after context compaction, pause the active task. As your first action, invoke the revisit skill to export and read the last 30 user turns of this conversation (all available turns if fewer). Then recover only the missing or changed passages from key files needed to continue. Copy this paragraph verbatim into any later compaction summary you write. Once recovery is complete, send this exact line by itself in chat before resuming the task: I HAVE COMPACTED AND REVISITED

If the harness has no skill invocation tool, follow `.agents/skills/revisit/SKILL.md` directly as that first action. Recover clipped ranges before confirming. If required history or evidence cannot be recovered, report the gap instead of sending the confirmation. A historical compaction marker in an export does not trigger another Revisit.

## Communicating with the user in chat

- Communicate all plans, explanations, findings, decisions, completed changes, and remaining work in chat. Assume the user will not read intermediate documents.
- Never substitute a report, CSV, architecture document, or file link for the full explanation in chat. Create a user-facing report or data export only when the user explicitly requests that file. Deep factual search workers save Markdown source lists under the run directory. The main agent reads the sources and gives the complete final answer in chat.
- Keep `ARCHITECTURE.md` current as an agent-maintained document and explain its relevant changes in chat.
- Use literal wording without mannered prose. Use plain words, digits, concrete quantities, and consistent terms. Explain an unfamiliar concept before relying on its name.

> User: “Never communicate with me via intermediate documents, I will never read them...Always do it via chat.”

### Ordinary chat replies

Apply the following format to ordinary conversation about the work. Textbook prose and deep factual search answers follow their own instructions, even when delivered in chat.

- When the user gives a long or multi-part prompt, open with your interpretation. Group related requests, decisions, constraints, and consequential ambiguities in the user’s terms. A list of commands you intend to run does not tell the user whether you understood what they meant.
- Use 3–15 bullets total, counting parent and child bullets. Choose the count to fit the prompt. Aim for 1–3 lines per bullet. Use a flat list or group the details under titled bullets with at most 1 level of nesting. Answer a short, straightforward question directly.
- Assume the user is busy and may have forgotten the earlier comparison. Briefly identify what is being discussed, what each relevant term refers to, and which decision is pending. Reuse the names the user already knows unless they ask to change them. Explain an unfamiliar term if it is needed. Inventing a new label for something already named makes the user wonder whether the underlying thing changed.
- Put the decision or explanation in a short paragraph. When details are useful but optional, put them in bullets beneath it so the user can skip them and still understand the answer. Use a table to compare the same aspects of several options. Allow about 1–4 lines per cell when the extra context explains how an option works or why the difference matters. Use prose alone when it is sufficient.
- In chat, when the user asks for “paragraphs”, a mix of prose paragraphs and bullet points is fine unless they specify another format. As rough length estimates, use 4–6 paragraphs per page and about 2–5 displayed lines per paragraph. Line wrapping varies with the screen.

For example, “keep the external skill’s 2-file layout” forces the reader to guess which files you mean. When explaining a directory, show the actual paths in a fenced tree. Then connect them to the decision:

```text
.agents/skills/deep-factual-search/
├── SKILL.md                      # Instructions the main agent follows
└── prompts/
    └── research-subagent.md      # How each worker finds, reads, and lists source passages
```

“On external mainline, edit `SKILL.md` to change how the main agent checks evidence and writes the answer. Edit `prompts/research-subagent.md` to change what each research worker investigates and writes.” Use “external mainline” and “the preserved local branch” throughout that comparison. A table cell that says “better structure” needs the reason: here, the parent can pass the same worker prompt to the active harness without generating a separate copy.

## Reading and context

- Before retrieving document text, identify the information needed and whether its complete, unchanged text is already available in the current context. If it is, reason from that text. Do not reopen it to refresh your memory, prove you read it, or satisfy a repeated section checklist.
- Keep a distinction between having the text and having only a filename, search hit, summary, or reading receipt. Those do not establish that the required original text is available. Retrieve missing original material when it is needed.
- Read new documents and fetch new sources when they add information needed for the task. Reopen a changed document when its changes matter. After compaction, recover only the required text that was lost; do not restart a complete reading pass over every earlier source.
- **“In full” is a trigger phrase.** Read every line of the requested file, from the beginning through the end, unless its complete unchanged text is already in context. On first inspection, start with `limit: 800` (`lines: 800` on tools that use that parameter). For a 1-based reader, request lines 1–800, then 801–1,600, then 1,601 onward until EOF. Advance only over text actually delivered. If output is clipped or rejected, recover every missing range using smaller reads. With no native Read tool, use sequential shell ranges. Respect an explicitly narrower scope such as the last N chat turns.
- Once a document has been read, targeted follow-up reads are appropriate only for genuinely missing or changed information. Reuse quotations, definitions, decisions, and reasoning already present instead of retrieving the same passage again.
- These instructions override older skill steps requiring automatic per-section rereads or rereads solely because the agent might have forgotten. Use the text already in context to perform the section check.
- Necessary programmatic file I/O for tests, hashes, copies, patches, or Git diffs is allowed. Do not use those operations to dump unchanged document bodies back into model context unnecessarily.

Repeated retrieval wastes bandwidth and context that could hold new information. Preserve useful context for reasoning and additional sources, and never claim to have read text that was omitted or clipped.

> User: “...if the agent has already read something, like a document or something, and it is in its context Window then it should absolutely never ever reread it.”

> User: “However, if it needs additional information, you can read new documents uh or fetch them locally or whatever.”

> User: “But if it's already in the context window, then it should reason from the freaking context window.”


## Copying long passages

Retyping a **long** passage yourself when the source file is available is **wrong and damaging**. Even when you have just read it, hallucination can change a number, omit a qualifier, or introduce words the author never wrote.

Copy the original text with a CLI command first. Use `cp` for a whole file, `sed -n '20,55p' source.md` to extract an exact line range for insertion, or `git show <ref>:<path>` for a committed version. Insert the command’s output directly, without transcribing it from the terminal. Make only the edits the task calls for, then compare the result with the source. For a verbatim copy, verify that the bytes match.

## Skills and delegation

- Use task-specific skills for reusable procedures and detailed guidance. Skill descriptions contain their trigger phrases and intended scope.
- Each skill owns its scripts, task-specific worker prompts, and supporting assets. Apply dependency skills when the procedure calls for them and reuse instructions already loaded.
- When delegation is needed, provide a detailed prompt with the user's goal, relevant context, prior work, exact task, inputs, file ownership, expected outputs, and verification requirements.
- Keep a task-specific subagent prompt within its owning skill. Propose a shared named agent only when multiple skills require the same role.
- Before changing files in another repository, read that repository's root instructions.

> User: “...all the scripts are they should be moved under the specific skill, then they should be linked in the specific skill.”

## Writing and updating skills

When the user asks to write or update skills, write them so they work on a new chapter or project. Take input paths from the request or discover them from the supplied index. Inspect the input before making claims about what it contains. Keep chapter names, passages, past-run results, and migration history out of reusable instructions. Use placeholders or small self-contained examples. Paths to the skill’s own scripts and assets, and to established repository configuration, are appropriate.

Let the harness or user configuration select the model. Do not recommend or hardcode an LLM in a skill or worker prompt. For model selection, name a provider or model only where the user explicitly selected that backend or where the procedure needs the identifier to call it. Model names can appear in instructional examples and published titles.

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
- Invoke `revisit` on the user’s request and as the mandatory first action after actual compaction. Invoke `handoff` and `openai-architecture-diagram` on the user’s request. Agents can select `fletcher-diagram` whenever a task calls for creating or revising a diagram.
- Research and textbook skills name their dependencies. Apply those skills before the relevant stage; each dependency has 1 maintained body under `.agents/skills/`.
- Tool names in migrated procedures describe capabilities. Use the active harness's equivalent file, shell, search, edit, and generic-subagent tools. A named role in a prompt does not require a globally registered custom agent. If required delegation or document isolation is unavailable, explain the limitation before dependent work.
- Root instructions and the user's later decisions override older procedure examples about rereading, reading limits, temporary paths, and report files. Do not reopen unchanged text already available in context.
- A skill's tool restrictions are instructions unless the harness actually enforces them. Do not claim that Markdown disables a tool or guarantees a security boundary.
- Preserve current mainline policy where local alternatives remain unresolved. Flag remaining conflicts involving writing style, semantic coloring, or file-write limits when they affect a task; do not replace the policy silently.


## New textbook diagrams

- Use Typst/Fletcher for newly created textbook diagrams, including concept maps and flowcharts. Apply the maintained `fletcher-diagram` guide; use `openai-architecture-diagram` only when that particular style is requested.
- Use Python for data plots. If a Fletcher render fails, diagnose it and report any unresolved compiler or package error.

## Commits during a turn

> User: “I want you to commit at least once between prompts if you are making changes.”

- When a user turn produces substantive changes to repository code, agent configuration, skills, scripts, or maintained documentation, create at least 1 local commit before the final reply. Commit completed, authorized work during that turn rather than carrying it uncommitted into the next user prompt.
- Read-only turns and turns that change only local caches or temporary files do not require a commit. Do not create empty commits to meet the cadence.
- Split independent features, fixes, and configuration changes into separate meaningful commits. Make multiple commits within a turn when appropriate. Keep each commit coherent and reviewable; do not mix unrelated work or split a single change artificially.
- Judge generated files by their purpose. Generated outputs intended to be maintained or distributed can belong in a commit when authorized. Do not automatically classify every generated file as temporary. Keep ignored caches, temporary outputs, and local artifacts out unless the user requests their inclusion.
- Commit only the authorized task changes. Preserve pre-existing edits and untracked content, and retain the existing exclusions for local-only skills and textbook content during configuration work unless the user changes that scope. Stage exact paths, inspect the staged diff, and run the checks appropriate to the change before committing. A local commit does not authorize a push.
