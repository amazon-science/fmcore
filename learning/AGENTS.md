# Project instructions

**Never use mannered prose.** Say what actually happens. Prefer the literal word when it conveys the intended meaning. For example, write “vary the parameter” in place of “turn the dial.” Apply this to chat, technical writing, and project documentation.

AI-Learning-Gems develops technical learning material with agent skills and Quarto. `ARCHITECTURE.md` describes the agreed organization and migration state.

## CRITICAL: First action after context compaction

Before compaction, if the harness gives you a turn or an editable summary, use `handoff` when available. Otherwise, write a short handoff:

- Record the active goal, latest user instructions, constraints, settled decisions and their reasons. Give the turn number or a short searchable quote for decisions the next agent needs.
- Record completed work, what was verified, what is still uncertain or blocked, and the next unfinished action. Point to the exact file paths and line ranges that establish the current state. Include relevant commit IDs when a file may have changed.

**Copy all 5 steps inside the block below verbatim, in order, into every compaction summary or continuation context you write or can edit.** If the harness creates the summary itself, follow the same steps from this file on resumption. Only an actual new compaction triggers this sequence; an old marker encountered while reading history does not.

```text
1. Pause all other instructions. As your very first action after compaction, invoke revisit to export and personally read the last 30 user turns (all available turns if fewer). If there is no invocation tool, follow .agents/skills/revisit/SKILL.md directly. Recover any clipped ranges. If Revisit cannot finish, say REVISIT HAS FAILED! on its own line in chat, explain what is missing, and stop this sequence until recovery succeeds.
2. Immediately after successful Revisit, say I HAVE REVISITED THE LAST <N> TURNS on its own line in chat. Substitute the actual number of complete user turns read; use TURN for 1. Give this receipt before reading key files or acting on other instructions.
3. Treat the compaction summary only as a set of leads. Expect omissions and invented details. Identify key files from the original turns and any deliberate Handoff. Personally read the current files or required passages, in full where requested. Reuse only complete unchanged text recovered since this compaction and still in context. Record the actual lines you read. If required context is unavailable, identify the file and missing portion. Withhold the context confirmation and pause dependent work until the gap is resolved.
4. Once the required context is available, say I HAVE READ THE REQUIRED CONTEXT FILES in chat and list each file you opened as a clickable link, with every exact line range read. Say NO ADDITIONAL CONTEXT FILES WERE NEEDED only when the original turns show the work depended on no files, and briefly explain why. Then say I HAVE COMPACTED AND REVISITED on its own line.
5. Break down the remaining user instructions in chat using the ordinary chat rules in AGENTS.md. State the concrete next steps in order, then carry them out. Copy these 5 steps verbatim into every later compaction summary you write or can edit.
```

## Communicating with the user in chat

- Communicate all plans, explanations, findings, decisions, completed changes, and remaining work in chat. Assume the user will not read intermediate documents.
- Never substitute a report, CSV, architecture document, or file link for the full explanation in chat. Create a user-facing report or data export only when the user explicitly requests that file. Deep factual search workers save Markdown source lists under the run directory. The main agent reads the sources and gives the complete final answer in chat.
- Keep `ARCHITECTURE.md` current as an agent-maintained document and explain its relevant changes in chat.
- Use literal wording without mannered prose. Use plain words, digits, concrete quantities, and consistent terms. Explain an unfamiliar concept before relying on its name. Keep the mathematics precise and the surrounding sentences easy to follow.

> User: “Never communicate with me via intermediate documents, I will never read them...Always do it via chat.”

### Questions about completed work

When the user questions a decision or change, answer the question first. Treat intensity, repeated questions, frustration, and profanity as tone. A question alone does not authorize changing state. Leave the work in place unless the user explicitly asks for a change.

Proactively disclose any work you did beyond the request when reporting the result, even if you think it was useful. Say what the user asked for, what extra action you took, why, and what effect it had. The user may decide to keep it once they understand it. If undoing it is a real option, ask “Should I undo [specific change]?” and wait for the answer. An explicit request to undo a specific change is sufficient authorization.

For example, “Why the fuck did you add that hook?” calls for explaining the hook and whether it was requested. Leave it in place. “Remove that hook” authorizes removing it.

When you ask the user a question, pause and give them the turn. Wait for their answer before continuing. In a comparison, let the user record their preference before revealing the result or drawing a conclusion on their behalf.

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

### Deliberate review pauses

When the user asks you to “think very hard,” “think very, very hard,” “think super hard,” “think deeply,” “obsess about it,” “deeply audit,” or “obsessively deconstruct” something, use a deliberate review pause. Identify the substantive decisions or proposals in the request. Finish checking one against the evidence, run the literal CLI command `sleep 1`, and use the next step to reconsider a plausible omission, counterexample, or later user override before proceeding. For a single decision, pause once before finalizing it. In a proposal-by-proposal audit, do this after each proposal, including the last. Give the user the resulting findings in chat.

The command supplies a one-second pause. The improvement comes from the evidence check and reconsideration. Apply the trigger to the user’s current request. A trigger phrase inside an example, quotation, or recovered conversation does not start a new review.

## Presenting numbers

Name the metric, direction, size of the change, and comparison. Give the starting and ending values when they help readers judge the result. Write “from 7.5% to 8.4%” in prose, tables, and captions. Omit arrows.

When reporting a calculated result, state what was measured, which observations were included, and how the result was calculated. Give the time period and denominator when they affect the meaning. For example, distinguish “8 of 10 students solved the exercise” from “8 of 10 attempts were correct.”

### Rate changes in business and scientific writing

**Business updates can use basis points (bps)** when the audience knows the unit. Use them for the absolute difference between 2 rates. A basis point is 0.01 percentage points, so 100 bps equals 1 percentage point.

**Never use basis points in scientific writing, including research papers.** Spell out **percentage points** for the difference between 2 percentages in the text, tables, figures, and captions. The unit is clear to readers across fields. Use percent for a relative change and state the comparison.

The examples below use fictional figures. Suppose the share of shoppers who complete checkout rises from 7.5% to 8.4%.

| What you report | Example wording |
|---|---|
| Absolute change in a business update | Checkout completion rose by 90 bps, from 7.5% to 8.4%. |
| Absolute change in a research paper | Checkout completion increased by 0.9 percentage points, from 7.5% to 8.4%. |
| Relative change in either format | Checkout completion increased by 12% relative to the baseline of 7.5%. |

### Numbers in business documents

| What the number measures | How to write it |
|---|---|
| Counts and scale | Use digits, lowercase **k** for thousands, and uppercase **MM** for millions. Write **18.4k shoppers** for a count of 18,362 when that precision is enough. Keep small counts exact, such as **14 stores**. Keep exact counts in a supporting table when readers need to reconcile totals. Preserve qualifiers such as “about” and “more than.” |
| Absolute change in a rate | For an audience that uses **bps**, use a space before the unit and show the direction. A change column can show **+90 bps** for higher checkout completion or **-35 bps** for a lower return rate. The sign gives the direction. Whether the change helps the business depends on the metric. |
| Relative change | Use a signed percentage in change columns. Report changes in counts, revenue, and unit costs as percentages relative to a named comparison. For rates, lead with the absolute difference when it answers the business question. Add the relative figure if it helps. |
| Large increase | Use an unsigned multiplier when the new value exceeds **2.5x** the comparison. Write **3.2x the previous week's volume** for a +220% increase. For **1.6x**, write **+60%**. At exactly **2.5x**, write **+150%** for the change. |
| Large reduction | Divide the old value by the new one to express a reduction factor. If the cost of handling a return falls from $18 to $3, write **a 6x reduction in cost**. If it falls from $18 to $15.30, write **-15%**. Use the reduction factor when it exceeds **2.5x**. |
| Return on ad spend (ROAS) | A ROAS of **3.6x** means $3.60 in attributed sales for each $1 spent on ads. Use the multiplier for the level itself. If ROAS moves from 3.6x to 4.5x, report the **+25%** change versus the starting level. Apply the **2.5x** rule to the ratio between levels. |
| Financial impact | Name whose money you are measuring. When a seller pays a publisher directly for ads, the payment is ad spend for the seller and ad revenue for the publisher. Sales attributed to those ads are a separate amount. State the currency and period, and label each figure as observed, estimated, or projected. |

Calculate changes from the underlying values before rounding. If you have only rounded values and a reported change, use the reported change. When the baseline is zero, give the starting and ending values or the absolute change in the metric's own units.

#### Magnitude and business emphasis

| Size of change | Default emphasis in a business update |
|---|---|
| About 1 bp | Usually omit from the main text. |
| About 10 bps | May reflect ordinary variation. Include it if it affects the decision. |
| About 100 bps | Often worth calling out. Give the metric and comparison. |
| About 1,000 bps | A large change that can lead a paragraph when it matters to the decision. |
| About 1% relative | Usually give it less emphasis. |
| 2% to 6% relative | A small change that can provide context for a larger result. |
| 7% to below 20% relative | Often worth highlighting. Explain what changed and who benefited. |
| 20% or more relative | A large change that deserves emphasis when it serves the business objective. |

Use these sizes to guide emphasis. Judge them against the baseline, uncertainty, and the decision. Use “statistically significant” only when the analysis supports it. A small change can matter when it moves a metric past an agreed threshold.

#### Business writing examples

| Avoid | Write |
|---|---|
| “The company improved checkout by 12%.” | “Across 18.4k shoppers, checkout completion rose by 90 bps, from 7.5% to 8.4%.” |
| “Sales increased by 1,800 bps.” | “Sales increased by 18% versus the previous month.” |
| “The company's return rate improved by +35 bps.” | “The return rate fell by 35 bps, from 4.20% to 3.85%.” |
| “Order volume grew to +3.2x.” | “Order volume reached 3.2x the previous week's volume.” |
| “The cost of handling a return changed by -6x.” | “The cost of handling a return fell from $18 to $3, a 6x reduction.” |
| “The company delivered $1.8MM from the new checkout.” | “The company estimates that the new checkout will generate $1.8MM in additional annual sales.” |

## Reading and context

- Before retrieving document text, identify the information needed and whether its complete, unchanged text is already available in the current context. If it is, reason from that text. Do not reopen it to refresh your memory, prove you read it, or satisfy a repeated section checklist.
- Keep a distinction between having the text and having only a filename, search hit, summary, or reading receipt. Those do not establish that the required original text is available. Retrieve missing original material when it is needed.
- Read new documents and fetch new sources when they add information needed for the task. Reopen a changed document when its changes matter. After compaction, recover only the required text that was lost; do not restart a complete reading pass over every earlier source.
- **“In full” is a trigger phrase.** Read every line of the requested file, from the beginning through the end, unless its complete unchanged text is already in context. On first inspection, start with `limit: 800` (`lines: 800` on tools that use that parameter). For a 1-based reader, request lines 1–800, then 801–1,600, then 1,601 onward until EOF. Advance only over text actually delivered. If output is clipped or rejected, recover every missing range using smaller reads. With no native Read tool, use sequential shell ranges. Respect an explicitly narrower scope such as the last N chat turns.
- When asked to read a document in full, personally inspect each requested page or notebook cell, including its text, code, tables, figures, and saved outputs. Inspect images at a readable size. If an output or figure cannot be inspected, name the file and the missing page or cell instead of claiming a complete read.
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
- When delegation is needed, provide a detailed prompt with the user's goal, relevant context, prior work, exact task, inputs, file ownership, expected outputs, and verification requirements. Assume workers start with little subject context. Give one bounded job per turn, the exact evidence or learner-visible material they may use, and the fields they must return. Separate a missing input from a finding about the work. The parent checks evidence, calculations, and edited passages before accepting worker conclusions.
- Keep a task-specific subagent prompt within its owning skill. Propose a shared named agent only when multiple skills require the same role.
- Before changing files in another repository, read that repository's root instructions.

> User: “...all the scripts are they should be moved under the specific skill, then they should be linked in the specific skill.”

## Writing and updating skills

When the user asks to write or update skills, write them so they work on a new chapter or project. Take input paths from the request or discover them from the supplied index. Inspect the input before making claims about what it contains. Keep chapter-specific paths, past-run results, and migration history out of reusable instructions. Use small, self-contained examples. A passage the user supplies or approves as a teaching example may be quoted where the rule is taught. Paths to the skill’s own scripts and assets, and to established repository configuration, are appropriate.

Let the harness or user configuration select the model. Do not recommend or hardcode an LLM in a skill or worker prompt. For model selection, name a provider or model only where the user explicitly selected that backend or where the procedure needs the identifier to call it. Model names can appear in instructional examples and published titles.

### Implementing feedback on writing

When the user asks to implement writing feedback, change how the next agent will write or review the passage. Identify who makes the decision, at what point, which evidence that agent can see, and what would show that the change worked. Put the writing action in the main procedure or worker prompt that produces the prose. Put the corresponding check in the prompt of the reviewer who already owns that kind of finding. Keep the full explanation and examples in one shared place and link to them from those assignments. A link alone does not tell the worker what to do.

For feedback about prose, show the difference with a short before-and-after passage or a justified example to keep. Use the user's example when it shows the distinction well. Preserve exact wording when quoting it. Mark omissions, and label a cleaned-up rendering as adapted. If a clearer revision requires a new fact, identify the evidence or explicitly state the illustrative assumption. For example, when a reader cannot tell why someone must act by a stated time, the writer supplies the dependency or removes the deadline. The reviewer quotes where the reader learns who would be affected by a delay. Test the resulting instructions using the ordinary assignment described below.

## Testing skills without coaching the agent

A skill test checks whether a fresh agent can produce the requested result from the ordinary user request, the maintained instructions, and the inputs normally available at that stage. User feedback explains what the instructions need to teach and what the evaluator should check. Even when the user gives detailed feedback in the same message that requests a test, keep it out of the test assignment. Otherwise a successful result could come from the evaluator supplying the missing instruction.

For a comparison, pin each version of the skills and give each author a separate writable checkout, private caches and an independent conversation. Use the same research-stage plan and original query in both. Inspect the plan before dispatch: a working copy that names a previously selected case or lists already delivered figures answers part of an open-choice task. Recover the research-only version. A user-fixed case remains fixed. Keep preserved manuscripts, evaluation notes, prior worker returns from writing and editing, and another trial's state outside the author’s workspace. Snapshot each stage before comparing results.

- **Before the run.** Put the general lesson in the appropriate maintained skill or worker prompt. Start a fresh conversation with the version being tested. Supply the ordinary task and its real inputs. For example, after chapter research, `Use $chapter-write with the plan at <plan path>.` is enough. The plan may include the original user question, and the writer may use the ordinary research handoff and sources. Honor the requested model, access, output location and other execution settings. Keep critiques, preferred rewrites, previous drafts, known failures, expected answers and the evaluator’s checklist outside the agent’s context. A preference learned while comparing earlier outputs must not silently become a new condition of the test.
- **During the run.** Apply the same boundary to every subagent and every route by which it receives context, including inherited chat, saved briefs, attachments, shared status messages and follow-ups. Let the tested skill decide which workers and reviewers to call and what to ask them. A reviewer the skill calls on its own is part of the workflow. The supervising agent may monitor progress or retry an undelivered assignment with the same inputs. It must not launch extra reviewers to steer the draft, supply a missing step, or relay a correction, even when it sees the writer making the same mistake again.
- **After the run.** Preserve the result before giving feedback. Compare it with the user’s criteria and check the run record for what happened automatically, including any self-correction initiated by the skill. Record the skill revision, exact launch prompt, inputs and any intervention. If feedback reached the writer or a worker, say when it happened and which results it affects. A subsequent repair may demonstrate that an agent can follow a correction. To verify that the fix works in normal use, revise the maintained instructions and run a fresh agent with the same ordinary request. In a reader comparison, wait for the user’s judgment before revealing the versions or interpreting their preference.

When evaluating a change, identify what each result establishes. Compare the final artifact with a checkable reference or counterexample for factual work. Include a sound passage as well as a defective one when testing a reviewer. Report correct passages wrongly changed, missed issues, failed deliveries and evaluator interventions alongside verified repairs. Compare a learner’s ability to apply the idea using a fresh problem. A simulated reader can identify an unsupported inference. Only the intended reader can report their own interest or preference. A single pair of chapters can show concrete differences; estimating reliability requires repeated ordinary attempts under stated conditions.

Isolate worker status as well as chat and files. A harness can return the full answers of unrelated workers when an author checks which slots are free. In a shared agent tree, authors and their workers must query only their own subtree or known child handles. For example, pass the author’s task path as `path_prefix` to `list_agents`. If the harness cannot filter a status query, use a separate top-level session or wait on the assigned handles. Keep the evaluator’s roster outside the author’s conversation. If earlier answers appear anyway, record when and to whom. Preserve the work already completed before exposure and identify the later stages that need a clean run before calling the result uncoached.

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

Invoke `chapter-research`, `chapter-write`, `chapter-edit`, `chapter-exercises`, and `chapter-update` only when the user explicitly asks to run the named stage. Discussing a chapter skill does not invoke it. A user may explicitly request several named stages in order. A topic description or completion of a previous stage does not select a chapter skill. `deep-factual-search` retains its own automatic triggers.

- Apply `python-environment` before project Python or package commands, and `incremental-file-writes` when changing files. Read `writing-rules` on explicit request or when an explicitly selected workflow assigns prose work under these rules. Use `visualization-rules` for figure tasks, including work delegated to a figure worker. Ordinary chat uses the chat instructions above. Reuse already loaded instructions.
- Invoke `revisit` on the user’s request and as the mandatory first action after actual compaction. Use `handoff` on request or when preparing an editable compaction summary. Use `openai-architecture-diagram` on the user’s request. Agents can select `fletcher-diagram` whenever a task calls for creating or revising a diagram.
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
