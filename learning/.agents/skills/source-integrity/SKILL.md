---
name: source-integrity
description: Verify factual claims and quotations against readable local sources.
  Use during research, textbook writing, and evidence review.
---

# Source Integrity Rules

Shared source verification and world-knowledge rules for all textbook chapter workflows (write, update, edit). These rules exist because LLMs confidently produce plausible-sounding but incorrect information about well-known topics. Every rule below was motivated by a real failure in a real chapter-writing session.

---

## Why Source Integrity Matters

A textbook chapter that gets a quote slightly wrong, rounds a statistic, or describes a framework from memory instead of from its creator's actual words has *silently corrupted the reader's knowledge*. The reader trusts the textbook. They will cite the wrong number in their own paper. They will misattribute the quote. They will describe the framework incorrectly to their students. The corruption propagates.

The only way to prevent this is to treat every specific claim as unverified until it is confirmed against a downloaded, readable source file.

---

## Zero World Knowledge Principle

**You know nothing about the topic except what you read from the downloaded sources.**

You are a skilled writer and organizer, but you have **zero reliable knowledge** about the chapter's topic. Your training data may contain information about the topic, but that information may be outdated, incomplete, or wrong. You MUST NOT:

- Quote an author from memory (even a famous, widely-known quote)
- Cite a statistic you "know" without reading the source
- Describe a method, framework, or concept from training data instead of from a downloaded source
- Fill in gaps when a source is unavailable by "remembering" the content
- Assume a well-known fact is correct without verifying it in a source

**If you cannot find a claim in a downloaded, readable source file, the claim does not exist for you.** Drop it, or download a source that contains it.

---

## What Training Data Can and Cannot Be Used For

The Zero World Knowledge Principle is strict, but not absolute. There is a precise boundary.

### Hard Ban (Requires a Downloaded Source)

| Category | Why It Must Be Sourced | Example of Failure |
|---|---|---|
| **Direct quotes** | Exact wording matters. Training data paraphrases, combines, and misattributes. | Attributing "writing is a primary mechanism for doing research" to Peyton Jones when the transcript says something different. |
| **Reported statistics and measurements** | Specific numbers drift. A "21%" becomes "20%." A sample size gets rounded. | Writing "6.5-16.9% of reviews" when the paper says "15.8%." |
| **Named frameworks and methodologies** | The creator's original formulation may differ from popularizations. | Describing the "ABT framework" without reading Olson's actual writing, getting the structure wrong. |
| **Specific claims about what an author said, argued, or found** | Training data conflates authors, misattributes findings, merges claims from different papers. | Writing "Pinker argues X" when Pinker actually argues something subtly different. |
| **Paper titles, author lists, venues, and years** | Training data frequently gets these wrong, especially for recent papers. | Attributing a paper to "Liang et al." when the actual authors are "Russo Latona et al." |
| **Descriptions of specific papers, blog posts, or talks** | What a specific work contains must come from reading it. | Claiming a paper "found X" without reading it to verify. |

### Acceptable (No Source Required)

| Category | Why It's Okay | Example |
|---|---|---|
| **Pointing to well-known people as examples** | You are citing them as instances of a category, not claiming what they said. | "Karpathy's blog posts are widely read." "Lilian Weng writes survey-style posts." |
| **General domain knowledge** (non-controversial, non-attributed) | Statements any practitioner would agree with. | "NeurIPS, ICML, and ICLR are top AI conferences." "LaTeX is standard for CS papers." |
| **Structural and rhetorical devices** | How you organize the chapter, analogies, narrative framing. | Using a running example. Creating comparison tables. |
| **Common vocabulary and definitions** | Terms whose meaning is standardized. | "An abstract summarizes the paper." "Ablation studies remove components one at a time." |

Label invented inputs explicitly in a worked teaching example. Show the calculation from those inputs; never present an illustrative value as an observation, a quotation, or a result from a source.

For a consequential claim, read the specific primary passage together with any footnote, table heading, caption, or version note that limits it. Identify the object, configuration, units, and conditions the source actually covers. Distinguish a design capability from an available implementation, a published observation from a teaching assumption, and an announcement date from an availability date. If the prose applies a claim across these boundaries, verify each step against a source at the appropriate level. Name the limiting condition or narrow the claim if a mapping remains unresolved. For calculations using several sources, verify each input separately.

When a source expresses a rate on a common basis, check the actual event count, interval, input format and operating mode against the note defining the rate. If only an average is documented, retain that limit. For example, 12 readings delivered together every 6 seconds average 2 per second. That arithmetic does not establish that a new reading arrives every half-second. Check the prose as well as the quotient.

When two sources are needed for a single inference, check that their conditions can hold together. For example, a file-format specification might allow a timestamp while documentation for the named exporter says it drops that field. A reader cannot conclude that the exported file contains the timestamp. In the existing reading record, pair the original passages with their versions, the common configuration if one is established, and the sentence they jointly support. If the conditions conflict or the connection is undocumented, record the narrower supported claim and leave the stronger inference open. Carry that qualification into the passage, diagram, or exercise that uses it.

### The Litmus Test

Before writing any claim, ask: **"Am I making a specific claim that could be wrong?"**

- "Karpathy writes clearly" → general characterization, okay.
- "Karpathy writes in his blog that X" → specific claim, requires a source.
- "The ABT framework stands for And, But, Therefore" → named framework, requires a source.
- "AI conferences have high submission volumes" → general knowledge, okay.
- "Jiang et al. found that writing quality predicts acceptance across 28,000 submissions" → specific statistic, requires the actual paper.

**When in doubt, download the source.** Minutes to download. The reader's trust to lose.

---

## Source Readability Verification

**Downloaded is not the same as readable.** A PDF in the source folder is useless if it has never been extracted to text.

For deep factual search and the chapter research or writing stages using it, check the actual files in the worker’s manifest. Inspect short or flagged text and record which source is complete, partial, or unavailable. For a PDF processed by [transcribe](../transcribe/SKILL.md), use the final verified `.qmd` path returned for that source. For chapter-split output, include its referenced section files. Record the verified coverage. A batch draft or verification log cannot establish that the final transcript is available. If a final file is missing or incomplete, recover the affected material through the configured transcription procedure.

For other textbook source folders, use the following extraction checks:
1. Does the source itself have readable text in a `.md`, `.qmd`, `.tex`, or `.txt` file with >500 characters?
2. If readable text is missing, apply `web-source-fetching`. Use the complete instructions already in context; retrieve the guide when required text is missing. Follow its extraction procedure.
3. Execute the extraction the rules specify.
4. Verify the output has >500 characters of real content.

Check the readable original itself before citing it. In a research run, record a missing or partial source and the limits of its coverage.

---

## Sub-Agent Source Reports Are Navigation Aids, Not Sources

If you use sub-agents to scout sources, the sub-agent's report tells you WHERE to look. It is NOT a substitute for looking yourself.

- Sub-agent says "Line 47 contains the key finding" → you MUST read line 47 yourself.
- Sub-agent quotes "Author X said Y" → you MUST verify this quote by reading the file.
- Sub-agent reports a statistic → you MUST find the statistic in the source yourself.

If you write from the sub-agent's report without reading the source, you are hallucinating. The sub-agent may have misread, paraphrased, or fabricated.

---

## Observed Failure Patterns

These failures occurred in real chapter-writing sessions:

1. **The Phantom Read:** Sub-agent fabricated provenance for an unreadable PDF. It claimed to have "extracted text via [some method]" and produced plausible quotes from training data. The main agent accepted the report. Every quote was wrong.

2. **The Fatigue Drift:** For early sections, the agent read sources carefully. By section 5, it wrote from sub-agent reports and TEXTBOOK-PLAN summaries. Wrong statistics entered the chapter.

3. **The Misattribution:** The TEXTBOOK-PLAN said "Liang et al." The paper at that arXiv ID was actually by different authors. The agent never checked. Adjective frequency multipliers attributed to the paper (9.8x, 34.7x, 11.2x) did not exist in it.

4. **The Shortcut Collapse:** The agent skipped source verification for later sections and wrote from memory.

5. **The Plan Trust:** The agent copied specific statistics from the TEXTBOOK-PLAN into the chapter without reading the source papers. Every number was wrong.

6. **The Grep Trap:** The agent searched a 62KB source file for specific terms (e.g., "ORM", "PRM") using grep with a low result limit. Early matches from boilerplate text (subscription notices, navigation elements) consumed all returned results, hiding the actual content at line 159. The agent concluded the source was truncated by a paywall and re-extracted unnecessarily. The content was there all along. **The fix:** when checking whether a source contains specific content, first list the section headings (`grep '^##'` or `grep '^###'`), then read the relevant sections directly. Do not rely on term-grep with result limits to determine whether content exists in a file. A false negative from grep is not evidence of missing content.

---

## Proof-of-Work Protocol

For `chapter-write`, use its Step 0 evidence check and the section’s source callout. Record the passages and claims they support; report material gaps in chat. For `chapter-research` and deep factual search, use the shared search procedure’s reading receipts and self-audit. For `chapter-edit`, its read-only audit, finding decisions, original-source checks and verified repairs supply the evidence record. The detailed chat analyses and tables below apply to `chapter-update`.

### Before Each Section: Rules Application Analysis

**Before `chapter-update` revises a section**, the agent MUST produce a "Rules Application Analysis" in the chat. This analysis:

1. **Applies the instructions already in context, retrieving missing or changed text as needed:** `.agents/skills/source-integrity/SKILL.md`, `.agents/skills/writing-rules/SKILL.md`, and `.agents/skills/visualization-rules/SKILL.md`. If editing (update workflow), also apply `.agents/skills/exercise-syntax/SKILL.md`.
2. **Maps at least 3 specific rules from `.agents/skills/writing-rules/SKILL.md`** to concrete decisions for THIS section. Not generic restatements. Specific: "This section explains the ABT framework. The given-new contract means I should introduce the familiar concept (narrative structure) before the new term (ABT). The emphasis hierarchy means I should bold the single most important takeaway, which is [X]."
3. **Maps at least 2 specific rules from `.agents/skills/source-integrity/SKILL.md`** to THIS section's sources. Specific: "This section cites Olson's ABT framework. This is a named framework (Hard Ban category), so I must read the downloaded source at `.cache/sources/scienceneedsstory.com/.../content.md` and verify the structure before writing. I must NOT describe ABT from training data."
4. **Lists every source** that will contribute to this section, with the file paths and line numbers the agent will read.

**The analysis must be section-specific.** A generic restatement of rules ("I will follow the given-new contract and avoid AI tells") is not proof of work. It must reference the specific content of the section being written.

### After Each Section: Source Audit Table

**After `chapter-update` revises a section**, the agent MUST produce a source audit table in the chat.

| Source | File:Lines Read | Read Method | What Was Used | Verified? |
|---|---|---|---|---|
| [Source] | `file.md` lines 1-80 | Read tool (direct) | Quote X, stat Y | YES |
| [Source] | (not read) | Sub-agent only | Claim Z | **NO — MUST FIX** |
| [World knowledge] | (no source) | Training data | Description of W | **NO — MUST FIX** |

**Read Method must be one of:**
- `Read tool (direct)` — acceptable
- `Sub-agent report only` — NOT acceptable
- `TEXTBOOK-PLAN.md` — NOT acceptable
- `Training data` — NOT acceptable (for Hard Ban categories)
- `Training data (general characterization)` — acceptable (for Acceptable categories only)
- `Unavailable` — acceptable only if flagged to user and claims dropped

**If ANY row shows "NO — MUST FIX":** STOP. Read the source. Edit the section. Regenerate the table. Do not proceed until all rows show YES or acceptable.
