---
name: exercise-syntax
description: Read and validate the existing interactive-exercise syntax when writing
  or editing textbook exercises and feedback.
---

# Exercise Syntax Rules

Exact syntax rules for the interactive exercises Quarto extension (`_extensions/exercises/`). These rules are **non-negotiable**: exercises that violate them will silently break (render as raw text, fail to submit, or crash with JS errors).

The extension uses a Lua filter that walks the Pandoc AST. Pandoc parses the markdown *before* the filter runs, so the markdown must produce the exact AST structures the filter expects.

---

## General Rules (All Exercise Types)

1. **Separate the outer exercise fences from adjacent content with a blank line.** A closing fence at the end of the file needs only one final newline.

2. **Options MUST use bullet list syntax** (`- Option text`), on consecutive lines with NO blank lines between items. Pandoc parses `- item` as a BulletList node; the Lua filter searches for BulletList. If you use standalone paragraphs, numbered paragraphs, or lettered paragraphs (like `A. text` with blank lines), Pandoc will parse them as separate Para nodes and the filter will not find the options.

```markdown
# CORRECT — consecutive bullet items, no blank lines between:
- Option text one
- Option text two
- Option text three

# WRONG — standalone paragraphs (Pandoc sees Para, not BulletList):
A. Option text one

B. Option text two

C. Option text three

# WRONG — numbered list (Pandoc sees OrderedList, not BulletList):
1. Option text one
2. Option text two
3. Option text three
```

3. **Do NOT prefix options with letter labels** in any format: `A)`, `B)`, `A.`, `B.`, `[A]`, `[B]`, etc. The Lua filter auto-assigns labels A, B, C, D based on list order. These prefixes break in different ways: `A)` triggers Pandoc's ordered list parser producing `<ol type="A">`, while `[A]` renders as literal bracket text inside the option card, duplicating the auto-assigned label.

```markdown
# CORRECT — plain text, labels auto-assigned:
- An agent uses a larger language model
- An agent has a decision procedure that controls a loop
- An agent always uses multiple tools simultaneously

# WRONG — "A)" triggers Pandoc's ordered list parser:
- A) An agent uses a larger language model
- B) An agent has a decision procedure

# ALSO WRONG — "[A]" renders as duplicate label text:
- [A] An agent uses a larger language model
- [B] An agent has a decision procedure
```

4. **The `correct` attribute uses capital letters matching the auto-assigned list order**: first item = `"A"`, second = `"B"`, third = `"C"`, fourth = `"D"`.

5. **Feedback divs are nested inside the outer exercise div.** Each feedback div must have blank lines before and after its opening/closing `:::`.

---

## MCQ (`.exercise-mcq`)

```markdown
::: {.exercise-mcq correct="B"}

Question stem text here.

- First option (auto-labeled A)
- Second option (auto-labeled B — this is the correct one)
- Third option (auto-labeled C)
- Fourth option (auto-labeled D)

::: {.feedback-correct}
Explanation shown when reader picks the correct answer.
:::

::: {.feedback-incorrect}
Explanation shown when reader picks any wrong answer.
:::

:::
```

Required nested divs: `.feedback-correct` and `.feedback-incorrect` (both mandatory).

---

## Prediction Prompt (`.exercise-predict`)

```markdown
::: {.exercise-predict correct="C"}

Prediction question placed BEFORE the surprising result.

- Intuitive-but-wrong option (A)
- Another plausible option (B)
- Correct but surprising option (C)

::: {.predict-reveal}
**The answer is C.** Explanation connecting to the concept.
:::

:::
```

Required nested div: `.predict-reveal` (exactly one).

---

## Ordering / Parsons Problem (`.exercise-order`)

```markdown
::: {.exercise-order correct="C,A,D,B"}

Arrange these steps in the correct order:

- Step text (auto-labeled A)
- Step text (auto-labeled B)
- Step text (auto-labeled C)
- Step text (auto-labeled D)

::: {.order-feedback}
**Correct order: C, A, D, B.** Explanation of why this order is necessary.
:::

:::
```

The `correct` attribute is a comma-separated list of every displayed item, each included exactly once in the correct order. Scramble the bullet list and put only the steps that belong in the sequence. The control has no way for a reader to discard an extra item.

Required nested div: `.order-feedback` (exactly one).

---

## Fill-in-the-Blank (`.exercise-fillin`)

```markdown
::: {.exercise-fillin}

Stem describing what to complete:

1. Given step one
2. Given step two
3. {B|A: Wrong option text|B: Correct option text|C: Wrong option text}
4. Given step four

::: {.fillin-feedback}
**Correct option text.** Explain why this option completes the step.
:::

:::
```

Use exactly 1 blank per fill-in exercise. Put `{CORRECT_LETTER|A: text|B: text|C: text}` inline within a numbered list item. The first element before the first `|` is the correct answer letter. The control grades one dropdown, so use separate exercises for multiple blanks.

Required nested div: `.fillin-feedback` (exactly one). Name the displayed option in feedback. The letter is an internal key and is absent from the dropdown text.

### Fill-in-the-Blank: Critical Restrictions

These restrictions exist because the Lua filter extracts the `{...|...}` pattern from plain text. Anything that interferes with the braces or pipes will break the dropdown.

1. **Do NOT wrap the `{...}` pattern in bold, italic, or any markdown formatting.**

```markdown
# CORRECT:
3. {B|A: Wrong option|B: Correct option|C: Wrong option}

# WRONG — bold wrapping hides braces from the filter:
3. **{B|A: Wrong option|B: Correct option|C: Wrong option}**
```

2. **Do NOT put LaTeX with braces on the same numbered list item as the `{...}` fill-in pattern.** LaTeX like `$x^{10}$`, `$\hat{\lambda}$`, `$\frac{a}{b}$`, or `$\pi_{ref}$` all contain braces that the filter matches before finding the fill-in pattern. **Workaround:** either (a) move the math to a different numbered step, or (b) rewrite the step using plain-English descriptions instead of inline LaTeX formulas.

```markdown
# CORRECT — math on a different step than the fill-in:
1. Compute $0.92^{10}$ to get the baseline success rate.
2. What is that rate? {B|A: 65%|B: 43%|C: 78%}

# CORRECT — plain English replacing inline LaTeX on the fill-in step:
2. Rearranging gives the reward as the log-ratio of policies, plus what term? {A|A: the partition function term|B: the KL divergence|C: the reference policy log-prob}

# WRONG — LaTeX braces on the same line as fill-in braces:
1. The rate is $0.92^{10} \approx$ {B|A: 65%|B: 43%|C: 78%}

# WRONG — LaTeX with hat/subscript braces on fill-in line:
2. Substituting: $\text{Var}(\hat{\lambda}_A - \hat{\lambda}_B) =$ {B|A: 0.076|B: 0.052|C: 0.064}
```

3. **Do NOT use `|` (pipe) characters inside the option text.** Pipes are the delimiter. If you need a pipe in option text, spell it out or use a different character.

4. **Do NOT put the `correct` attribute on the outer div.** The correct answer is encoded inside the `{LETTER|...}` syntax. The outer div should be just `::: {.exercise-fillin}` with no attributes. (The filter reads the correct answer from the `{...}` pattern, not from a div attribute.)

---

## Common Mistakes Summary

| Mistake | Symptom | Fix |
|---|---|---|
| Options as standalone paragraphs (`A. text` with blank lines) | Exercise renders as raw text, JS error `"C,A,D,B" is not valid JSON` | Use bullet list: `- text` on consecutive lines |
| Options prefixed with `A)`, `B)` | Options render as `<ol type="A">` instead of clickable cards | Remove letter prefixes; labels are auto-assigned |
| Options prefixed with `[A]`, `[B]` | Bracket-letter text appears inside option card, duplicating the auto-label | Remove bracket-letter prefixes |
| Fill-in `{...}` wrapped in `**bold**` | Dropdown doesn't appear; exercise has empty `data-correct` | Remove bold formatting from the `{...}` pattern |
| LaTeX braces on same line as fill-in `{...}` (e.g., `$\hat{\lambda}$`, `$x^{10}$`, `$\frac{a}{b}$`) | Dropdown picks up LaTeX braces instead of fill-in options | Move LaTeX to a different step, or rewrite using plain English |
| Blank lines between bullet items | Pandoc creates separate lists instead of one BulletList | Remove blank lines between `- item` lines |
