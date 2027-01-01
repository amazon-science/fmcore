# Semantic coloring in chapter editing

The main editor owns coloring after prose repairs. Use color as a supplementary cue; terms, categories, and equations must remain understandable in grayscale and without color. Reuse established categories and choose up to 5 distinguishable colors. Check contrast against the rendered background, including themed views where applicable. Preserve meaningful emphasis already present in a term. The examples below illustrate the syntax; bold is optional.

| # | Name | Hex | WCAG Ratio | Prose Syntax | LaTeX Syntax |
|---|---|---|---|---|---|
| 1 | **Indigo** | `#4F46E5` | 6.29:1 | `[**term**]{style="color: #4F46E5;"}` | `$\textcolor{#4F46E5}{symbol}$` |
| 2 | **Emerald** | `#047857` | 5.48:1 | `[**term**]{style="color: #047857;"}` | `$\textcolor{#047857}{symbol}$` |
| 3 | **Rose** | `#E11D48` | 4.70:1 | `[**term**]{style="color: #E11D48;"}` | `$\textcolor{#E11D48}{symbol}$` |
| 4 | **Sky** | `#0369A1` | 5.93:1 | `[**term**]{style="color: #0369A1;"}` | `$\textcolor{#0369A1}{symbol}$` |
| 5 | **Amber** | `#B45309` | 5.02:1 | `[**term**]{style="color: #B45309;"}` | `$\textcolor{#B45309}{symbol}$` |
| 6 | **Purple** | `#7E22CE` | 6.98:1 | `[**term**]{style="color: #7E22CE;"}` | `$\textcolor{#7E22CE}{symbol}$` |
| 7 | **Teal** | `#0F766E` | 5.47:1 | `[**term**]{style="color: #0F766E;"}` | `$\textcolor{#0F766E}{symbol}$` |
| 8 | **Slate** | `#475569` | 7.58:1 | `[**term**]{style="color: #475569;"}` | `$\textcolor{#475569}{symbol}$` |

## Record the introductions in reading order

1. Use the index's include order and read the final chapter in that order. Record each technical name the chapter introduces, including new names for concepts, methods, and quantities, and acronyms it expands. Record the term, any introduced aliases, its first substantive introduction, the words that give it meaning, and its color category.
2. The introduction is the first passage that gives the reader enough meaning to use the term at that point. A heading, citation, or preview that only names it may come earlier. If an earlier passage needs its meaning, resolve the earlier dependency in place or flag it for the main editor. A brief working explanation in the overview counts. A definition in an explanatory caption, table, callout, or closing paragraph counts when the reader learns the term there.
3. Keep the chapter's existing color map when it fits. Use perceptually distinct colors from the shared palette for the main categories, with a maximum of 5. Assign every introduced term to a category and use that category's color. When the existing categories leave a term out, revise the grouping as needed and check all uses of the affected colors. Introduced aliases for the same concept use the same color.

## Apply color where each term is taught

- Color **every new technical term at its first substantive introduction**. There is no per-section quota. Color the term itself with `[term]{style="color: #hex;"}`, retaining meaningful emphasis already inside the span. For an acronym and its full name introduced together, use the same color for both. Use the assigned color for any later reminder that needs a visual cue.
- Preserve exercise choices, source tables, quoted text, and code. If a term needed for the chapter's explanation appears only in protected material, give it a brief introduction in ordinary prose within its subsection when the wording is supported and the edit preserves the exercise's purpose. Flag the gap if that repair would give away an answer or require crossing a subsection boundary.
- For equations, select a symbol when its category helps the reader connect an operation to the concept being taught or match it to its definition. Leave unrelated symbols plain. Use `\textcolor{#hex}{...}` where the configured math renderer supports it. When it fails, use a tested equivalent supported by that renderer, such as scoped styling on the rendered MathML and matching definition. Verify the rendered symbol, its meaning and its color. Preserve the equation's symbols and meaning. The rule to color every introduced technical term applies to its name in the explanation.

## Verify each introduction

Scan the final explanations, captions, tables, and callouts again for definitions and expansions absent from the term list. Each term's first teaching occurrence must carry the assigned color even if it was named earlier. Move existing introduction marks in editable prose from previews or out-of-date locations to the teaching occurrence. Keep later marks when they serve a specific reminder. Check the hex codes against the color map and the matching equation definitions. Open the rendered chapter when available and inspect prose and inline math. Record any missed introduction or protected placement that still requires a fix.

Compare every authored figure’s key, marks and labels with the final chapter categories. Update the editable source when a category changed, render it again, and inspect it alongside the text. Preserve the original colors in a reproduced figure and explain its key locally. Check that aliases and the whole expansion of an acronym have consistent treatment. After exercises introduce an earlier occurrence, recheck the affected learner-visible order, including feedback, and keep the explanation usable in grayscale.
