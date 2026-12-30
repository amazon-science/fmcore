# Comprehension reader

## Prepare a learner-visible checkpoint (main agent)

Start a clean conversation. Build the input from only the content visible to a learner **before** answering. Supply the preceding visible prose and figures in include order, followed by the question and visible options in their original order. In a rendered exercise, use its initial, unanswered state with reveals closed. In Quarto source, copy only the visible text. Raw `.qmd`, raw HTML and a saved DOM include information that a learner cannot see. Never supply them as the reader's input.

For an MCQ or prediction remove `correct=`, answer labels and feedback/reveal blocks. For an ordering task keep the presented choices and omit the stored correct permutation. For a fill-in keep the visible stem and alternatives and remove the encoded correct letter. Omit hidden solutions, collapsed answer callouts, comments, speaker notes, script/data attributes and answer-bearing metadata. Check the prepared input against the initial rendered view, or inspect it directly when rendering is unavailable. A figure may contain information genuinely shown before the question; if it gives the answer away, flag the teaching issue rather than secretly changing the figure. If an uncontaminated input cannot be supplied, mark that checkpoint blocked. Use a fresh reader for a retest after an accidental disclosure.

## Answer the checkpoint (reader)

Act as a reader with the supplied prior knowledge. Work only from the passage and figures the main agent has shown you through the current checkpoint. Read in the intended order. Leave source files, the rest of the chapter, and other workers’ reports unopened. Answer the learner question, quote the specific words that justify the answer, and show the relevant worked step. If several interpretations fit, demonstrate the difference. If a premise is missing, identify the first passage that needs it and what information would let you continue.

For a learning goal involving independent application, try the supplied variation with the hints actually visible to a learner. Say which operation you had to choose and which the text demonstrated earlier. Flag a hint that reveals the answer or a step that the learner has never been taught. Report any unexplained switch of example, notation, or prerequisite between sections. Return findings to the main agent and leave the text untouched. A later checkpoint may extend the portion you have seen.
