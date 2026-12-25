# Glossary

The words that the code and the documents use for speculative decoding.

**Target**: Qwen4-35B-A3B, the model whose text the reply is. Every token of a reply is the target's own choice.

**Draft**: DFlash2, the small model that guesses the target's next tokens. A poor guess costs time and never changes the text.

**Anchor**: the reply's newest token. The target has chosen it and has not read it yet. The draft guesses what follows it.

**Captures**: the values that go into the target's layers 20, 24, 28, 32 and 36 at one position, 5 x 2,048 numbers. They are all that the draft knows of the text before the anchor.

**Context**: the draft's keys and values for the last 2,048 positions before the anchor, computed from their captures.

**Lattice**: what the draft proposes. For each of the 7 positions after the anchor it holds the 16 likeliest tokens and their logits, and an edge, which is a score, for every pair of tokens at neighbouring positions.

**Verify tree**: the tokens that the target reads in one step, at most 16. Row 0 is the anchor, and every other row is a guess at what follows its parent row. The guesses come from the lattice and from prompt lookup.

**Verify step**: one pass of the target over a verify tree. It gives each row's captures and the target's own next token after the row.

**Accepted path**: the rows of a verify tree that the reply takes. It starts at the anchor and goes on for as long as a next row holds the token that the target chose, and this is not a stop token. The target's token after the last of these rows is the next anchor.

**Head start**: at temperature 0 (or `--top-k 1`), and during pure temperature or `min-p` sampling where all verify rows are sampled into `s.argmax` inside the verify command buffer, the draft's next pass is queued on the GPU right behind the verify step. The GPU then finds the accepted path itself and goes on to the next lattice without waiting for the CPU. If the CPU finds another path, the reply ends with an error.
