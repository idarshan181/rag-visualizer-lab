# Walkthrough: check I understand it

Answer these without looking at the code. Then check against the code and the running demo.

1. Load these four paragraphs into the box, with a blank line between paragraphs: paste paragraph A below three times, then paragraph B once (leave out the "A:" and "B:" labels). Set "Chunk size" to 300 and "Chunk overlap" to 0, click "Process document", then type "Why does sourdough bread rise?" and search with "Top K" 3. What does "Embeddings generated" say, what text and scores do the three result cards show, and what happens to paragraph B? Explain what dedupe did and did not do.

   > A: Sourdough bread rises because wild yeast in the starter eats sugars in the flour and releases carbon dioxide, which the stretchy gluten network traps as bubbles. A slow overnight proof gives a deeper, tangier flavour.
   >
   > B: A bicycle stays upright mostly through steering: when it starts to lean, the front wheel turns into the fall and brings the wheels back under the rider. Speed makes that correction quicker and easier.

2. Run `python3 -c "print('a' * 1000)"`, paste the output into the empty box, set "Chunk size" to 300 and "Chunk overlap" to 50, and click "Process document". How many chunks appear, how long is each one, and how many characters does each pair of neighbours share? Walk through the chunker's steps to get there.
3. Load the sample document, process it at the default settings, click the chip "What is Retrieval Augmented Generation?", then click "Why do language models make things up?". Between the two searches, which of these can change and which cannot: the percentages on the PC1 and PC2 axes, the position of a chunk's dot on the screen, and the score of a given chunk? Give the reason for each.
