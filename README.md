# RAG visualizer lab

Brief 05 from my System Design Build Plan ([docs/BRIEF.md](docs/BRIEF.md)). Language: Python.

## Run

    make up      # build and start app (localhost:8005) + Postgres (localhost:5505)
    make test    # run the tests
    make dev     # run the server and page on :8005 without Docker
    make down    # stop and wipe local data

## How it works

[docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md): how retrieval works here (chunking, embeddings, pgvector search, the map), the trade-offs, and a cheat sheet.

## What this shows

A document is cut into pieces and each piece becomes 384 numbers. A question becomes numbers too, and the nearest pieces come back. To break it, ask about something the document never mentions: it still returns the nearest pieces.

## What I learned by breaking it

Not written yet. I fill this in after step 5 of [WALKTHROUGH.md](WALKTHROUGH.md).

## How this was built

I made this lab to learn the topic. I chose it and directed the work. Claude, an AI assistant, wrote the code and the docs. It is inspired by [rag-visualizer](https://github.com/DarshanGupta17/rag-visualizer).

The study notes are for me to write, not Claude: "Core rule in my own words" and the predictions in [PLAN.md](PLAN.md), and "What I learned by breaking it" above. Blank ones are still to do.

## Licence

[MIT](LICENSE).
