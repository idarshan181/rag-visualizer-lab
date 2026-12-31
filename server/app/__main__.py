import os
import sys
from pathlib import Path

import uvicorn

from .api import create_app
from .service import RagService


def build_answerer():
    if os.environ.get("ANTHROPIC_API_KEY"):
        import anthropic

        from .answerer_anthropic import AnthropicAnswerer

        model = os.environ.get("ANSWER_MODEL") or "claude-haiku-5-5"
        try:
            client = anthropic.Anthropic()
            # Anthropic() never checks the key; models.retrieve is unbilled and checks the key and the model id.
            client.models.retrieve(model)
        except Exception as e:  # fail at startup, not on the first click; never print the key
            sys.exit(f"ANTHROPIC_API_KEY is set but the Anthropic client is unusable for model {model}: "
                     f"{type(e).__name__}. Check the key, the model id and the network.")
        return AnthropicAnswerer(client, model)
    if os.environ.get("ANSWER_FAKE") == "1":
        from .fakes import FakeAnswerer

        return FakeAnswerer()
    return None  # answer step off


def build_service() -> RagService:
    answerer, max_calls = build_answerer(), int(os.environ.get("MAX_CALLS") or 20)
    if url := os.environ.get("DATABASE_URL"):
        from .embedder_fastembed import FastembedEmbedder
        from .store_pg import PgStore

        return RagService(FastembedEmbedder(os.environ.get("MODEL_CACHE_DIR", ".model-cache")), PgStore(url), answerer=answerer,
                          max_calls=max_calls)
    from .fakes import FakeEmbedder, MemoryStore

    return RagService(FakeEmbedder(), MemoryStore(), answerer=answerer, max_calls=max_calls)  # no database configured: run on fakes


def main() -> None:
    viz_dir = Path(os.environ.get("VIZ_DIR", Path(__file__).resolve().parents[2] / "viz"))
    # 8005 on the host; the Dockerfile sets PORT=8000 inside the container.
    uvicorn.run(create_app(build_service(), viz_dir), host="0.0.0.0", port=int(os.environ.get("PORT", 8005)))


if __name__ == "__main__":
    main()
