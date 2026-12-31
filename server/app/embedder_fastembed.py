import logging
import threading

from fastembed import TextEmbedding


class FastembedEmbedder:
    name = "BAAI/bge-small-en-v1.5"
    dimensions = 384

    def __init__(self, cache_dir: str):
        self._model = None
        # Load in the background: the first run downloads about 65 MB and the page should open meanwhile.
        threading.Thread(target=self._load, args=(cache_dir,), daemon=True).start()

    def _load(self, cache_dir: str) -> None:
        try:
            self._model = TextEmbedding(self.name, cache_dir=cache_dir)
        except Exception:  # no retry: ready() stays False and a container restart is the recovery
            logging.getLogger(__name__).exception("Embedding model failed to load")

    def ready(self) -> bool:
        return self._model is not None

    def embed(self, texts: list[str]) -> list[list[float]]:
        # embed(), not query_embed(): the service adds the query prefix itself.
        return [v.tolist() for v in self._model.embed(texts)]
