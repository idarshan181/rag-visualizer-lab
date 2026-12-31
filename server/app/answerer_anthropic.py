SYSTEM = (
    "Answer the question in two sentences, using only the numbered chunks you are given. "
    "Cite the chunks you used as [n], where n is the chunk's number. "
    "If the chunks do not contain the answer, say so."
)
MAX_TOKENS = 300  # two sentences; also bounds the cost of one call


class AnthropicAnswerer:
    def __init__(self, client, model: str):
        self.client, self.model = client, model

    def answer(self, query: str, chunks: list[tuple[int, str]]) -> str:
        context = "\n\n".join(f"[{cid}] {text}" for cid, text in chunks)
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=SYSTEM,
            thinking={"type": "disabled"},  # Haiku 5.5 thinks by default and thinking tokens count against max_tokens
            messages=[{"role": "user", "content": f"Chunks:\n\n{context}\n\nQuestion: {query}"}],
        )
        if resp.stop_reason == "refusal":  # HTTP 200 with no usable content; the service maps any raise to 502
            raise RuntimeError("the model refused to answer")
        text = "".join(b.text for b in resp.content if b.type == "text")
        if not text.strip():
            raise RuntimeError("the model returned no text")
        return text
