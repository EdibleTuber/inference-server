"""Make a fake EmbeddingsClient answer every embedding call through embed_text."""
from unittest.mock import AsyncMock


def route_to_embed_text(client):
    async def documents(texts):
        return [await client.embed_text(t) for t in texts]

    async def query(text):
        return await client.embed_text(text)

    client.embed_documents = AsyncMock(side_effect=documents)
    client.embed_query = AsyncMock(side_effect=query)
    return client
