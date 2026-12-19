import math


def retrieve_top_k(query_embedding, chunks, k):
    """
    Returns: ranked copies of the k most similar chunk records with scores
    """
    q_norm = math.sqrt(sum(x * x for x in query_embedding))
    scored_chunks = []
    for chunk in chunks:
        embedding = chunk["embedding"]

        dot_product = sum(
            q * c for q, c in zip(query_embedding, embedding)
        )

        c_norm = math.sqrt(sum(x * x for x in embedding))

        if q_norm == 0 or c_norm == 0:
            score = 0.0
        else:
            score = dot_product / (q_norm * c_norm)

        new_chunk = chunk.copy()
        new_chunk["score"] = score

        scored_chunks.append(new_chunk)

    scored_chunks.sort(
        key=lambda chunk: chunk["score"],
        reverse=True)

    return scored_chunks[:k]
