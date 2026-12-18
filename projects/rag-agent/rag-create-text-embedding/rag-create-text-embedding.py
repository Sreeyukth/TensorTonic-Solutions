import math

def create_chunk_embeddings(chunks, token_embeddings, attention_masks):
    result = []
    for chunk, vectors, mask in zip(chunks, token_embeddings, attention_masks):
        dim = len(vectors[0])
        mean = [0.0] * dim
        count = 0
        for vector, m in zip(vectors, mask):
            if m == 1:
                for d in range(dim):
                    mean[d] += vector[d]
                count += 1
        mean = [x / count for x in mean]
        norm = math.sqrt(sum(x * x for x in mean))
        if norm > 0:
            embedding = [x / norm for x in mean]
        else:
            embedding = [0.0] * dim
        new_chunk = chunk.copy()
        new_chunk["embedding"] = embedding
        result.append(new_chunk)
    return result    