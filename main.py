import bm25s
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer

from utils import (
    cosine_similarity,
    generate_with_single_input,
    read_dataframe,
)

NEWS_DATA = read_dataframe("bbc_news.csv")


def query_news(indices):
    output = [NEWS_DATA[index] for index in indices]
    return output


# pprint(query_news([2, 5, 3]))

corpus = list(dict.fromkeys(x["title"] + " " + x["description"] for x in NEWS_DATA))

model = SentenceTransformer("BAAI/bge-base-en-v1.5")

# EMBEDDINGS = model.encode(
#     corpus,
#     batch_size=32,
#     show_progress_bar=True,
#     normalize_embeddings=True,
# )
#
# joblib.dump(EMBEDDINGS, "embeddings.joblib")
# print(f"Created and saved embeddings with shape: {EMBEDDINGS.shape}")

BM25_RETRIEVER = bm25s.BM25(corpus=corpus)

tokenized_data = bm25s.tokenize(corpus)
BM25_RETRIEVER.index(tokenized_data)


def bm25_retrieve(query: str, top_k: int = 5):
    tokenized_query = bm25s.tokenize(query)

    results, _ = BM25_RETRIEVER.retrieve(tokenized_query, k=top_k)
    results = results[0]
    top_k_indices = [corpus.index(doc) for doc in results]
    return top_k_indices


EMBEDDINGS = joblib.load("embeddings.joblib")


def semantic_search_retrieve(query, top_k=5):
    query_embedding = model.encode(query)
    similarity_scores = cosine_similarity(query_embedding, EMBEDDINGS)
    similarity_indices = np.argsort(-similarity_scores)

    top_k_indices_array = similarity_indices[:top_k]

    # casting top_k_indices_array into int
    top_k_indices = [int(x) for x in top_k_indices_array]
    return top_k_indices


def reciprocal_rank_fusion(list1, list2, top_k=5, K=60):
    rrf_score = {}

    for lst in [list1, list2]:
        for rank, item in enumerate(lst, start=1):
            if item not in rrf_score:
                rrf_score[item] = 0
            rrf_score[item] += 1 / (rank + K)

    sorted_items = sorted(rrf_score, key=lambda x: rrf_score[x], reverse=True)
    top_k_indices = [int(x) for x in sorted_items[:top_k]]
    return top_k_indices


def generate_final_prompt(query, top_k, retrieve_function=None, use_rag=True):
    prompt = query

    if not use_rag:
        return prompt

    if retrieve_function is None:
        raise ValueError("retrieve_function must be provided when use_rag is True")

    if retrieve_function.__name__ == "reciprocal_rank_fusion":
        list1 = semantic_search_retrieve(query, top_k)
        list2 = bm25_retrieve(query, top_k)

        top_k_indices = retrieve_function(list1, list2, top_k)
    else:
        top_k_indices = retrieve_function(query=query, top_k=top_k)

    relevant_documents = query_news(top_k_indices)

    formatted_documents = []

    for document in relevant_documents:
        formatted_document = (
            f"Title: {document['title']}, Description: {document['description']}, "
            f"Published at: {document['pubDate']}\nURL: {document['link']}"
        )
        formatted_documents.append(formatted_document)

    retrieve_data_formatted = "\n".join(formatted_documents)

    prompt = (
        f"Using the information provided below, try to answer the query given. "
        f"The relevant information provided is from 2022 and it should be added as your overall knowledge to answer the query, "
        f"you should not rely only on this information to answer the query, but add it to your overall knowledge."
        f"Query: {query}\n"
        f"2022 News: {retrieve_data_formatted}"
    )

    return prompt


def llm_call(query, retrieve_function=None, top_k=5, use_rag=True):

    prompt = generate_final_prompt(
        query, top_k=top_k, retrieve_function=retrieve_function, use_rag=use_rag
    )

    generated_response = generate_with_single_input(prompt)

    generated_message = generated_response["content"]

    return generated_message


query = "Explain major events in 2022."
print(llm_call(query, retrieve_function=semantic_search_retrieve))
