import json

import numpy as np
import pandas as pd
from openai import OpenAI

client = OpenAI(
    api_key="ollama",
    base_url="http://localhost:11434/v1",
)


# def read_dataframe(path: str) -> pd.DataFrame:
#     """
#     Reads a file (CSV, JSON, JSONL, or Parquet) into a pandas DataFrame.
#     """
#     if path.endswith(".csv"):
#         return pd.read_csv(path)
#     elif path.endswith(".json"):
#         return pd.read_json(path)
#     elif path.endswith(".jsonl"):
#         return pd.read_json(path, lines=True)
#     elif path.endswith(".parquet"):
#         return pd.read_parquet(path)
#     else:
#         raise ValueError(f"Unsupported file format for path: {path}")


def read_dataframe(path: str) -> list[dict]:
    """
    Reads a file (CSV, JSON, JSONL, or Parquet) and returns a list of row dictionaries
    matching the DeepLearning.AI RAG course format.
    """
    if path.endswith(".csv"):
        df = pd.read_csv(path)
    elif path.endswith(".json"):
        df = pd.read_json(path)
    elif path.endswith(".jsonl"):
        df = pd.read_json(path, lines=True)
    elif path.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file format for path: {path}")

    return df.to_dict(orient="records")


def pprint(obj) -> None:
    """
    Pretty-prints dictionaries, lists, or JSON strings cleanly.
    """
    if isinstance(obj, str):
        try:
            obj = json.loads(obj)
        except json.JSONDecodeError:
            print(obj)
            return

    if isinstance(obj, (dict, list)):
        print(json.dumps(obj, indent=2, default=str))
    else:
        print(obj)


def generate_with_single_input(
    prompt: str,
    role: str = "user",
    top_p: float | None = None,
    temperature: float | None = None,
    max_tokens: int = 500,
    model: str = "llama3.2:1b",
    together_api_key: str | None = None,
    **kwargs,
) -> dict[str, str]:
    """
    Sends a single prompt to your local Ollama model and returns a dictionary
    matching the structure expected by the DeepLearning.AI notebooks.
    """
    # Force local Ollama model even if a notebook cell passes a Together AI model name
    local_model = "llama3.2:1b" if "/" in model else model

    params: dict = {
        "model": local_model,
        "messages": [{"role": role, "content": prompt}],
        "max_tokens": max_tokens,
    }
    if top_p is not None:
        params["top_p"] = top_p
    if temperature is not None:
        params["temperature"] = temperature
    params.update(kwargs)

    response = client.chat.completions.create(**params)

    return {
        "role": response.choices[0].message.role,
        "content": response.choices[0].message.content or "",
    }


def cosine_similarity(v1, array_of_vectors):
    """
    Computes cosine similarity between a 1D vector v1 and either:
    - a single 1D vector (returns a float), or
    - a 2D matrix of vectors of shape (N, D) (returns a 1D numpy array of shape (N,)).
    """
    arr1 = np.array(v1, dtype=float)
    arr2 = np.array(array_of_vectors, dtype=float)

    norm1 = np.linalg.norm(arr1)

    # Case 1: Comparing two single 1D vectors
    if arr2.ndim == 1:
        norm2 = np.linalg.norm(arr2)
        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0
        return float(np.dot(arr1, arr2) / (norm1 * norm2))

    # Case 2: Comparing a 1D vector (D,) against a 2D matrix (N, D)
    # Using arr2 @ arr1 aligns (N, D) @ (D,) -> (N,)
    norms2 = np.linalg.norm(arr2, axis=1)
    denom = norm1 * norms2
    return np.divide(arr2 @ arr1, denom, out=np.zeros_like(denom), where=denom != 0)
