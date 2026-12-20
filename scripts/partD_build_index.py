import sys
from pathlib import Path

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Add project root to Python's import path.
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.retrieval_utils import load_policy_corpus

# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

CHROMA_PATH = ROOT_DIR / "chroma_store"

COLLECTION_NAME = "zomato_help_center"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 300
NORM_TOLERANCE = 1e-6


# --------------------------------------------------
# 2. Load policy documents using shared helper
# --------------------------------------------------

indexed_texts, document_ids, metadatas = load_policy_corpus()

assert len(indexed_texts) == 18

print("Loaded policy documents:", len(indexed_texts))


# --------------------------------------------------
# 3. Document length checks
# --------------------------------------------------

# Extract policy text length separately from indexed strings.
policy_lengths = [
    len(text.split(": ", 1)[1])
    for text in indexed_texts
]

indexed_lengths = [len(text) for text in indexed_texts]

print("\nDOCUMENT LENGTH CHECK")
print("Longest policy text:", max(policy_lengths))
print("Longest indexed text:", max(indexed_lengths))

assert max(policy_lengths) == 130
assert max(indexed_lengths) == 142


# --------------------------------------------------
# 4. Recursive character splitting check
# --------------------------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=0
)

# Split policy text alone.
policy_chunks = [
    splitter.split_text(text.split(": ", 1)[1])
    for text in indexed_texts
]

# Split complete indexed strings.
indexed_chunks = [
    splitter.split_text(text)
    for text in indexed_texts
]

policy_chunk_count = sum(len(chunks) for chunks in policy_chunks)
indexed_chunk_count = sum(len(chunks) for chunks in indexed_chunks)

print("\nRECURSIVE CHARACTER SPLITTER CHECK")
print("Chunk size:", CHUNK_SIZE)
print("Chunks from policy text:", policy_chunk_count)
print("Chunks from indexed text:", indexed_chunk_count)

assert all(len(chunks) == 1 for chunks in policy_chunks)
assert all(len(chunks) == 1 for chunks in indexed_chunks)

print("All 18 documents remain single chunks.")


# --------------------------------------------------
# 5. Load sentence embedding model
# --------------------------------------------------

print("\nLoading embedding model:", MODEL_NAME)

model = SentenceTransformer(MODEL_NAME)

embedding_dimension = model.get_sentence_embedding_dimension()

print("Embedding dimension:", embedding_dimension)


# --------------------------------------------------
# 6. Generate normalised document embeddings
# --------------------------------------------------

embeddings = model.encode(
    indexed_texts,
    normalize_embeddings=True,
    convert_to_numpy=True,
    show_progress_bar=True
)

print("\nEMBEDDING VALIDATION")
print("Embedding shape:", embeddings.shape)

assert embeddings.shape == (
    len(indexed_texts),
    embedding_dimension
)

embedding_norms = np.linalg.norm(embeddings, axis=1)

assert np.all(
    np.abs(embedding_norms - 1.0) <= NORM_TOLERANCE
)

print("All embedding dimensions are correct.")
print("All document vectors have unit length within 1e-6.")


# --------------------------------------------------
# 7. Create persisted ChromaDB collection
# --------------------------------------------------

client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

# Delete the old collection so every run rebuilds it.
existing_collections = [
    collection.name for collection in client.list_collections()
]

if COLLECTION_NAME in existing_collections:
    client.delete_collection(name=COLLECTION_NAME)

collection = client.create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)

collection.add(
    ids=document_ids,
    documents=indexed_texts,
    embeddings=embeddings.tolist(),
    metadatas=metadatas
)

print("\nCHROMA COLLECTION")
print("Collection name:", COLLECTION_NAME)
print("Distance metric: cosine")
print("Collection count:", collection.count())


# --------------------------------------------------
# 8. Metadata-filtered retrieval demonstration
# --------------------------------------------------

query = "When can I receive a refund for a wrong or missing item?"

# Use the same model and normalisation for the query.
query_embedding = model.encode(
    [query],
    normalize_embeddings=True,
    convert_to_numpy=True
)

assert query_embedding.shape == (1, embedding_dimension)

query_norm = np.linalg.norm(query_embedding[0])

assert abs(query_norm - 1.0) <= NORM_TOLERANCE

results = collection.query(
    query_embeddings=query_embedding.tolist(),
    n_results=3,
    where={"category": "RF"},
    include=["documents", "metadatas", "distances"]
)

print("\nMETADATA-FILTERED QUERY")
print("Query:", query)
print("Filter: category = RF")

for i in range(len(results["ids"][0])):
    distance = results["distances"][0][i]
    similarity = 1 - distance

    print(f"\nResult {i + 1}")
    print("Document ID:", results["ids"][0][i])
    print("Category:", results["metadatas"][0][i]["category"])
    print("Cosine distance:", round(distance, 6))
    print("Cosine similarity:", round(similarity, 6))
    print("Document:", results["documents"][0][i])


# --------------------------------------------------
# 9. Final checks
# --------------------------------------------------

assert collection.count() == 18

print("\nAll Part D Task 2 checks passed.")
