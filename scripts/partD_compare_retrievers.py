
import sys
import json
import re
import math
from pathlib import Path
from collections import Counter

import chromadb
import numpy as np
import torch

from sentence_transformers import SentenceTransformer, CrossEncoder


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.retrieval_utils import load_policy_corpus


CHROMA_PATH = ROOT_DIR / "chroma_store"
GOLDEN_SET_PATH = ROOT_DIR / "data" / "golden_set.json"
REPORTS_PATH = ROOT_DIR / "reports"

COLLECTION_NAME = "zomato_help_center"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

TOP_K = 10
RRF_K = 60

BM25_K1 = 1.5
BM25_B = 0.75

NORM_TOLERANCE = 1e-6


# --------------------------------------------------
# 2. Load policy corpus and golden questions
# --------------------------------------------------

indexed_texts, document_ids, metadatas = load_policy_corpus()

assert len(indexed_texts) == 18
assert len(document_ids) == 18

documents = dict(zip(document_ids, indexed_texts))

with open(GOLDEN_SET_PATH, "r", encoding="utf-8") as file:
    golden_questions = json.load(file)

assert len(golden_questions) == 16

questions = [item["question"] for item in golden_questions]
expected_ids = [item["expected_doc_id"] for item in golden_questions]

assert all(doc_id in documents for doc_id in expected_ids)

print("POLICY DOCUMENTS:", len(documents))
print("GOLDEN QUESTIONS:", len(golden_questions))


# --------------------------------------------------
# 3. Connect to the existing ChromaDB collection
# --------------------------------------------------

client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = client.get_collection(
    name=COLLECTION_NAME
)

assert collection.count() == 18

print("\nChromaDB collection:", COLLECTION_NAME)
print("Collection count:", collection.count())


# --------------------------------------------------
# 4. Load the embedding model
# --------------------------------------------------

device = "mps" if torch.backends.mps.is_available() else "cpu"

print("\nLoading embedding model:", EMBEDDING_MODEL_NAME)

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL_NAME,
    device=device
)

embedding_dimension = embedding_model.get_sentence_embedding_dimension()

print("Embedding dimension:", embedding_dimension)


# --------------------------------------------------
# 5. Dense retrieval using cosine similarity
# --------------------------------------------------

print("\nRunning dense retrieval...")

query_embeddings = embedding_model.encode(
    questions,
    normalize_embeddings=True,
    convert_to_numpy=True,
    show_progress_bar=True
)

assert query_embeddings.shape == (
    16,
    embedding_dimension
)

query_norms = np.linalg.norm(query_embeddings, axis=1)

assert np.all(
    np.abs(query_norms - 1.0) <= NORM_TOLERANCE
)

dense_results = collection.query(
    query_embeddings=query_embeddings.tolist(),
    n_results=TOP_K,
    include=["distances"]
)

dense_rankings = []

for i in range(len(questions)):
    ranking = dense_results["ids"][i]
    dense_rankings.append(ranking)


# --------------------------------------------------
# 6. BM25 tokenisation
# --------------------------------------------------

def tokenize(text):
    """
    Split text into lowercase letter-and-digit tokens.

    Example:
    ZPOL-GC-04 becomes:
    ['zpol', 'gc', '04']
    """

    return re.findall(r"[a-z0-9]+", text.lower())


tokenized_documents = [
    tokenize(text)
    for text in indexed_texts
]


# --------------------------------------------------
# 7. BM25 implementation
# --------------------------------------------------

class BM25:

    def __init__(self, corpus, k1=1.5, b=0.75):

        self.corpus = corpus
        self.k1 = k1
        self.b = b

        self.N = len(corpus)

        self.document_lengths = [
            len(document)
            for document in corpus
        ]

        self.average_document_length = (
            sum(self.document_lengths) / self.N
        )

        self.term_frequencies = [
            Counter(document)
            for document in corpus
        ]

        self.document_frequencies = Counter()

        for document in corpus:
            for term in set(document):
                self.document_frequencies[term] += 1

        self.idf = {}

        for term, frequency in self.document_frequencies.items():

            self.idf[term] = math.log(
                1 + (
                    self.N - frequency + 0.5
                ) / (
                    frequency + 0.5
                )
            )

    def get_scores(self, query):

        query_terms = set(query)

        scores = []

        for i, term_frequencies in enumerate(self.term_frequencies):

            document_length = self.document_lengths[i]

            score = 0.0

            for term in query_terms:

                frequency = term_frequencies.get(term, 0)

                if frequency == 0:
                    continue

                numerator = (
                    self.idf[term]
                    * frequency
                    * (self.k1 + 1)
                )

                denominator = (
                    frequency
                    + self.k1
                    * (
                        1 - self.b
                        + self.b
                        * document_length
                        / self.average_document_length
                    )
                )

                score += numerator / denominator

            scores.append(score)

        return scores

    def retrieve(self, query, document_ids, top_k=10):

        query_tokens = tokenize(query)

        scores = self.get_scores(query_tokens)

        scored_documents = []

        for doc_id, score in zip(document_ids, scores):

            # Only return documents with positive BM25 scores.
            if score > 0:
                scored_documents.append((doc_id, score))

        scored_documents.sort(
            key=lambda item: (-item[1], item[0])
        )

        return scored_documents[:top_k]


bm25 = BM25(
    tokenized_documents,
    k1=BM25_K1,
    b=BM25_B
)


# --------------------------------------------------
# 8. Run BM25 retrieval for all questions
# --------------------------------------------------

print("\nRunning BM25 retrieval...")

bm25_rankings = []

bm25_scores_by_question = []

for question in questions:

    results = bm25.retrieve(
        question,
        document_ids,
        top_k=TOP_K
    )

    ranking = [
        doc_id
        for doc_id, score in results
    ]

    bm25_rankings.append(ranking)

    bm25_scores_by_question.append(
        dict(results)
    )


# --------------------------------------------------
# 9. Hybrid retrieval using Reciprocal Rank Fusion
# --------------------------------------------------

def reciprocal_rank_fusion(
    dense_ranking,
    bm25_ranking,
    k=60,
    top_k=10
):

    rrf_scores = {}

    for rank, doc_id in enumerate(dense_ranking, start=1):

        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0)
            + 1 / (k + rank)
        )

    for rank, doc_id in enumerate(bm25_ranking, start=1):

        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0)
            + 1 / (k + rank)
        )

    ranked_documents = sorted(
        rrf_scores.items(),
        key=lambda item: (-item[1], item[0])
    )

    return ranked_documents[:top_k]


print("\nRunning hybrid RRF retrieval...")

hybrid_rankings = []

hybrid_scores_by_question = []

for i in range(len(questions)):

    results = reciprocal_rank_fusion(
        dense_rankings[i],
        bm25_rankings[i],
        k=RRF_K,
        top_k=TOP_K
    )

    hybrid_rankings.append(
        [doc_id for doc_id, score in results]
    )

    hybrid_scores_by_question.append(
        dict(results)
    )


# --------------------------------------------------
# 10. Cross-encoder reranking
# --------------------------------------------------

print("\nLoading cross-encoder:", CROSS_ENCODER_MODEL_NAME)

cross_encoder = CrossEncoder(
    CROSS_ENCODER_MODEL_NAME,
    device=device
)

print("Running cross-encoder reranking...")

cross_encoder_rankings = []

cross_encoder_scores_by_question = []

for i, question in enumerate(questions):

    candidates = hybrid_rankings[i]

    pairs = [
        (question, documents[doc_id])
        for doc_id in candidates
    ]

    scores = cross_encoder.predict(
        pairs,
        show_progress_bar=False
    )

    scored_candidates = list(
        zip(candidates, scores)
    )

    # Higher cross-encoder scores indicate stronger relevance.
    scored_candidates.sort(
        key=lambda item: -float(item[1])
    )

    cross_encoder_rankings.append(
        [doc_id for doc_id, score in scored_candidates]
    )

    cross_encoder_scores_by_question.append(
        {
            doc_id: float(score)
            for doc_id, score in scored_candidates
        }
    )


# --------------------------------------------------
# 11. Calculate expected document ranks
# --------------------------------------------------

def get_expected_rank(ranking, expected_doc_id):

    if expected_doc_id in ranking:
        return ranking.index(expected_doc_id) + 1

    return "miss"


rankings_by_retriever = {
    "Dense": dense_rankings,
    "BM25": bm25_rankings,
    "Hybrid_RRF": hybrid_rankings,
    "Cross_Encoder": cross_encoder_rankings
}


rank_rows = []

for i, question in enumerate(questions):

    row = {
        "question": question,
        "expected_doc_id": expected_ids[i]
    }

    for retriever_name, rankings in rankings_by_retriever.items():

        row[retriever_name] = get_expected_rank(
            rankings[i],
            expected_ids[i]
        )

    rank_rows.append(row)


# --------------------------------------------------
# 12. Calculate Hit Rate@3 and MRR
# --------------------------------------------------

metrics = []

for retriever_name in rankings_by_retriever:

    ranks = [
        row[retriever_name]
        for row in rank_rows
    ]

    hits_at_3 = sum(
        isinstance(rank, int) and rank <= 3
        for rank in ranks
    )

    reciprocal_ranks = [
        1 / rank if isinstance(rank, int) else 0
        for rank in ranks
    ]

    hit_rate_at_3 = hits_at_3 / len(golden_questions)

    mean_reciprocal_rank = (
        sum(reciprocal_ranks) / len(golden_questions)
    )

    metrics.append({
        "retriever": retriever_name,
        "hit_rate_at_3": hit_rate_at_3,
        "mrr": mean_reciprocal_rank
    })


# --------------------------------------------------
# 13. Print 16-question rank table
# --------------------------------------------------

print("\n" + "=" * 100)
print("EXPECTED DOCUMENT RANKS")
print("=" * 100)

print(
    f"{'No.':<5}"
    f"{'Expected ID':<18}"
    f"{'Dense':<12}"
    f"{'BM25':<12}"
    f"{'Hybrid RRF':<15}"
    f"{'Cross-Encoder':<15}"
)

print("-" * 100)

for i, row in enumerate(rank_rows, start=1):

    print(
        f"{i:<5}"
        f"{row['expected_doc_id']:<18}"
        f"{str(row['Dense']):<12}"
        f"{str(row['BM25']):<12}"
        f"{str(row['Hybrid_RRF']):<15}"
        f"{str(row['Cross_Encoder']):<15}"
    )


# --------------------------------------------------
# 14. Print retrieval metrics
# --------------------------------------------------

print("\n" + "=" * 70)
print("RETRIEVAL METRICS")
print("=" * 70)

print(
    f"{'Retriever':<20}"
    f"{'Hit Rate@3':<20}"
    f"{'MRR':<15}"
)

print("-" * 55)

for metric in metrics:

    print(
        f"{metric['retriever']:<20}"
        f"{metric['hit_rate_at_3']:.4f}"
        f"{'':<14}"
        f"{metric['mrr']:.4f}"
    )


# --------------------------------------------------
# 15. Print failure-analysis evidence
# --------------------------------------------------

print("\n" + "=" * 100)
print("FAILURE ANALYSIS EVIDENCE")
print("=" * 100)

for i, row in enumerate(rank_rows):

    ranks = [
        row[name]
        for name in rankings_by_retriever
    ]

    if any(
        rank == "miss" or (isinstance(rank, int) and rank > 3)
        for rank in ranks
    ):

        print(f"\nQuestion: {row['question']}")
        print("Expected document:", row["expected_doc_id"])

        for retriever_name, rankings in rankings_by_retriever.items():

            print(
                f"{retriever_name}: "
                f"expected rank = {row[retriever_name]}, "
                f"top 3 = {rankings[i][:3]}"
            )

        print(
            "Expected policy:",
            documents[row["expected_doc_id"]]
        )


# --------------------------------------------------
# 16. Save report outputs
# --------------------------------------------------

REPORTS_PATH.mkdir(
    parents=True,
    exist_ok=True
)

import pandas as pd

rank_df = pd.DataFrame(rank_rows)

rank_df.to_csv(
    REPORTS_PATH / "partD_retrieval_ranks.csv",
    index=False
)

metrics_df = pd.DataFrame(metrics)

metrics_df.to_csv(
    REPORTS_PATH / "partD_retrieval_metrics.csv",
    index=False
)


# --------------------------------------------------
# 17. Final validation
# --------------------------------------------------

assert len(rank_rows) == 16
assert len(metrics) == 4

assert all(
    0 <= metric["hit_rate_at_3"] <= 1
    for metric in metrics
)

assert all(
    0 <= metric["mrr"] <= 1
    for metric in metrics
)

print("\nOUTPUT FILES")
print("reports/partD_retrieval_ranks.csv")
print("reports/partD_retrieval_metrics.csv")

print("\nAll Part D Task 3 retrieval checks completed.")

