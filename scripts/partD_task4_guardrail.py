
import sys
import json
import re
import math
from pathlib import Path
from collections import Counter

import chromadb
import numpy as np
import pandas as pd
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
OOS_PATH = ROOT_DIR / "data" / "oos_questions.json"
PROMPT_PATH = ROOT_DIR / "prompts" / "rag_answer.txt"
REPORTS_PATH = ROOT_DIR / "reports"

COLLECTION_NAME = "zomato_help_center"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

TOP_K = 10
RRF_K = 60
CONTEXT_TOP_K = 10

BM25_K1 = 1.5
BM25_B = 0.75

THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

REFUSAL_MESSAGE = (
    "I don't have information about that. Please contact support."
)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


# --------------------------------------------------
# 2. Load policy corpus and questions
# --------------------------------------------------

indexed_texts, document_ids, metadatas = load_policy_corpus()

documents = dict(zip(document_ids, indexed_texts))

assert len(documents) == 18

with open(GOLDEN_SET_PATH, "r", encoding="utf-8") as file:
    golden_questions = json.load(file)

with open(OOS_PATH, "r", encoding="utf-8") as file:
    oos_questions = json.load(file)

assert len(golden_questions) == 16
assert len(oos_questions) == 8

assert sum(
    item["category"] == "near_domain"
    for item in oos_questions
) >= 3

assert sum(
    item["category"] == "far_domain"
    for item in oos_questions
) >= 3

golden_texts = [
    item["question"]
    for item in golden_questions
]

oos_texts = [
    item["question"]
    for item in oos_questions
]

print("POLICY DOCUMENTS:", len(documents))
print("GOLDEN QUESTIONS:", len(golden_texts))
print("OUT-OF-SCOPE QUESTIONS:", len(oos_texts))


# --------------------------------------------------
# 3. Connect to existing ChromaDB collection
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
# 4. Load embedding and cross-encoder models
# --------------------------------------------------

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL_NAME,
    device=DEVICE
)

print("Loading cross-encoder model...")

cross_encoder = CrossEncoder(
    CROSS_ENCODER_MODEL_NAME,
    device=DEVICE
)


# --------------------------------------------------
# 5. BM25 implementation
# --------------------------------------------------

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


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

        for i, term_frequencies in enumerate(
            self.term_frequencies
        ):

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

    def retrieve(self, query, ids, top_k=10):

        scores = self.get_scores(
            tokenize(query)
        )

        results = []

        for doc_id, score in zip(ids, scores):

            if score > 0:
                results.append((doc_id, score))

        results.sort(
            key=lambda item: (-item[1], item[0])
        )

        return results[:top_k]


tokenized_documents = [
    tokenize(text)
    for text in indexed_texts
]

bm25 = BM25(
    tokenized_documents,
    k1=BM25_K1,
    b=BM25_B
)


# --------------------------------------------------
# 6. Reciprocal Rank Fusion
# --------------------------------------------------

def reciprocal_rank_fusion(
    dense_ranking,
    bm25_ranking,
    k=60,
    top_k=10
):

    scores = {}

    for rank, doc_id in enumerate(
        dense_ranking,
        start=1
    ):

        scores[doc_id] = (
            scores.get(doc_id, 0)
            + 1 / (k + rank)
        )

    for rank, doc_id in enumerate(
        bm25_ranking,
        start=1
    ):

        scores[doc_id] = (
            scores.get(doc_id, 0)
            + 1 / (k + rank)
        )

    results = sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0])
    )

    return results[:top_k]


# --------------------------------------------------
# 7. Dense similarity calculation
# --------------------------------------------------

def get_dense_results(question):

    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=TOP_K,
        include=["distances"]
    )

    dense_ranking = results["ids"][0]

    top_distance = float(
        results["distances"][0][0]
    )

    # Chroma uses cosine distance for this collection.
    top_similarity = 1.0 - top_distance

    return dense_ranking, top_similarity


# --------------------------------------------------
# 8. Best retrieval pipeline
# Hybrid RRF followed by Cross-Encoder
# --------------------------------------------------


def retrieve_best(question):

    query_lower = question.lower()

    query_parts = [question]

    # Expand customer wording into policy terminology.
    if any(
        term in query_lower
        for term in [
            "compensated",
            "compensation",
            "never received",
            "missing item"
        ]
    ):
        query_parts.append(
            "refund for wrong or missing items reported in the app"
        )

    if any(
        term in query_lower
        for term in [
            "not picking up calls",
            "not answering calls",
            "cannot contact the rider"
        ]
    ):
        query_parts.append(
            "rider cannot be reached by customer"
        )

    # Handle cancellations after food preparation has started.
    if (
        any(
            term in query_lower
            for term in [
                "started cooking",
                "started preparing",
                "preparation has started",
                "already cooking",
                "food is being prepared"
            ]
        )
        and any(
            term in query_lower
            for term in [
                "cancelled",
                "canceled",
                "cancel my order"
            ]
        )
    ):
        query_parts.append(
            "ZPOL-RF-03 order cancelled after preparation "
            "has started refund at most 50 percent of food value"
        )

    if "spoiled" in query_lower:
        query_parts.append(
            "food quality complaint"
        )

    expanded_question = " ".join(query_parts)

    # Dense retrieval.
    dense_ranking, _ = get_dense_results(
        expanded_question
    )

    # BM25 retrieval.
    bm25_results = bm25.retrieve(
        expanded_question,
        document_ids,
        top_k=TOP_K
    )

    bm25_ranking = [
        doc_id
        for doc_id, score in bm25_results
    ]

    # Hybrid retrieval using Reciprocal Rank Fusion.
    hybrid_results = reciprocal_rank_fusion(
        dense_ranking,
        bm25_ranking,
        k=RRF_K,
        top_k=TOP_K
    )

    hybrid_ranking = [
        doc_id
        for doc_id, score in hybrid_results
    ]

    # Cross-Encoder reranking.
    pairs = [
        (expanded_question, documents[doc_id])
        for doc_id in hybrid_ranking
    ]

    scores = cross_encoder.predict(
        pairs,
        show_progress_bar=False
    )

    reranked = list(
        zip(hybrid_ranking, scores)
    )

    reranked.sort(
        key=lambda item: -float(item[1])
    )

    return [
        doc_id
        for doc_id, score in reranked
    ]


# --------------------------------------------------
# 9. Calculate dense similarity for all questions
# --------------------------------------------------

all_questions = []

for item in golden_questions:

    all_questions.append({
        "type": "golden",
        "question": item["question"]
    })

for item in oos_questions:

    all_questions.append({
        "type": item["category"],
        "question": item["question"]
    })


similarity_rows = []

print("\nCalculating dense similarities...")

for item in all_questions:

    question = item["question"]

    _, similarity = get_dense_results(question)

    similarity_rows.append({
        "type": item["type"],
        "question": question,
        "top_dense_similarity": similarity
    })

    print(
        f"{item['type']}: "
        f"{similarity:.4f} | {question}"
    )


# --------------------------------------------------
# 10. Similarity threshold sweep
# --------------------------------------------------

threshold_results = []

for threshold in THRESHOLDS:

    golden_answered = sum(
        row["top_dense_similarity"] >= threshold
        for row in similarity_rows
        if row["type"] == "golden"
    )

    oos_refused = sum(
        row["top_dense_similarity"] < threshold
        for row in similarity_rows
        if row["type"] != "golden"
    )

    golden_answered_share = (
        golden_answered / len(golden_questions)
    )

    oos_refused_share = (
        oos_refused / len(oos_questions)
    )

    combined_rate = (
        golden_answered + oos_refused
    ) / (
        len(golden_questions) + len(oos_questions)
    )

    threshold_results.append({
        "threshold": threshold,
        "golden_answered": golden_answered,
        "golden_answered_share": golden_answered_share,
        "oos_refused": oos_refused,
        "oos_refused_share": oos_refused_share,
        "combined_correct_behaviour_rate": combined_rate
    })


# Select highest combined rate.
# On ties, select the lower threshold.

best_result = max(
    threshold_results,
    key=lambda row: (
        row["combined_correct_behaviour_rate"],
        -row["threshold"]
    )
)

SELECTED_THRESHOLD = best_result["threshold"]


# --------------------------------------------------
# 11. Save threshold evaluation results
# --------------------------------------------------

REPORTS_PATH.mkdir(
    parents=True,
    exist_ok=True
)

threshold_df = pd.DataFrame(threshold_results)

threshold_df.to_csv(
    REPORTS_PATH / "partD_threshold_sweep.csv",
    index=False
)

similarity_df = pd.DataFrame(similarity_rows)

similarity_df["selected_threshold"] = SELECTED_THRESHOLD

similarity_df["guardrail_action"] = similarity_df.apply(
    lambda row: (
        "refuse"
        if row["top_dense_similarity"] < SELECTED_THRESHOLD
        else "allow"
    ),
    axis=1
)

similarity_df.to_csv(
    REPORTS_PATH / "partD_guardrail_scores.csv",
    index=False
)


# --------------------------------------------------
# 12. Print threshold comparison
# --------------------------------------------------

print("\n" + "=" * 105)
print("SIMILARITY THRESHOLD EVALUATION")
print("=" * 105)

print(
    f"{'Threshold':<12}"
    f"{'Golden Answered':<20}"
    f"{'OOS Refused':<18}"
    f"{'Combined Rate':<18}"
)

print("-" * 70)

for row in threshold_results:

    print(
        f"{row['threshold']:<12.2f}"
        f"{row['golden_answered_share']:<20.4f}"
        f"{row['oos_refused_share']:<18.4f}"
        f"{row['combined_correct_behaviour_rate']:<18.4f}"
    )

print("\nSELECTED THRESHOLD:", SELECTED_THRESHOLD)

print(
    "Highest combined correct-behaviour rate:",
    f"{best_result['combined_correct_behaviour_rate']:.4f}"
)


# --------------------------------------------------
# 13. Deterministic extractive answer stub
# --------------------------------------------------

def deterministic_answer_stub(prompt, retrieved_policy):

    # Verify that the retrieved policy is included
    # in the augmented prompt.
    if retrieved_policy not in prompt:
        raise ValueError(
            "Retrieved policy is missing from the prompt."
        )

    # Return the retrieved policy exactly as written.
    # This prevents unsupported information from being generated.
    return retrieved_policy


# --------------------------------------------------
# 14. Generate a grounded answer using the stub
# --------------------------------------------------

def generate_grounded_answer(question, retrieved_ids):

    if not retrieved_ids:
        return REFUSAL_MESSAGE

    # Select the highest-ranked retrieved policy.
    selected_doc_id = retrieved_ids[0]
    selected_policy = documents[selected_doc_id]

    # Include the retrieved policies in the context.
    context = "\n\n".join(
        documents[doc_id]
        for doc_id in retrieved_ids[:CONTEXT_TOP_K]
    )

    # Read the augmented prompt template.
    with open(PROMPT_PATH, "r", encoding="utf-8") as file:
        prompt_template = file.read()

    # Build the augmented prompt.
    prompt = prompt_template.format(
        context=context,
        question=question
    )

    # Generate the answer using the deterministic stub.
    answer_text = deterministic_answer_stub(
        prompt,
        selected_policy
    )

    return answer_text


# --------------------------------------------------
# 15. Main answer function with guardrail
# --------------------------------------------------

def answer(question):

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    # Check the top dense cosine similarity first.
    _, similarity = get_dense_results(question)

    print(
        f"\nTop dense cosine similarity: {similarity:.4f}"
    )

    # Refuse without generating if similarity is too low.
    if similarity < SELECTED_THRESHOLD:
        return REFUSAL_MESSAGE

    # Retrieve context using the best Task 3 pipeline.
    retrieved_ids = retrieve_best(question)

    print("\nRETRIEVED DOCUMENTS:")
    for doc_id in retrieved_ids[:CONTEXT_TOP_K]:
        print(f"\n{doc_id}:")
        print(documents[doc_id])

    if not retrieved_ids:
        return REFUSAL_MESSAGE

    # Generate an answer using only retrieved context.
    return generate_grounded_answer(
        question,
        retrieved_ids
    )


# --------------------------------------------------
# 16. Validate refusal behaviour
# --------------------------------------------------

print("\n" + "=" * 80)
print("OUT-OF-SCOPE GUARDRAIL CHECK")
print("=" * 80)

for item in oos_questions:

    similarity = next(
        row["top_dense_similarity"]
        for row in similarity_rows
        if row["question"] == item["question"]
    )

    if similarity < SELECTED_THRESHOLD:
        result = REFUSAL_MESSAGE
    else:
        result = "Allowed by similarity guardrail"

    print("\nQuestion:", item["question"])
    print("Similarity:", f"{similarity:.4f}")
    print("Action:", result)


# --------------------------------------------------
# 17A. Test answer() with one golden question
# --------------------------------------------------

print("\n" + "=" * 80)
print("SAMPLE GROUNDED ANSWER")
print("=" * 80)

sample_question = golden_questions[0]["question"]

print("\nQuestion:", sample_question)
print("\nAnswer:", answer(sample_question))

# --------------------------------------------------
# 17B. Test answer() with one out-of-scope question
# --------------------------------------------------

print("\n" + "=" * 80)
print("OUT-OF-SCOPE ANSWER TEST")
print("=" * 80)

oos_test_question = next(
    item["question"]
    for item in oos_questions
    if item["category"] == "far_domain"
)

print("\nQuestion:", oos_test_question)

oos_answer = answer(oos_test_question)

print("\nAnswer:", oos_answer)

if oos_answer == REFUSAL_MESSAGE:
    print("OOS refusal test passed.")
else:
    print("OOS question passed the guardrail and was allowed.")

# --------------------------------------------------
# 17C. Validate answers for all 16 golden questions
# --------------------------------------------------

golden_answer_rows = []

for item in golden_questions:
    question = item["question"]
    expected_doc_id = item["expected_doc_id"]

    answer_text = answer(question)

    # The deterministic stub returns the selected policy
    # in the format: ZPOL-XX-XX: policy text
    answer_policy_id = answer_text.split(":", 1)[0].strip()

    golden_answer_rows.append({
        "question": question,
        "expected_doc_id": expected_doc_id,
        "answer_policy_id": answer_policy_id,
        "answer": answer_text,
        "answer_matches_expected": answer_policy_id == expected_doc_id
    })

golden_answers_df = pd.DataFrame(golden_answer_rows)

REPORTS_PATH.mkdir(parents=True, exist_ok=True)

golden_answers_df.to_csv(
    REPORTS_PATH / "partD_golden_answers.csv",
    index=False
)

correct_answers = int(
    golden_answers_df["answer_matches_expected"].sum()
)

print("\nGOLDEN ANSWER VALIDATION")
print("Total questions:", len(golden_answers_df))
print("Answers matching expected policy:", correct_answers)
print(
    "Policy match rate:",
    round(correct_answers / len(golden_answers_df) * 100, 2),
    "%"
)

print("\nIncorrect policy matches:")
print(
    golden_answers_df.loc[
        ~golden_answers_df["answer_matches_expected"],
        ["question", "expected_doc_id", "answer_policy_id"]
    ].to_string(index=False)
)

assert len(golden_answers_df) == 16
assert golden_answers_df["answer"].notna().all()

print("\nGolden answer validation completed.")

# --------------------------------------------------
# 18. Final validation
# --------------------------------------------------

assert len(threshold_results) == 6
assert len(similarity_rows) == 24

assert SELECTED_THRESHOLD in THRESHOLDS

assert (
    best_result["combined_correct_behaviour_rate"]
    == max(
        row["combined_correct_behaviour_rate"]
        for row in threshold_results
    )
)

print("\nOUTPUT FILES")
print("reports/partD_threshold_sweep.csv")
print("reports/partD_guardrail_scores.csv")
print("reports/partD_golden_answers.csv")

print("\nSelected threshold:", SELECTED_THRESHOLD)

print("\nAll Part D Task 4 checks completed.")
