
import re
import math
from pathlib import Path
from collections import Counter

import chromadb
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder

from src.retrieval_utils import load_policy_corpus


# ---------------------------------------------------------
# 1. PATHS AND CONFIGURATION
# ---------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

CHROMA_PATH = ROOT_DIR / "chroma_store"
PROMPT_PATH = ROOT_DIR / "prompts" / "rag_answer.txt"

COLLECTION_NAME = "zomato_help_center"

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

CROSS_ENCODER_MODEL_NAME = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

TOP_K = 10
RRF_K = 60
CONTEXT_TOP_K = 10

BM25_K1 = 1.5
BM25_B = 0.75

RETRIEVAL_THRESHOLD = 0.25

REFUSAL_MESSAGE = (
    "I don't have information about that. Please contact support."
)


# ---------------------------------------------------------
# 2. TOKENISATION
# ---------------------------------------------------------

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


# ---------------------------------------------------------
# 3. BM25 RETRIEVER
# ---------------------------------------------------------

class BM25:

    def __init__(self, corpus, k1=BM25_K1, b=BM25_B):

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

    def retrieve(self, query, document_ids, top_k=TOP_K):

        scores = self.get_scores(
            tokenize(query)
        )

        results = []

        for doc_id, score in zip(document_ids, scores):

            if score > 0:
                results.append((doc_id, score))

        results.sort(
            key=lambda item: (-item[1], item[0])
        )

        return results[:top_k]


# ---------------------------------------------------------
# 4. RECIPROCAL RANK FUSION
# ---------------------------------------------------------

def reciprocal_rank_fusion(
    dense_ranking,
    bm25_ranking,
    k=RRF_K,
    top_k=TOP_K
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


# ---------------------------------------------------------
# 5. SUPPORT ASSISTANT
# ---------------------------------------------------------

class SupportAssistant:

    def __init__(self):

        # Load the same 18 policy documents used in Part D.
        indexed_texts, document_ids, metadatas = (
            load_policy_corpus()
        )

        assert len(indexed_texts) == 18
        assert len(document_ids) == 18

        self.documents = dict(
            zip(document_ids, indexed_texts)
        )

        self.document_ids = document_ids

        # Connect to the existing ChromaDB collection.
        client = chromadb.PersistentClient(
            path=str(CHROMA_PATH)
        )

        self.collection = client.get_collection(
            name=COLLECTION_NAME
        )

        assert self.collection.count() == 18

        # Use MPS on supported Macs; otherwise use CPU.
        self.device = (
            "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )

        # Load the same models used in Part D.
        self.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL_NAME,
            device=self.device
        )

        self.cross_encoder = CrossEncoder(
            CROSS_ENCODER_MODEL_NAME,
            device=self.device
        )

        # Build BM25 from the same indexed documents.
        tokenized_documents = [
            tokenize(text)
            for text in indexed_texts
        ]

        self.bm25 = BM25(
            tokenized_documents,
            k1=BM25_K1,
            b=BM25_B
        )

    # -----------------------------------------------------
    # 6. DENSE RETRIEVAL AND COSINE SIMILARITY
    # -----------------------------------------------------

    def get_dense_results(self, question):

        query_embedding = self.embedding_model.encode(
            [question],
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=TOP_K,
            include=["distances"]
        )

        dense_ranking = results["ids"][0]

        if not dense_ranking:
            return [], 0.0

        top_distance = float(
            results["distances"][0][0]
        )

        # The Chroma collection uses cosine distance.
        top_similarity = 1.0 - top_distance

        return dense_ranking, top_similarity

    # -----------------------------------------------------
    # 7. QUERY EXPANSION AND BEST RETRIEVAL PIPELINE
    # -----------------------------------------------------

    def retrieve_best(self, question):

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

        # Handle cancellation after food preparation has started.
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
        dense_ranking, _ = self.get_dense_results(
            expanded_question
        )

        # BM25 retrieval.
        bm25_results = self.bm25.retrieve(
            expanded_question,
            self.document_ids,
            top_k=TOP_K
        )

        bm25_ranking = [
            doc_id
            for doc_id, score in bm25_results
        ]

        # Hybrid retrieval using RRF.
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

        if not hybrid_ranking:
            return []

        # Cross-encoder reranking.
        pairs = [
            (
                expanded_question,
                self.documents[doc_id]
            )
            for doc_id in hybrid_ranking
        ]

        scores = self.cross_encoder.predict(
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

    # -----------------------------------------------------
    # 8. DETERMINISTIC EXTRACTIVE ANSWER
    # -----------------------------------------------------

    def generate_grounded_answer(
        self,
        question,
        retrieved_ids
    ):

        if not retrieved_ids:
            return REFUSAL_MESSAGE

        selected_doc_id = retrieved_ids[0]

        selected_policy = self.documents[
            selected_doc_id
        ]

        context = "\n\n".join(
            self.documents[doc_id]
            for doc_id in retrieved_ids[:CONTEXT_TOP_K]
        )

        with open(
            PROMPT_PATH,
            "r",
            encoding="utf-8"
        ) as file:
            prompt_template = file.read()

        prompt = prompt_template.format(
            context=context,
            question=question
        )

        # Part D uses a deterministic extractive stub.
        # Return the selected policy exactly as written.
        if selected_policy not in prompt:
            raise ValueError(
                "Retrieved policy is missing from the prompt."
            )

        return selected_policy

    # -----------------------------------------------------
    # 9. MAIN SUPPORT ANSWER FUNCTION
    # -----------------------------------------------------

    def ask(self, question):

        if (
            not isinstance(question, str)
            or not question.strip()
        ):
            raise ValueError(
                "Question must be a non-empty string."
            )

        # Apply the selected Part D similarity threshold
        # to the original question before retrieval.
        _, similarity = self.get_dense_results(
            question
        )

        if similarity < RETRIEVAL_THRESHOLD:

            return {
                "answer": REFUSAL_MESSAGE,
                "refused": True,
                "sources": [],
                "similarity": similarity
            }

        # Retrieve using Hybrid RRF and Cross-Encoder.
        retrieved_ids = self.retrieve_best(
            question
        )

        if not retrieved_ids:

            return {
                "answer": REFUSAL_MESSAGE,
                "refused": True,
                "sources": [],
                "similarity": similarity
            }

        answer = self.generate_grounded_answer(
            question,
            retrieved_ids
        )

        sources = [
            {
                "document_id": doc_id,
                "text": self.documents[doc_id]
            }
            for doc_id in retrieved_ids[:3]
        ]

        return {
            "answer": answer,
            "refused": False,
            "sources": sources,
            "similarity": similarity
        }
