
import json
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
HELP_CENTER_PATH = ROOT_DIR / "data" / "help_center.json"


def load_policy_corpus():
    """
    Load help-center policies and prepare a consistent retrieval corpus.

    Each document is formatted as:
    ZPOL-RF-01: Refunds for wrong or missing items...
    """

    with open(HELP_CENTER_PATH, "r", encoding="utf-8") as file:
        policies = json.load(file)
        assert len(policies) == 18, "Expected exactly 18 policy documents."

        policy_ids = [policy["doc_id"] for policy in policies]

        assert len(policy_ids) == len(set(policy_ids)), (
            "Duplicate policy IDs found."
        )

    documents = []
    document_ids = []
    metadatas = []

    for policy in policies:
        doc_id = policy["doc_id"]
        text = policy["text"]

        # Keep the policy ID as part of the indexed text.
        indexed_text = f"{doc_id}: {text}"

        # Extract the two-letter category after ZPOL-.
        category = doc_id.split("-")[1][:2]

        documents.append(indexed_text)
        document_ids.append(doc_id)
        metadatas.append({"category": category})

    return documents, document_ids, metadatas
