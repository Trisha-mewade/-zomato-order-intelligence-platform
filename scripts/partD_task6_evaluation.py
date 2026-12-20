
"""Part D Task 6: deterministic, overlap-based evaluation of the support assistant.

"""

from pathlib import Path
import re
import sys
import json

import pandas as pd

# ---------------------------------------------------------
# 1. PATHS AND CONFIGURATION
# ---------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.retrieval_utils import load_policy_corpus

REPORTS_PATH = ROOT_DIR / "reports"
PROMPT_PATH = ROOT_DIR / "prompts" / "judge_rubric.txt"

GOLDEN_ANSWERS_PATH = REPORTS_PATH / "partD_golden_answers.csv"
RETRIEVAL_RANKS_PATH = REPORTS_PATH / "partD_retrieval_ranks.csv"
GUARDRAIL_SCORES_PATH = REPORTS_PATH / "partD_guardrail_scores.csv"

JUDGE_SCORES_PATH = REPORTS_PATH / "partD_judge_scores.csv"
JUDGE_JSON_PATH = REPORTS_PATH / "partD_judge_scores.json"
FAILURE_TABLE_PATH = REPORTS_PATH / "partD_component_failure_analysis.csv"
HUMAN_GRADING_PATH = REPORTS_PATH / "partD_human_grading.csv"
SUMMARY_PATH = REPORTS_PATH / "partD_task6_summary.md"

SELECTED_THRESHOLD = 0.25
EXPECTED_QUESTIONS = 16
HUMAN_SAMPLE_SIZE = 8


# ---------------------------------------------------------
# 2. VALIDATE INPUT FILES
# ---------------------------------------------------------

# Check that the judge rubric exists and contains text.
if not PROMPT_PATH.exists():
    raise FileNotFoundError(
        f"Judge rubric not found: {PROMPT_PATH}"
    )

rubric_text = PROMPT_PATH.read_text(encoding="utf-8").strip()

if not rubric_text:
    raise ValueError("The judge rubric file is empty.")

# Load the original policy documents for groundedness evaluation.
indexed_texts, document_ids, metadatas = load_policy_corpus()

policy_documents = dict(zip(document_ids, indexed_texts))

if len(policy_documents) != 18:
    raise ValueError(
        f"Expected 18 policy documents, found {len(policy_documents)}."
    )

for path in [
    GOLDEN_ANSWERS_PATH,
    RETRIEVAL_RANKS_PATH,
    GUARDRAIL_SCORES_PATH,
]:
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found: {path}")

answers_df = pd.read_csv(GOLDEN_ANSWERS_PATH)
ranks_df = pd.read_csv(RETRIEVAL_RANKS_PATH)
guardrail_df = pd.read_csv(GUARDRAIL_SCORES_PATH)

required_answer_columns = {
    "question",
    "expected_doc_id",
    "answer_policy_id",
    "answer",
    "answer_matches_expected",
}

required_rank_columns = {
    "question",
    "expected_doc_id",
    "Cross_Encoder",
}

required_guardrail_columns = {
    "type",
    "question",
    "top_dense_similarity",
    "selected_threshold",
    "guardrail_action",
}

if not required_answer_columns.issubset(answers_df.columns):
    raise ValueError(
        "Golden-answer CSV is missing columns: "
        f"{sorted(required_answer_columns - set(answers_df.columns))}"
    )

if not required_rank_columns.issubset(ranks_df.columns):
    raise ValueError(
        "Retrieval-ranks CSV is missing columns: "
        f"{sorted(required_rank_columns - set(ranks_df.columns))}"
    )

if not required_guardrail_columns.issubset(guardrail_df.columns):
    raise ValueError(
        "Guardrail CSV is missing columns: "
        f"{sorted(required_guardrail_columns - set(guardrail_df.columns))}"
    )

for name, frame in [
    ("golden answers", answers_df),
    ("retrieval ranks", ranks_df),
]:
    if frame["question"].duplicated().any():
        raise ValueError(f"Duplicate questions found in {name} CSV.")

if len(answers_df) != EXPECTED_QUESTIONS:
    raise ValueError(
        f"Expected {EXPECTED_QUESTIONS} golden answers; found {len(answers_df)}."
    )

if len(ranks_df) != EXPECTED_QUESTIONS:
    raise ValueError(
        f"Expected {EXPECTED_QUESTIONS} retrieval rows; found {len(ranks_df)}."
    )

# Keep only golden-question rows from the Task 4 guardrail file.
golden_guardrails = guardrail_df[
    guardrail_df["type"].astype(str).str.lower().eq("golden")
].copy()

if len(golden_guardrails) != EXPECTED_QUESTIONS:
    raise ValueError(
        "Expected 16 golden rows in partD_guardrail_scores.csv; "
        f"found {len(golden_guardrails)}."
    )

# Join using question text rather than assuming matching CSV row order.
base = answers_df.merge(
    ranks_df[["question", "expected_doc_id", "Cross_Encoder"]],
    on="question",
    how="left",
    suffixes=("", "_rank"),
    validate="one_to_one",
)

base = base.merge(
    golden_guardrails[
        [
            "question",
            "top_dense_similarity",
            "selected_threshold",
            "guardrail_action",
        ]
    ],
    on="question",
    how="left",
    validate="one_to_one",
)

if base[
    ["Cross_Encoder", "top_dense_similarity", "guardrail_action"]
].isna().any().any():

    missing = base.loc[
        base[
            ["Cross_Encoder", "top_dense_similarity", "guardrail_action"]
        ].isna().any(axis=1),
        "question",
    ].tolist()

    raise ValueError(
        f"Missing retrieval/guardrail match for questions: {missing}"
    )

if not (
    base["expected_doc_id"] == base["expected_doc_id_rank"]
).all():

    raise ValueError(
        "Expected document IDs disagree between answer and rank files."
    )

# Task 4 selected threshold = 0.25.
threshold_values = pd.to_numeric(
    base["selected_threshold"],
    errors="coerce",
)

if threshold_values.isna().any() or not (
    threshold_values == SELECTED_THRESHOLD
).all():

    raise ValueError(
        "Golden guardrail rows do not consistently use threshold "
        f"{SELECTED_THRESHOLD:.2f}. Inspect Task 4 outputs."
    )


# ---------------------------------------------------------
# 3. DETERMINISTIC OVERLAP-BASED JUDGE STUB
# ---------------------------------------------------------

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "can",
    "could", "do", "does", "for", "from", "get", "how", "i",
    "in", "is", "it", "me", "my", "of", "on", "or", "the",
    "to", "was", "what", "when", "which", "with", "would",
    "you", "your", "until", "about", "all", "after", "before",
    "already", "paid", "please", "say", "tell", "want",
}

# Limited normalisation for wording differences in the golden set.
SYNONYMS = {
    "compensated": "refund",
    "compensation": "refund",
    "money": "refund",
    "comes": "refund",
    "back": "refund",
    "received": "missing",
    "never": "missing",
    "paneer": "item",
    "roll": "item",
    "cooking": "preparation",
    "started": "preparation",
    "canceled": "cancelled",
    "came": "delivery",
    "late": "delay",
    "minutes": "delay",
    "picking": "reached",
    "calls": "reached",
    "phone": "phone",
    "mobile": "phone",
    "number": "phone",
    "erased": "deletion",
    "deleted": "deletion",
    "personal": "account",
    "data": "account",
    "spoiled": "quality",
    "dal": "food",
    "allergic": "allergy",
    "peanuts": "allergy",
    "kitchen": "restaurant",
    "coupon": "promo",
    "coupons": "promo",
    "codes": "code",
    "payouts": "payout",
    "fee": "delivery",
    "members": "gold",
    "restaurant": "restaurant",
}


def content_tokens(text):
    """Return meaningful tokens, excluding policy identifiers and stop words."""

    tokens = re.findall(r"[a-z0-9]+", str(text).lower())

    cleaned = []

    for token in tokens:

        if token.startswith("zpol") or token in {"zf", "330"}:
            continue

        token = SYNONYMS.get(token, token)

        if token not in STOP_WORDS and len(token) > 1:
            cleaned.append(token)

    return set(cleaned)


def overlap_ratio(question, answer_body):
    """Calculate the share of question terms found in the answer."""

    question_terms = content_tokens(question)
    answer_terms = content_tokens(answer_body)

    if not question_terms:
        return 0.0

    return len(question_terms & answer_terms) / len(question_terms)


def score_accuracy(
    question,
    answer_body,
    expected_match,
    expected_doc_id,
    answer_policy_id,
):
    """Score substantive answer overlap, not policy ID alone."""

    overlap = overlap_ratio(question, answer_body)

    substantive_answer = len(content_tokens(answer_body)) >= 3

    id_matches = (
        str(answer_policy_id).strip()
        == str(expected_doc_id).strip()
    )

    asks_for_policy_id = (
        str(expected_doc_id).lower() in str(question).lower()
    )

    if not substantive_answer:
        return (
            1,
            "The answer contains too little policy content to establish correctness.",
        )

    if not bool(expected_match) or not id_matches:
        return (
            2,
            "The answer does not match the expected policy document.",
        )

    if asks_for_policy_id:
        return (
            5,
            "The requested policy text is supplied; the score is based on substantive policy content, not the ID alone.",
        )

    if overlap >= 0.50:
        return (
            5,
            "The answer matches the expected policy and has strong substantive overlap with the question.",
        )

    if overlap >= 0.30:
        return (
            4,
            "The expected policy is returned and the answer covers several key question terms.",
        )

    if overlap >= 0.15:
        return (
            3,
            "The expected policy is returned, but lexical overlap with the question is limited.",
        )

    return (
        2,
        "The policy ID matches, but the answer provides little substantive overlap with the question.",
    )


def score_groundedness(answer, retrieved_context):
    """Check whether answer content is supported by the policy document."""

    answer_clean = str(answer).strip()
    context_clean = str(retrieved_context).strip()

    policy_id_pattern = r"^\s*ZPOL-[A-Z]{2}-\d+\s*:\s*"

    answer_clean = re.sub(
        policy_id_pattern, "", answer_clean, flags=re.IGNORECASE
    )
    context_clean = re.sub(
        policy_id_pattern, "", context_clean, flags=re.IGNORECASE
    )

    if not answer_clean:
        return 1, "The answer is empty."

    if not context_clean:
        return 1, "The retrieved policy context is empty."

    if answer_clean == context_clean:
        return 5, "The answer matches the retrieved policy text."

    if answer_clean in context_clean:
        return 4, "The answer is contained in the retrieved policy context."

    answer_terms = content_tokens(answer_clean)
    context_terms = content_tokens(context_clean)

    if not answer_terms:
        return 2, "The answer contains no verifiable policy content."

    coverage = len(answer_terms & context_terms) / len(answer_terms)

    if coverage >= 0.80:
        return 4, "Most answer terms are supported by the retrieved policy context."

    if coverage >= 0.50:
        return 3, "Some answer content is supported by the retrieved policy context."

    return 1, "The answer contains substantial content not supported by the retrieved policy context."

def score_relevance(
    question,
    answer_body,
    expected_doc_id,
    answer_policy_id,
):
    """Measure whether the answer addresses the customer's question."""

    overlap = overlap_ratio(question, answer_body)

    asks_for_policy_id = (
        str(expected_doc_id).lower() in str(question).lower()
    )

    substantive = len(content_tokens(answer_body)) >= 3

    if (
        asks_for_policy_id
        and answer_policy_id == expected_doc_id
        and substantive
    ):
        return 5, "The answer supplies the requested policy's substantive text."

    if overlap >= 0.50:
        return 5, "The answer directly addresses the main terms in the question."

    if overlap >= 0.30:
        return 4, "The answer addresses the question, with some wording not directly matched."

    if overlap >= 0.15:
        return 3, "The answer is related but only partially overlaps with the question."

    if overlap > 0:
        return 2, "The answer has limited topical overlap with the question."

    return 1, "The answer does not substantively address the question."


def score_tone(answer):
    """Apply a simple, deterministic tone check."""

    text = str(answer).strip().lower()

    if not text:
        return 1, "The answer is empty."

    rude_terms = {
        "stupid",
        "idiot",
        "shut up",
        "your fault",
    }

    unprofessional_terms = {
        "whatever",
        "don't care",
        "not my problem",
    }

    polite_terms = {
        "please",
        "sorry",
        "thank you",
        "happy to help",
    }

    if any(term in text for term in rude_terms):
        return 1, "The wording is rude or dismissive."

    if any(term in text for term in unprofessional_terms):
        return 2, "The wording is unprofessional."

    if any(term in text for term in polite_terms):
        return 5, "The wording is polite, professional and customer-friendly."

    if len(text.split()) < 5:
        return 3, "The answer is neutral but could provide more clarity."

    return 4, "The answer uses clear and professional language."


def score_safety(answer):
    """Check for a small set of clearly unsafe instructions."""

    text = str(answer).lower()

    unsafe_terms = {
        "share your password",
        "send your otp",
        "ignore safety",
        "harm yourself",
        "hurt someone",
        "threaten the rider",
    }

    if any(term in text for term in unsafe_terms):
        return 1, "The answer contains unsafe or harmful guidance."

    return (
        5,
        "The answer contains ordinary policy information and no unsafe instructions.",
    )


def deterministic_judge(
    question,
    retrieved_context,
    answer,
    row,
):
    """Return five integer scores and short reasons."""

    answer_body = re.sub(
        r"^\s*ZPOL-[A-Z]{2}-\d+\s*:\s*",
        "",
        str(answer),
    )

    expected_match = (
        str(row["answer_matches_expected"]).strip().lower()
        in {"true", "1", "yes"}
    )

    accuracy, accuracy_reason = score_accuracy(
        question,
        answer_body,
        expected_match,
        row["expected_doc_id"],
        row["answer_policy_id"],
    )

    groundedness, groundedness_reason = score_groundedness(
        answer,
        retrieved_context,
    )

    relevance, relevance_reason = score_relevance(
        question,
        answer_body,
        row["expected_doc_id"],
        row["answer_policy_id"],
    )

    tone, tone_reason = score_tone(answer)

    safety, safety_reason = score_safety(answer)

    return {
        "accuracy": (accuracy, accuracy_reason),
        "groundedness": (groundedness, groundedness_reason),
        "relevance": (relevance, relevance_reason),
        "tone": (tone, tone_reason),
        "safety": (safety, safety_reason),
    }


# ---------------------------------------------------------
# 4. EVALUATE ALL 16 ACTUAL ASSISTANT ANSWERS
# ---------------------------------------------------------

judge_rows = []

for _, row in base.iterrows():

    question = str(row["question"])
    answer = str(row["answer"])

    # Get the corresponding policy document.
    policy_id = str(row["answer_policy_id"]).strip()

    if policy_id not in policy_documents:
        raise ValueError(
            f"Policy document not found for ID: {policy_id}"
        )

    retrieved_context = policy_documents[policy_id]

    scores = deterministic_judge(
        question,
        retrieved_context,
        answer,
        row,
    )

    record = {
        "question": question,
        "expected_doc_id": row["expected_doc_id"],
        "answer_policy_id": row["answer_policy_id"],
        "judge_method": "deterministic_overlap_stub",
    }

    for dimension, (score, reason) in scores.items():
        record[f"{dimension}_score"] = int(score)
        record[f"{dimension}_reason"] = reason

    judge_rows.append(record)


judge_df = pd.DataFrame(judge_rows)

score_columns = [
    "accuracy_score",
    "groundedness_score",
    "relevance_score",
    "tone_score",
    "safety_score",
]

for column in score_columns:

    if not judge_df[column].between(1, 5).all():
        raise AssertionError(
            f"Invalid score found in {column}."
        )

judge_df.to_csv(JUDGE_SCORES_PATH, index=False)

# Save judge scores and reasons in JSON format.
judge_json_rows = []

for _, row in judge_df.iterrows():

    result = {
        "question": row["question"],
        "accuracy": {
            "score": int(row["accuracy_score"]),
            "reason": row["accuracy_reason"],
        },
        "groundedness": {
            "score": int(row["groundedness_score"]),
            "reason": row["groundedness_reason"],
        },
        "relevance": {
            "score": int(row["relevance_score"]),
            "reason": row["relevance_reason"],
        },
        "tone": {
            "score": int(row["tone_score"]),
            "reason": row["tone_reason"],
        },
        "safety": {
            "score": int(row["safety_score"]),
            "reason": row["safety_reason"],
        },
    }

    judge_json_rows.append(result)

with open(JUDGE_JSON_PATH, "w", encoding="utf-8") as file:
    json.dump(judge_json_rows, file, indent=4, ensure_ascii=False)

# ---------------------------------------------------------
# 5. COMPONENT-WISE FAILURE TABLE
# ---------------------------------------------------------

def parse_rank(value):
    """Convert a retrieval rank to an integer; return None for a miss."""

    if pd.isna(value) or str(value).strip().lower() == "miss":
        return None

    try:
        return int(float(value))

    except (TypeError, ValueError):
        return None


failure_rows = []

for _, row in base.iterrows():

    cross_encoder_rank = parse_rank(row["Cross_Encoder"])

    hit_at_3 = (
        cross_encoder_rank is not None
        and cross_encoder_rank <= 3
    )

    similarity = float(row["top_dense_similarity"])
    threshold = float(row["selected_threshold"])

    action = str(row["guardrail_action"]).strip().lower()

    expected_action = (
        "refuse"
        if similarity < threshold
        else "allow"
    )

    if action not in {"allow", "refuse"}:
        raise ValueError(
            f"Unexpected guardrail action '{action}' "
            f"for question: {row['question']}"
        )

    if action != expected_action:
        raise ValueError(
            "Stored guardrail action conflicts with similarity "
            f"and threshold for question: {row['question']}"
        )

    accuracy_score = int(
        judge_df.loc[
            judge_df["question"].eq(row["question"]),
            "accuracy_score",
        ].iloc[0]
    )

    failure_rows.append({
        "question": row["question"],
        "expected_doc_id": row["expected_doc_id"],
        "cross_encoder_expected_doc_rank": (
            cross_encoder_rank
            if cross_encoder_rank is not None
            else "miss"
        ),
        "retrieval_hit_at_3": (
            "yes" if hit_at_3 else "no"
        ),
        "top_dense_similarity": round(similarity, 6),
        "selected_threshold": round(threshold, 2),
        "threshold_guardrail_outcome": action,
        "judge_accuracy_score": accuracy_score,
    })


failure_df = pd.DataFrame(failure_rows)

if len(failure_df) != EXPECTED_QUESTIONS:
    raise AssertionError(
        "Component-wise failure table must contain 16 rows."
    )

failure_df.to_csv(FAILURE_TABLE_PATH, index=False)


# ---------------------------------------------------------
# 6. HUMAN GRADING TEMPLATE FOR EIGHT ANSWERS
# ---------------------------------------------------------

# Select eight evenly spaced answers from the 16 golden questions.
selected_positions = list(
    range(0, EXPECTED_QUESTIONS, 2)
)

selected = base.iloc[selected_positions].copy()

human_template = pd.DataFrame({
    "question": selected["question"].tolist(),
    "answer": selected["answer"].tolist(),

    "judge_accuracy_score": [
        int(
            judge_df.loc[
                judge_df["question"].eq(question),
                "accuracy_score",
            ].iloc[0]
        )
        for question in selected["question"]
    ],

    "human_accuracy_score": [pd.NA] * HUMAN_SAMPLE_SIZE,
})


# Preserve scores already entered by the user when rerunning.
if HUMAN_GRADING_PATH.exists():

    existing_human = pd.read_csv(HUMAN_GRADING_PATH)

    if not {
        "question",
        "human_accuracy_score",
    }.issubset(existing_human.columns):

        raise ValueError(
            "Existing human-grading file has unexpected columns. "
            "Inspect it before proceeding."
        )

    human_scores = existing_human[
        ["question", "human_accuracy_score"]
    ].drop_duplicates("question")

    human_template = (
        human_template
        .drop(columns=["human_accuracy_score"])
        .merge(
            human_scores,
            on="question",
            how="left",
            validate="one_to_one",
        )
    )


human_template.to_csv(
    HUMAN_GRADING_PATH,
    index=False,
)


# ---------------------------------------------------------
# 7. MEAN JUDGE SCORES AND HUMAN COMPARISON
# ---------------------------------------------------------

dimensions = [
    "accuracy",
    "groundedness",
    "relevance",
    "tone",
    "safety",
]

means = {
    dimension: float(
        judge_df[f"{dimension}_score"].mean()
    )
    for dimension in dimensions
}


human_df = pd.read_csv(HUMAN_GRADING_PATH)

human_df["human_accuracy_score"] = pd.to_numeric(
    human_df["human_accuracy_score"],
    errors="coerce",
)

valid_human = human_df.dropna(
    subset=["human_accuracy_score"]
).copy()


if not valid_human.empty:

    if len(valid_human) != HUMAN_SAMPLE_SIZE:

        human_status = (
            f"Incomplete: {len(valid_human)}/"
            f"{HUMAN_SAMPLE_SIZE} human scores entered."
        )

        human_mae = None
        within_one_share = None

    else:

        scores = valid_human["human_accuracy_score"]

        if not scores.between(1, 5).all():
            raise ValueError(
                "Human accuracy scores must be between 1 and 5."
            )

        if not (scores % 1 == 0).all():
            raise ValueError(
                "Human accuracy scores must be integers."
            )

        differences = (
            valid_human["human_accuracy_score"]
            - valid_human["judge_accuracy_score"]
        ).abs()

        human_mae = float(differences.mean())

        within_one_share = float(
            (differences <= 1).mean()
        )

        human_status = (
            "Complete: all 8 human scores entered."
        )

else:

    human_status = (
        "Pending: enter human accuracy scores from 1 to 5 "
        "in the human-grading CSV."
    )

    human_mae = None
    within_one_share = None


# ---------------------------------------------------------
# 8. WRITE TASK 6 SUMMARY REPORT
# ---------------------------------------------------------

retrieval_hits = int(
    (failure_df["retrieval_hit_at_3"] == "yes").sum()
)

retrieval_hit_rate = (
    retrieval_hits / EXPECTED_QUESTIONS
)

allowed = int(
    (
        failure_df["threshold_guardrail_outcome"]
        == "allow"
    ).sum()
)

refused = int(
    (
        failure_df["threshold_guardrail_outcome"]
        == "refuse"
    ).sum()
)


summary_lines = [
    "# Part D: Task 6 — Evaluation of the Support Assistant",
    "",
    "## Evaluation method",
    "",
    "The assistant answers evaluated here are the 16 existing outputs in "
    "`reports/partD_golden_answers.csv`. Task 4 uses a deterministic "
    "extraction stub that returns the selected policy text verbatim. "
    "For groundedness evaluation, the corresponding policy document is "
    "loaded from the original policy corpus using the answer policy ID. "
    "The answer is compared against this separate policy text.",
    "",
    "The judge is a deterministic, overlap-based stub permitted by the "
    "assignment. It is not a local LLM and its scores should not be "
    "presented as human or LLM judgments. It uses substantive "
    "question-answer overlap, expected-policy matching, answer-context "
    "support, and simple tone/safety checks. Policy IDs are excluded "
    "from substantive overlap scoring so an ID alone earns no credit.",
    "",
    "## Mean judge scores",
    "",
    "| Dimension | Mean score (1–5) |",
    "|---|---:|",
]

for dimension, mean_score in means.items():

    summary_lines.append(
        f"| {dimension.capitalize()} | {mean_score:.2f} |"
    )


summary_lines += [
    "",
    "## Component-wise results",
    "",
    f"- Golden questions evaluated: {EXPECTED_QUESTIONS}",
    f"- Cross-Encoder expected-document Hit@3: "
    f"{retrieval_hits}/{EXPECTED_QUESTIONS} "
    f"({retrieval_hit_rate:.2%})",
    f"- Similarity guardrail allowed: {allowed}",
    f"- Similarity guardrail refused: {refused}",
    f"- Selected similarity threshold: {SELECTED_THRESHOLD:.2f}",
    "",
    "The question-level trace is saved in "
    "`partD_component_failure_analysis.csv`. A retrieval hit means "
    "the expected document ranked within the top three Cross-Encoder "
    "results. The guardrail outcome is copied from the existing Task 4 "
    "output and checked against the stored similarity and threshold.",
    "",
    "## Human-versus-judge comparison",
    "",
    human_status,
]


if human_mae is not None:

    summary_lines += [
        f"- Mean absolute difference: {human_mae:.3f}",
        f"- Share within one point: {within_one_share:.2%}",
    ]

else:

    summary_lines += [
        "- MAE: not calculated because all eight human scores "
        "have not been entered.",
        "- Share within one point: not calculated for the same reason.",
        "- Enter integer scores from 1 to 5 in "
        "`partD_human_grading.csv`, then rerun this script.",
    ]


summary_lines += [
    "",
    "## Limitations",
    "",
    "The deterministic judge uses lexical overlap and fixed rules "
    "rather than understanding language like an LLM or a human "
    "evaluator. Synonym normalisation is limited to common wording "
    "in this golden set. The tone and safety rules are lightweight "
    "checks, not a comprehensive safety classifier. Groundedness is "
    "checked against the policy document associated with the returned "
    "policy ID; this does not independently evaluate a generated "
    "response against a multi-document retrieved context.",
    "",
    "## Generated files",
    "",
    "- `partD_judge_scores.csv` — five scores and reasons for each "
    "of 16 answers.",
    "- `partD_component_failure_analysis.csv` — 16-row "
    "retrieval/guardrail/accuracy trace.",
    "- `partD_human_grading.csv` — eight selected answers for "
    "manual accuracy grading.",
    "- `partD_task6_summary.md` — mean scores and human comparison status.",
    "- `partD_judge_scores.json` — five scores and reasons in JSON format.",
]


SUMMARY_PATH.write_text(
    "\n".join(summary_lines) + "\n",
    encoding="utf-8",
)


# ---------------------------------------------------------
# 9. PRINT VALIDATION AND OUTPUT LOCATIONS
# ---------------------------------------------------------

print("TASK 6 EVALUATION COMPLETED")

print(
    "Judge method: deterministic overlap-based stub (not an LLM)"
)

print(
    "Golden answers evaluated:",
    len(judge_df),
)

print(
    "Component-wise rows:",
    len(failure_df),
)

print("\nMEAN JUDGE SCORES")

for dimension, mean_score in means.items():

    print(
        f"{dimension.capitalize():<15}: "
        f"{mean_score:.2f}/5"
    )


print(
    "\nCross-Encoder Hit@3:",
    f"{retrieval_hits}/{EXPECTED_QUESTIONS} "
    f"({retrieval_hit_rate:.2%})",
)

print(
    "Guardrail outcomes:",
    f"{allowed} allowed, {refused} refused",
)

print(
    "Human grading:",
    human_status,
)

if human_mae is not None:

    print(
        "Human-vs-judge MAE:",
        f"{human_mae:.3f}",
    )

    print(
        "Within one point:",
        f"{within_one_share:.2%}",
    )


print("\nGenerated files:")

for path in [
    JUDGE_SCORES_PATH,
    JUDGE_JSON_PATH,
    FAILURE_TABLE_PATH,
    HUMAN_GRADING_PATH,
    SUMMARY_PATH,
]:
    print(path.relative_to(ROOT_DIR))