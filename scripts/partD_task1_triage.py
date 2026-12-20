
import json
import re
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "tickets.csv"
ZERO_SHOT_PATH = ROOT / "prompts" / "triage_zero_shot.txt"
FEW_SHOT_PATH = ROOT / "prompts" / "triage_few_shot.txt"

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

LABELS = [
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
    "delivery_delay",
]

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


# --------------------------------------------------
# 2. Load dataset and prompts
# --------------------------------------------------

tickets = pd.read_csv(DATA_PATH)

zero_shot_prompt = ZERO_SHOT_PATH.read_text(encoding="utf-8")
few_shot_prompt = FEW_SHOT_PATH.read_text(encoding="utf-8")

required_columns = {"ticket_id", "text", "category"}
assert required_columns.issubset(tickets.columns)

assert set(tickets["category"].unique()).issubset(set(LABELS))

evaluation_tickets = tickets.sample(100, random_state=42).copy()

assert len(evaluation_tickets) == 100


# Extract each worked example and its category.
example_matches = re.findall(
    r"Ticket:\s*(.*?)\s*Output:\s*(\{.*?\})",
    few_shot_prompt,
    flags=re.DOTALL,
)

assert len(example_matches) == 6, (
    f"Expected 6 worked examples, found {len(example_matches)}"
)

example_texts = []
example_labels = []

dataset_texts = tickets["text"].astype(str).str.strip()

evaluation_texts = set(
    evaluation_tickets["text"].astype(str).str.strip()
)
for label in LABELS:

    unused_texts = set(
        tickets.loc[
            (tickets["category"] == label)
            & (~tickets["text"].astype(str).str.strip().isin(evaluation_texts)),
            "text"
        ].astype(str).str.strip()
    )

    assert len(unused_texts) >= 6, (
        f"Not enough unused examples for category: {label}"
    )

for ticket_text, output_json in example_matches:

    ticket_text = ticket_text.strip()
    parsed_example = json.loads(output_json)

    assert set(parsed_example.keys()) == {"category"}
    assert parsed_example["category"] in LABELS

    example_texts.append(ticket_text)
    example_labels.append(parsed_example["category"])

    # Verify that the example exists in the dataset
    # and has the stated category.
    matching_rows = tickets[
        dataset_texts == ticket_text
    ]

    assert not matching_rows.empty, (
        f"Example not found in dataset: {ticket_text}"
    )

    assert set(matching_rows["category"]) == {
        parsed_example["category"]
    }, f"Incorrect category for example: {ticket_text}"

assert len(set(example_texts)) == 6
assert set(example_labels) == set(LABELS)
assert len(set(example_labels)) == 6

assert not any(
    example in evaluation_texts
    for example in example_texts
), "Few-shot example text overlaps with evaluation tickets."

print("PASS: Six distinct examples.")
print("PASS: Exactly one example per category.")
print("PASS: All examples match their dataset categories.")
print("PASS: No example text overlaps with evaluation tickets.")

# --------------------------------------------------
# 3. Load local model
# --------------------------------------------------

print(f"\nUsing device: {DEVICE}")
print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading Qwen model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16 if DEVICE == "mps" else torch.float32,
).to(DEVICE)

model.eval()

print("Model loaded successfully.")


# --------------------------------------------------
# 4. Classification function
# --------------------------------------------------

def classify_ticket(ticket_text, prompt_template):

    prompt = prompt_template.replace(
        "{ticket_text}", str(ticket_text)
    )

    messages = [
        {
            "role": "system",
            "content": (
                "Follow the classification instructions exactly. "
                "Return only the required JSON object."
            ),
        },
        {
            "role": "user",
            "content": prompt,
        },
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = output[0][
        inputs["input_ids"].shape[1]:
    ]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    ).strip()

    try:
        match = re.search(r"\{.*?\}", response, flags=re.DOTALL)

        if not match:
            return None, response

        parsed = json.loads(match.group())

        if (
            set(parsed.keys()) == {"category"}
            and parsed["category"] in LABELS
        ):
            return parsed["category"], response

        return None, response

    except (json.JSONDecodeError, TypeError):
        return None, response


# --------------------------------------------------
# 5. Evaluation function
# --------------------------------------------------

def evaluate_prompt(prompt_name, prompt_template):

    records = []

    for index, row in enumerate(
        evaluation_tickets.itertuples(index=False), start=1
    ):

        prediction, raw_response = classify_ticket(
            row.text,
            prompt_template,
        )

        records.append({
            "ticket_id": row.ticket_id,
            "text": row.text,
            "actual": row.category,
            "predicted": prediction,
            "raw_response": raw_response,
        })

        if index % 10 == 0:
            print(f"{prompt_name}: {index}/100 tickets processed")

    results = pd.DataFrame(records)

    valid_results = results.dropna(subset=["predicted"])

    accuracy = (
        (valid_results["actual"] == valid_results["predicted"]).sum()
        / len(results)
    )

    invalid_rate = results["predicted"].isna().mean()

    # Per-class precision and recall.
    metrics = []

    for label in LABELS:

        true_positive = (
            (results["actual"] == label)
            & (results["predicted"] == label)
        ).sum()

        false_positive = (
            (results["actual"] != label)
            & (results["predicted"] == label)
        ).sum()

        false_negative = (
            (results["actual"] == label)
            & (results["predicted"] != label)
        ).sum()

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive > 0
            else 0.0
        )

        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative > 0
            else 0.0
        )

        metrics.append({
            "category": label,
            "precision": precision,
            "recall": recall,
        })

    metrics_df = pd.DataFrame(metrics)

    # Six-by-six confusion matrix.
    confusion = pd.crosstab(
        results["actual"],
        results["predicted"],
        rownames=["Actual"],
        colnames=["Predicted"],
        dropna=False,
    ).reindex(
        index=LABELS,
        columns=LABELS,
        fill_value=0,
    )

    # Save detailed predictions.
    results.to_csv(
        REPORT_DIR / f"partD_{prompt_name}_predictions.csv",
        index=False,
    )

    # Save confusion matrix.
    confusion.to_csv(
        REPORT_DIR / f"partD_{prompt_name}_confusion_matrix.csv"
    )

    # Save per-class metrics.
    metrics_df.to_csv(
        REPORT_DIR / f"partD_{prompt_name}_metrics.csv",
        index=False,
    )

    summary = {
        "prompt": prompt_name,
        "accuracy": accuracy,
        "invalid_output_rate": invalid_rate,
        "total_tickets": len(results),
        "invalid_outputs": int(results["predicted"].isna().sum()),
    }

    print(f"\n{prompt_name.upper()} RESULTS")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Invalid output rate: {invalid_rate:.4f}")
    print("\nPer-class precision and recall:")
    print(metrics_df.to_string(index=False))
    print("\nConfusion matrix:")
    print(confusion)
    print(
        "Note: Invalid predictions are excluded from the 6x6 "
        "confusion matrix and counted in the invalid-output rate."
    )

    return summary, metrics_df, confusion


# --------------------------------------------------
# 6. Run both evaluations
# --------------------------------------------------

print("\nStarting zero-shot evaluation...")

zero_summary, zero_metrics, zero_confusion = evaluate_prompt(
    "zero_shot",
    zero_shot_prompt,
)

print("\nStarting few-shot evaluation...")

few_summary, few_metrics, few_confusion = evaluate_prompt(
    "few_shot",
    few_shot_prompt,
)


# --------------------------------------------------
# 7. Save combined summary
# --------------------------------------------------

summary_df = pd.DataFrame([
    zero_summary,
    few_summary,
])

summary_df.to_csv(
    REPORT_DIR / "partD_task1_summary.csv",
    index=False,
)

print("\nFINAL COMPARISON")
print(summary_df.to_string(index=False))

print("\nTask 1 evaluation completed.")
print(f"Results saved in: {REPORT_DIR}")
