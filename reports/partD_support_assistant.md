# Part D: Support Assistant

# Task 1: Support Ticket Triage

## 1. Objective

The objective of this task was to classify customer support tickets into one of six predefined categories using a local Large Language Model (LLM). Two prompting approaches were evaluated:

- Zero-shot prompting
- Few-shot prompting

The purpose was to compare how providing worked examples affects the model's classification performance.

## 2. Model and Configuration

- **Model:** Qwen/Qwen2.5-0.5B-Instruct
- **Execution device:** Apple MPS
- **Decoding strategy:** Greedy decoding (`do_sample=False`)
- **Maximum new tokens:** 50
- **Evaluation size:** 100 tickets
- **Random state:** 42

Both prompts were evaluated on the same 100-ticket sample to ensure a fair comparison.

## 3. Prompt Design

Two prompt files were created:

- `prompts/triage_zero_shot.txt`
- `prompts/triage_few_shot.txt`

Both prompts specify the model's role, classification task, allowed categories, and output constraints.

The six allowed categories are:

1. refund
2. wrong_item
3. payment_failure
4. food_quality
5. account
6. delivery_delay

The model was instructed to return exactly one category in JSON format, using a single key named `category`.

The few-shot prompt additionally contains six worked examples, with one example representing each category. The examples were checked to ensure that their ticket texts did not overlap with the evaluation tickets.

## 4. Evaluation Method

The evaluation followed these steps:

1. Loaded the support ticket dataset.
2. Selected 100 tickets using `sample(100, random_state=42)`.
3. Validated the six few-shot examples.
4. Checked that the example texts were distinct and did not overlap with evaluation ticket texts.
5. Passed each evaluation ticket to the model using the zero-shot prompt.
6. Repeated the evaluation using the few-shot prompt.
7. Parsed and validated the JSON responses.
8. Calculated accuracy, invalid-output rate, precision, recall, and confusion matrices.

Invalid or incorrectly formatted responses were counted as incorrect predictions for accuracy and tracked separately through the invalid-output rate.

## 5. Overall Results

| Metric | Zero-shot | Few-shot |
|---|---:|---:|
| Total tickets | 100 | 100 |
| Correct predictions | 32 | 78 |
| Accuracy | 32% | 78% |
| Invalid outputs | 0 | 0 |
| Invalid-output rate | 0% | 0% |

Few-shot prompting improved accuracy by **46 percentage points**, from 32% to 78%.

## 6. Per-Class Performance

### Zero-shot Results

| Category | Precision | Recall |
|---|---:|---:|
| refund | 1.0000 | 0.0769 |
| wrong_item | 0.2338 | 1.0000 |
| payment_failure | 0.4706 | 0.3478 |
| food_quality | 0.0000 | 0.0000 |
| account | 1.0000 | 0.3846 |
| delivery_delay | 0.0000 | 0.0000 |

### Few-shot Results

| Category | Precision | Recall |
|---|---:|---:|
| refund | 1.0000 | 0.9231 |
| wrong_item | 0.5806 | 1.0000 |
| payment_failure | 0.7419 | 1.0000 |
| food_quality | 1.0000 | 0.1333 |
| account | 1.0000 | 0.3846 |
| delivery_delay | 0.9474 | 1.0000 |

## 7. Confusion Matrices

Rows represent actual categories, while columns represent predicted categories.

### Zero-shot Confusion Matrix

| Actual / Predicted | refund | wrong_item | payment_failure | food_quality | account | delivery_delay |
|---|---:|---:|---:|---:|---:|---:|
| refund | 1 | 4 | 8 | 0 | 0 | 0 |
| wrong_item | 0 | 18 | 0 | 0 | 0 | 0 |
| payment_failure | 0 | 15 | 8 | 0 | 0 | 0 |
| food_quality | 0 | 15 | 0 | 0 | 0 | 0 |
| account | 0 | 7 | 1 | 0 | 5 | 0 |
| delivery_delay | 0 | 18 | 0 | 0 | 0 | 0 |

### Few-shot Confusion Matrix

| Actual / Predicted | refund | wrong_item | payment_failure | food_quality | account | delivery_delay |
|---|---:|---:|---:|---:|---:|---:|
| refund | 12 | 0 | 1 | 0 | 0 | 0 |
| wrong_item | 0 | 18 | 0 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 23 | 0 | 0 | 0 |
| food_quality | 0 | 13 | 0 | 2 | 0 | 0 |
| account | 0 | 0 | 7 | 0 | 5 | 1 |
| delivery_delay | 0 | 0 | 0 | 0 | 0 | 18 |

## 8. Analysis: Effect of Few-shot Prompting

Few-shot prompting improved overall accuracy from 32% to 78%. In the zero-shot evaluation, the model heavily overpredicted the `wrong_item` category, producing 77 predictions for that category. It correctly classified no `food_quality` or `delivery_delay` tickets.

Providing six category-specific examples improved the model's ability to distinguish between categories. Recall for `refund` increased from 7.69% to 92.31%, `payment_failure` increased from 34.78% to 100%, and `delivery_delay` increased from 0% to 100%. The model also maintained 100% recall for `wrong_item`, while its precision improved from 23.38% to 58.06%.

However, some classification errors remained. The model correctly classified only 2 out of 15 `food_quality` tickets, giving it a recall of 13.33%. Account-related tickets also remained difficult, with recall unchanged at 38.46%.

Overall, the results show that few-shot examples substantially improved classification performance, although the model still struggles to distinguish certain categories with overlapping or less explicit wording.

## 9. Generated Output Files

The following files were generated under the `reports/` directory:

| File | Description |
|---|---|
| `partD_zero_shot_predictions.csv` | Individual zero-shot predictions |
| `partD_few_shot_predictions.csv` | Individual few-shot predictions |
| `partD_zero_shot_confusion_matrix.csv` | Zero-shot confusion matrix |
| `partD_few_shot_confusion_matrix.csv` | Few-shot confusion matrix |
| `partD_zero_shot_metrics.csv` | Zero-shot precision and recall |
| `partD_few_shot_metrics.csv` | Few-shot precision and recall |
| `partD_task1_summary.csv` | Overall comparison of both prompts |

## 10. Conclusion

The evaluation demonstrates that few-shot prompting performed substantially better than zero-shot prompting for the support ticket classification task. By providing one worked example for each allowed category, the model achieved 78% accuracy compared with 32% using zero-shot prompting.

Although some category-specific errors remain, especially for food-quality and account-related tickets, the results establish few-shot prompting as the better approach among the two evaluated configurations.

# Part D: Support Assistant

# Task 2: Retrieval Index

## 1. Objective

The objective of this task was to build a semantic retrieval index using the 18 policy documents available in `data/help_center.json`.

The index will be used in subsequent tasks to retrieve relevant help-centre policies for customer support questions.

The implementation includes:
- Preparing a consistent retrieval corpus.
- Preserving policy identifiers in the indexed text.
- Generating normalised sentence embeddings.
- Validating embedding dimensions and vector norms.
- Checking document chunking.
- Storing embeddings in a persistent ChromaDB collection using cosine distance.
- Demonstrating metadata-filtered retrieval.

## 2. Retrieval Corpus Preparation

The policy corpus was loaded from:

`data/help_center.json`

A reusable helper function was implemented in:

`src/retrieval_utils.py`

Each policy document was indexed using the exact format:

`<doc_id>: <text>`

**Example:**

`ZPOL-GC-04: Gift cards are valid for 12 months ...`

The policy identifier was retained as part of the indexed string rather than being stored only as metadata.

This is important because customers may quote policy identifiers directly in their questions. Keeping the identifier in the document text allows every retriever and the Task 4 guardrail to work with the same complete representation.

The helper function performs the following operations:

1. Loads all policy documents from `help_center.json`.
2. Checks that exactly 18 policy documents are present.
3. Checks that policy IDs are unique.
4. Creates the indexed string using `doc_id: text`.
5. Extracts the two-letter category immediately following `ZPOL-`.
6. Prepares category metadata for ChromaDB.

Examples of the category extraction:

| Policy ID | Extracted category |
|---|---|
| ZPOL-RF-01 | RF |
| ZPOL-DL-01 | DL |
| ZPOL-PY-01 | PY |
| ZPOL-GC-04 | GC |
| ZPOL-RP-07 | RP |

The metadata for each document follows this structure:

`{"category": "<two-letter category>"}`

The prepared corpus contains 18 indexed strings, 18 unique document IDs and corresponding category metadata.

**Important:** The complete `doc_id: text` representation is the standard retrieval corpus. It must also be reused by the dense retriever, BM25, hybrid retriever, cross-encoder and Task 4 policy guardrail. The indexed text should not be reformatted differently between these components.

## 3. Document Length and Chunking

### 3.1 Document Length Measurement

The character lengths were measured separately for the original policy text and the complete indexed string.

| Measurement | Maximum length |
|---|---:|
| Policy text alone | 130 characters |
| Indexed string (`doc_id: text`) | 142 characters |

These measurements were checked against the expected reference values.

### 3.2 Chunking Configuration

A `RecursiveCharacterTextSplitter` was configured with:

- Chunk size: 300 characters
- Chunk overlap: 0 characters

The splitter was tested on both representations:
1. Policy text without the policy ID.
2. Complete indexed strings containing the policy ID.

### 3.3 Chunking Results

| Document representation | Number of documents | Total chunks | Chunks per document |
|---|---:|---:|---:|
| Policy text alone | 18 | 18 | 1 |
| Complete indexed strings | 18 | 18 | 1 |

All 18 documents remained single chunks in both cases.

The implementation also asserts that every policy produces exactly one chunk under both splitting approaches.

## 4. Reason for Retaining One Chunk per Policy

The maximum policy text length is only 130 characters, and the maximum complete indexed string length is 142 characters. Both are well below the configured chunk size of 300 characters.

Each policy is short and self-contained, with its own policy identifier and explanation. Keeping the entire policy as one chunk preserves the relationship between the policy ID and its corresponding explanation.

Splitting these policies into smaller chunks would only damage their usefulness by potentially separating related information or detaching the policy identifier from the policy text.

Therefore, each complete policy was retained as one retrieval unit. No additional chunking was necessary.

## 5. Embedding Model and Validation

The sentence-embedding model used was:

**`sentence-transformers/all-MiniLM-L6-v2`**

The same model was used for both document embeddings and query embeddings to ensure that they are represented in the same vector space.

Normalised embeddings were generated using:

`normalize_embeddings=True`

### 5.1 Embedding Configuration

| Parameter | Value |
|---|---|
| Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Number of documents | 18 |
| Embedding dimension | 384 |
| Normalisation | Enabled |
| Validation tolerance | 1e-6 |

### 5.2 Embedding Validation Results

The implementation includes assertions to verify:

- The embedding matrix has the expected shape of `(18, 384)`.
- Every document embedding has a unit length within a tolerance of `1e-6`.
- The query embedding has the expected dimension.
- The query embedding also has a unit length within the same tolerance.

The vector norm was calculated using:

`np.linalg.norm(embeddings, axis=1)`

The validation condition was:

`abs(vector_norm - 1.0) <= 1e-6`

**Validation results:**

| Check | Result |
|---|---|
| Embedding matrix shape: `(18, 384)` | Passed |
| Expected embedding dimension | Passed |
| All document vectors have unit length within 1e-6 | Passed |
| Query embedding dimension | Passed |
| Query vector has unit length within 1e-6 | Passed |

All embedding validation assertions passed.

## 6. Persistent ChromaDB Collection

The document embeddings were stored in a persistent ChromaDB collection.

### 6.1 Collection Configuration

| Parameter | Configuration |
|---|---|
| Database | ChromaDB |
| Persistence directory | `chroma_store/` |
| Collection name | `zomato_help_center` |
| Distance metric | Cosine |
| Indexed documents | 18 |

The collection was created using:

`metadata={"hnsw:space": "cosine"}`

Cosine distance was explicitly configured because ChromaDB uses squared Euclidean distance by default. The required cosine configuration ensures that the returned distances can be interpreted correctly.

The collection stores:

- Policy IDs as document IDs.
- Complete `doc_id: text` strings as documents.
- Category codes as metadata.
- Normalised document embeddings.

The collection is persisted locally so that it can be reused without rebuilding the index every time.

### 6.2 Collection Count

The collection count was checked after inserting the documents.

**Collection count: 18**

An assertion was also included to verify that the collection contains exactly 18 documents.

## 7. Metadata-Filtered Retrieval Demonstration

A metadata-filtered retrieval query was executed to verify that the index can retrieve relevant policies from a specific category.

### 7.1 Query Configuration

**Query:**

`When can I receive a refund for a wrong or missing item?`

**Metadata filter:**

`where={"category": "RF"}`

The query was embedded using the same sentence-transformer model and normalisation settings used for the document embeddings.

The collection was queried with:
- Number of results: 3
- Metadata filter: `category = RF`
- Returned fields: documents, metadata and distances.

### 7.2 Retrieved Results

| Rank | Document ID | Category | Cosine distance | Cosine similarity |
|---|---|---|---:|---:|
| 1 | ZPOL-RF-01 | RF | 0.305006 | 0.694994 |
| 2 | ZPOL-RF-02 | RF | 0.516224 | 0.483776 |
| 3 | ZPOL-RF-03 | RF | 0.539917 | 0.460083 |

### 7.3 Similarity Calculation

ChromaDB returns cosine distance rather than cosine similarity.

Since the collection was explicitly configured to use cosine distance, similarity was calculated as:

`Cosine similarity = 1 - cosine distance`

For example, the first result:

`1 - 0.305006 = 0.694994`

The same calculation was applied to all three results.

### 7.4 Retrieved Policy Text

**Rank 1 — ZPOL-RF-01**

Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app.

**Rank 2 — ZPOL-RF-02**

An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days.

**Rank 3 — ZPOL-RF-03**

An order cancelled after preparation has started receives a refund of at most 50 percent of the food value.

The first result, `ZPOL-RF-01`, directly addresses the question about refunds for wrong or missing items. All three results belong to the refund category, confirming that the metadata filter worked as intended.

## 8. Implementation Files and Reproducibility

Two implementation files were created.

| File | Purpose |
|---|---|
| `src/retrieval_utils.py` | Loads policy documents, preserves policy IDs in indexed strings, checks unique IDs and prepares category metadata. |
| `scripts/partD_build_index.py` | Performs document-length checks, chunking validation, embedding generation, vector validation and persistent ChromaDB index creation. |

The ChromaDB persistence directory is:

`chroma_store/`

This directory is listed in `.gitignore` because the generated database is reproducible from the source policy file and index-building script.

The index can be rebuilt with one command from the project root:

```bash
python scripts/partD_build_index.py
```

The script deletes the existing collection with the same name before recreating it, ensuring that repeated runs rebuild the index rather than adding duplicate documents.

## 9. Conclusion

The retrieval index was successfully built using all 18 help-centre policy documents.

The implementation preserves policy identifiers in every indexed string, extracts category metadata, generates normalised 384-dimensional embeddings and validates vector dimensions and unit lengths within the required tolerance.

The measured maximum lengths were 130 characters for policy text alone and 142 characters for complete indexed strings. With a chunk size of 300, all 18 policies remained single chunks in both cases. Retaining one complete chunk per policy preserves the policy ID and its explanation together.

The embeddings were stored in a persistent ChromaDB collection configured with cosine distance. The collection count was verified as 18, and the metadata-filtered retrieval test successfully returned three refund policies, with `ZPOL-RF-01` ranked first.

All implementation checks for Part D Task 2 passed.