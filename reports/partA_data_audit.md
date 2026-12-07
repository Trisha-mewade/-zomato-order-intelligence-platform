# Part A: Data Cleaning Audit

| Cleaning stage | Rows | Missing cells | Outliers flagged |
|---|---:|---:|---:|
| Raw data | 12400 | 1245 | - |
| After step 1: Duplicate removal | 12000 | 1200 | - |
| After step 2: Text standardisation | 12000 | 1440 | - |
| After step 3: Type correction | 12000 | 1440 | - |
| After step 4: Impossible-value removal | 11960 | 1437 | - |
| Outlier detection - Training | 9568 | 1148 | 124 |
| Outlier detection - Testing | 2392 | 289 | 30 |
| Imputation - Training | 9568 | 0 | - |
| Imputation - Testing | 2392 | 0 | - |
