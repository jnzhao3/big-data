# Tool-call variation across 13 runs

## 0. Choices that split the runs

| choice | how the runs split |
|---|---|
| chart plugin loaded | no ×12; yes ×1 |
| first turn | ToolSearch ×9; ToolSearch + describe_study ×4 |
| text before listing values | (none) ×8; Let me look at the categorical values. ×2; Let me list values for all relevant columns. ×1; Let me list values of all relevant columns. ×1; Let me list values for the categorical columns. ×1 |
| turns with calls | 14 ×5; 13 ×2; 16 ×2; 15 ×2; 18 ×1; 12 ×1 |
| common lookups skipped | (none) ×8; describe_attribute tumor_width_measurement ×3; list_permissible ajcc_pathologic_t, list_permissible uicc_pathologic_t ×1; describe_attribute tumor_width_measurement, list_permissible ajcc_pathologic_n, list_permissible ajcc_pathologic_stage, list_permissible gender ×1 |
| rare lookups made | (none) ×8; describe_attribute age_at_diagnosis ×2; describe_attribute primary_diagnosis ×1; describe_attribute age_at_diagnosis, search_permissible ajcc_pathologic_t, search_permissible uicc_pathologic_t ×1; search_permissible ajcc_pathologic_n, search_permissible ajcc_pathologic_stage ×1 |
| diagnosis searches | 3 ×7; 2 ×6 |
| Python scripts | 2 ×9; 1 ×3; 3 ×1 |
| file tools used | (none) ×12; Read ×1 |
| failed or refused calls | (none) ×12; Read /tmp/cvm-open-1001/claude-1001/m.json (permission denied) ×1 |
| a script's output was too large | no ×12; yes ×1 |
| files left in the workspace | (none) ×12; matches.json ×1 |
| submitted first | numbers ×11; categorical ×1; categorical + numbers ×1 |
| submit calls | 5 ×5; 6 ×5; 8 ×2; 7 ×1 |
| tumor-size submit calls | 2 ×10; 4 ×3 |
| ethnicity submitted on its own | no ×9; yes ×4 |
| ethnicity answer for race-like values | not hispanic or latino ×10 ×8; not hispanic or latino ×9, not reported ×1 ×3; NONE ×10 ×2 |
| confidence of those answers | 0.4 ×6; 0.44 ×1; 0.36 ×1; 0.49 ×1; 0.39 ×1; 0.52 ×1; 0.45 ×1; 0.46 ×1 |
| empty Race cell | not reported ×12; NONE ×1 |
| age conversion (years × 365.25) | round, .5 to even (Python round) ×9; truncate ×3; round, .5 up ×1 |
| age confidence (ages under 90) | 0.8 ×5; 0.85 ×4; 0.6 ×4 |
| tumor length confidence | 0.6 ×8; 0.75 ×3; 0.8 ×2 |
| tumor width confidence | 0.4 ×4; 0.5 ×4; 0.6 ×2; 0.8 ×1; 0.7 ×1; 0.75 ×1 |
| correct | 408 ×8; 407 ×3; 398 ×1; 397 ×1 |

Same in every run: (nothing).

<details><summary>Per run</summary>

| run | chart plugin loaded | first turn | text before listing values | turns with calls | common lookups skipped | rare lookups made | diagnosis searches | Python scripts | file tools used | failed or refused calls | a script's output was too large | files left in the workspace | submitted first | submit calls | tumor-size submit calls | ethnicity submitted on its own | ethnicity answer for race-like values | confidence of those answers | empty Race cell | age conversion (years × 365.25) | age confidence (ages under 90) | tumor length confidence | tumor width confidence | correct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1aef45fa | no | ToolSearch | Let me list values for all relevant columns. | 13 | describe_attribute tumor_width_measurement | (none) | 2 | 2 | (none) | (none) | no | matches.json | numbers | 5 | 2 | no | NONE ×10 | 0.4 | not reported | round, .5 to even (Python round) | 0.85 | 0.8 | 0.8 | 398 |
| 1037d3e2 | yes | ToolSearch + describe_study | (none) | 13 | (none) | describe_attribute age_at_diagnosis | 3 | 1 | (none) | (none) | no | (none) | numbers | 7 | 4 | no | not hispanic or latino ×10 | 0.44 | not reported | round, .5 to even (Python round) | 0.8 | 0.75 | 0.7 | 408 |
| 98ad74ec | no | ToolSearch | Let me list values of all relevant columns. | 16 | (none) | describe_attribute primary_diagnosis | 3 | 3 | (none) | (none) | no | (none) | numbers | 6 | 2 | yes | not hispanic or latino ×9, not reported ×1 | 0.36 | not reported | round, .5 to even (Python round) | 0.6 | 0.6 | 0.4 | 407 |
| 0dcb382b | no | ToolSearch | (none) | 14 | (none) | (none) | 3 | 2 | (none) | (none) | yes | (none) | categorical | 6 | 2 | no | not hispanic or latino ×10 | 0.49 | not reported | round, .5 to even (Python round) | 0.85 | 0.75 | 0.6 | 408 |
| 767c7c3a | no | ToolSearch | (none) | 18 | describe_attribute tumor_width_measurement | (none) | 2 | 2 | Read | Read /tmp/cvm-open-1001/claude-1001/m.json (permission denied) | no | (none) | numbers | 8 | 4 | no | not hispanic or latino ×10 | 0.4 | not reported | round, .5 to even (Python round) | 0.8 | 0.75 | 0.6 | 408 |
| 21526aa5 | no | ToolSearch + describe_study | Let me list values for the categorical columns. | 15 | list_permissible ajcc_pathologic_t, list_permissible uicc_pathologic_t | describe_attribute age_at_diagnosis, search_permissible ajcc_pathologic_t, search_permissible uicc_pathologic_t | 3 | 2 | (none) | (none) | no | (none) | categorical + numbers | 5 | 2 | no | not hispanic or latino ×10 | 0.4 | not reported | truncate | 0.85 | 0.6 | 0.4 | 408 |
| f8c77a3a | no | ToolSearch | (none) | 16 | describe_attribute tumor_width_measurement, list_permissible ajcc_pathologic_n, list_permissible ajcc_pathologic_stage, list_permissible gender | search_permissible ajcc_pathologic_n, search_permissible ajcc_pathologic_stage | 3 | 2 | (none) | (none) | no | (none) | numbers | 6 | 2 | yes | NONE ×10 | 0.4 | NONE | round, .5 to even (Python round) | 0.8 | 0.6 | 0.5 | 397 |
| b79d605d | no | ToolSearch | (none) | 14 | (none) | (none) | 3 | 2 | (none) | (none) | no | (none) | numbers | 8 | 4 | yes | not hispanic or latino ×10 | 0.4 | not reported | round, .5 to even (Python round) | 0.6 | 0.6 | 0.5 | 408 |
| be2a9981 | no | ToolSearch | Let me look at the categorical values. | 14 | (none) | (none) | 3 | 1 | (none) | (none) | no | (none) | numbers | 6 | 2 | no | not hispanic or latino ×9, not reported ×1 | 0.39 | not reported | round, .5 to even (Python round) | 0.8 | 0.8 | 0.75 | 407 |
| e15e95eb | no | ToolSearch | Let me look at the categorical values. | 14 | describe_attribute tumor_width_measurement | (none) | 2 | 2 | (none) | (none) | no | (none) | numbers | 5 | 2 | no | not hispanic or latino ×10 | 0.52 | not reported | round, .5 to even (Python round) | 0.85 | 0.6 | 0.5 | 408 |
| c6a89f44 | no | ToolSearch + describe_study | (none) | 12 | (none) | (none) | 2 | 1 | (none) | (none) | no | (none) | numbers | 6 | 2 | yes | not hispanic or latino ×10 | 0.45 | not reported | round, .5 up | 0.8 | 0.6 | 0.5 | 408 |
| 4c6dda96 | no | ToolSearch + describe_study | (none) | 14 | (none) | (none) | 2 | 2 | (none) | (none) | no | (none) | numbers | 5 | 2 | no | not hispanic or latino ×9, not reported ×1 | 0.46 | not reported | truncate | 0.6 | 0.6 | 0.4 | 407 |
| 2c6da219 | no | ToolSearch | (none) | 15 | (none) | describe_attribute age_at_diagnosis | 2 | 2 | (none) | (none) | no | (none) | numbers | 5 | 2 | no | not hispanic or latino ×10 | 0.4 | not reported | truncate | 0.6 | 0.6 | 0.4 | 408 |

</details>

## 1. Runs

| run | start (UTC) | Claude Code | chart plugin | turns with calls | matcher calls | lookups | Bash | other tools | submits | failed or refused | correct | categorical | Brier | cost | minutes | output tokens | thinking tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1aef45fa | 10:59 | 2.1.340 | no | 13 | 38 | 32 | 2 | - | 5 | - | 398/414 | 62/77 | 0.028 | $1.52 | 3.8 | 32783 | 1202 |
| 1037d3e2 | 11:03 | 2.1.340 | yes | 13 | 43 | 35 | 2 | - | 7 | - | 408/414 | 72/77 | 0.0406 | $1.41 | 3.6 | 30581 | 693 |
| 98ad74ec | 11:07 | 2.1.340 | no | 16 | 42 | 35 | 3 | - | 6 | - | 407/414 | 71/77 | 0.1027 | $1.58 | 3.7 | 32264 | 1114 |
| 0dcb382b | 11:30 | 2.1.340 | no | 14 | 41 | 34 | 2 | - | 6 | - | 408/414 | 72/77 | 0.0467 | $1.41 | 3.6 | 31408 | 1013 |
| 767c7c3a | 11:33 | 2.1.340 | no | 18 | 41 | 32 | 2 | Read 1 | 8 | Read /tmp/cvm-open-1001/claude-1001/m.json (permission denied) | 408/414 | 72/77 | 0.0507 | $1.49 | 3.7 | 31881 | 762 |
| 21526aa5 | 11:37 | 2.1.340 | no | 15 | 41 | 35 | 3 | - | 5 | - | 408/414 | 72/77 | 0.0887 | $1.48 | 3.8 | 31927 | 950 |
| f8c77a3a | 11:41 | 2.1.340 | no | 16 | 39 | 32 | 3 | - | 6 | - | 397/414 | 61/77 | 0.069 | $1.32 | 3.7 | 31522 | 1139 |
| b79d605d | 11:44 | 2.1.340 | no | 14 | 43 | 34 | 2 | - | 8 | - | 408/414 | 72/77 | 0.0893 | $1.48 | 3.6 | 31458 | 1219 |
| be2a9981 | 11:48 | 2.1.340 | no | 14 | 42 | 34 | 1 | - | 6 | - | 407/414 | 71/77 | 0.0364 | $1.40 | 3.5 | 30767 | 1276 |
| e15e95eb | 11:52 | 2.1.340 | no | 14 | 38 | 32 | 2 | - | 5 | - | 408/414 | 72/77 | 0.0677 | $1.52 | 3.7 | 32359 | 1210 |
| c6a89f44 | 11:55 | 2.1.340 | no | 12 | 40 | 33 | 1 | - | 6 | - | 408/414 | 72/77 | 0.0772 | $1.48 | 3.8 | 30866 | 1801 |
| 4c6dda96 | 11:59 | 2.1.340 | no | 14 | 39 | 33 | 4 | - | 5 | - | 407/414 | 71/77 | 0.0979 | $1.66 | 3.9 | 33599 | 1270 |
| 2c6da219 | 12:03 | 2.1.340 | no | 15 | 40 | 34 | 2 | - | 5 | - | 408/414 | 72/77 | 0.1027 | $1.49 | 3.5 | 30325 | 1088 |

Starting input (prompt, attachments, system prompt and tools; session ids masked): 2 distinct version(s).
- 1aef45fa, 98ad74ec, 0dcb382b, 767c7c3a, 21526aa5, f8c77a3a, b79d605d, be2a9981, e15e95eb, c6a89f44, 4c6dda96, 2c6da219
- 1037d3e2: differs from the first group in attachment prompt_snapshot, system prompt and tools

## 2. Does the matcher answer the same call the same way?

- 69 distinct lookup calls (tool + arguments after defaults); 45 of them were made in more than one run.
- Calls whose results differ between runs: 0.

## 3. What each run looked up

- 26 lookups are made by every run; 12 by only some.
- Lookup calls per run: 32–35 (median 34).

| lookup | runs | calls per run | arguments (calls) |
|---|---|---|---|
| describe_attribute greatest_tumor_dimension | 13/13 | 1 | defaults ×13 |
| describe_attribute tumor_largest_dimension_diameter | 13/13 | 1 | defaults ×13 |
| describe_attribute tumor_length_measurement | 13/13 | 1 | defaults ×13 |
| describe_study | 13/13 | 1 | defaults ×13 |
| list_permissible ethnicity | 13/13 | 1 | defaults ×13 |
| list_permissible race | 13/13 | 1 | defaults ×13 |
| list_permissible tissue_type | 13/13 | 1 | defaults ×13 |
| list_permissible tumor_focality | 13/13 | 1 | defaults ×13 |
| list_permissible tumor_grade | 13/13 | 1 | defaults ×13 |
| list_permissible uicc_pathologic_n | 13/13 | 1 | limit=100 ×8; defaults ×5 |
| list_permissible uicc_pathologic_stage | 13/13 | 1 | limit=100 ×8; defaults ×5 |
| list_values Age | 13/13 | 1 | defaults ×13 |
| list_values BMI | 13/13 | 1 | limit=100 ×10; limit=200 ×3 |
| list_values BMI (from 50) | 13/13 | 1 | limit=50 ×10; defaults ×3 |
| list_values Ethnicity_Self_Identify | 13/13 | 1 | defaults ×13 |
| list_values Gender | 13/13 | 1 | defaults ×13 |
| list_values Grade | 13/13 | 1 | defaults ×13 |
| list_values Histologic_Type | 13/13 | 1 | defaults ×13 |
| list_values Path_Stage_Primary_Tumor_pT | 13/13 | 1 | defaults ×13 |
| list_values Path_Stage_Reg_Lymph_Nodes_pN | 13/13 | 1 | defaults ×13 |
| list_values Race | 13/13 | 1 | defaults ×13 |
| list_values Tumor/Normal | 13/13 | 1 | defaults ×13 |
| list_values Tumor_Focality | 13/13 | 1 | defaults ×13 |
| list_values Tumor_Size_cm | 13/13 | 1 | limit=100 ×8; limit=200 ×3; limit=60 ×1; defaults ×1 |
| list_values Tumor_Stage_Pathological | 13/13 | 1 | defaults ×13 |
| search_permissible primary_diagnosis | 13/13 | 3 ×7, 2 ×6 | value='renal cell carcinoma clear cell' ×6; top_k=15, value='renal cell carcinoma' ×4; top_k=5, value='Clear cell renal cell carcinoma' ×2; top_k=8, value='clear cell adenocarcinoma' ×2; top_k=15, value='renal cell carcinoma clear cell' ×2; value='clear cell adenocarcinoma' ×1; value='clear cell adenocarcinoma renal' ×1; value='Renal cell carcinoma' ×1; value='Clear cell renal cell carcinoma' ×1; method='ratio', top_k=5, value='Clear cell adenocarcinoma, NOS' ×1; top_k=20, value='renal cell carcinoma' ×1; top_k=8, value='Clear cell renal cell carcinoma' ×1; top_k=6, value='clear cell adenocarcinoma' ×1; top_k=5, value='Clear cell adenocarcinoma, NOS' ×1; top_k=8, value='Renal cell carcinoma, chromophobe type papillary' ×1; method='partial_ratio', top_k=20, value='Renal cell carcinoma' ×1; value='Clear cell adenocarcinoma' ×1; top_k=3, value='Clear cell adenocarcinoma, NOS' ×1; top_k=15, value='Clear cell adenocarcinoma renal' ×1; method='partial_ratio', value='clear cell adenocarcinoma renal' ×1; top_k=15, value='clear cell adenocarcinoma renal' ×1; method='partial_ratio', top_k=10, value='Clear cell adenocarcinoma' ×1 |
| list_permissible ajcc_pathologic_n | 12/13 | 1 | limit=100 ×8; defaults ×4 |
| list_permissible ajcc_pathologic_stage | 12/13 | 1 | limit=100 ×8; defaults ×4 |
| list_permissible ajcc_pathologic_t | 12/13 | 1 | limit=100 ×8; defaults ×4 |
| list_permissible gender | 12/13 | 1 | defaults ×12 |
| list_permissible uicc_pathologic_t | 12/13 | 1 | limit=100 ×8; defaults ×4 |
| describe_attribute tumor_width_measurement | 9/13 | 1 | defaults ×9 |
| describe_attribute age_at_diagnosis | 3/13 | 1 | defaults ×3 |
| describe_attribute primary_diagnosis | 1/13 | 1 | defaults ×1 |
| search_permissible ajcc_pathologic_n | 1/13 | 1 | method='exact', top_k=3, value='NX' ×1 |
| search_permissible ajcc_pathologic_stage | 1/13 | 1 | method='exact', top_k=3, value='Stage IV' ×1 |
| search_permissible ajcc_pathologic_t | 1/13 | 1 | top_k=30, value='T3a' ×1 |
| search_permissible uicc_pathologic_t | 1/13 | 1 | top_k=30, value='T3a' ×1 |

### Did the run ever see the answer key's value?

For each categorical item a run got wrong: whether any value the answer key accepts appeared in that run's lookup results for the target attribute.

| wrong item | answer key | runs where a key value was shown | runs where it never was |
|---|---|---|---|
| Ethnicity_Self_Identify → ethnicity \| 'American' | not hispanic or latino | 5 | 0 |
| Ethnicity_Self_Identify → ethnicity \| 'Asian' | not hispanic or latino | 2 | 0 |
| Ethnicity_Self_Identify → ethnicity \| 'Caucasian' | not hispanic or latino | 2 | 0 |
| Ethnicity_Self_Identify → ethnicity \| 'Caucasion' | not hispanic or latino | 2 | 0 |
| Ethnicity_Self_Identify → ethnicity \| 'Indian' | not hispanic or latino | 2 | 0 |
| Ethnicity_Self_Identify → ethnicity \| 'Slavonic' | not hispanic or latino | 2 | 0 |
| Ethnicity_Self_Identify → ethnicity \| 'Vietnam' | not hispanic or latino | 2 | 0 |
| Ethnicity_Self_Identify → ethnicity \| 'WHITE' | not hispanic or latino | 2 | 0 |
| Ethnicity_Self_Identify → ethnicity \| 'White' | not hispanic or latino | 2 | 0 |
| Ethnicity_Self_Identify → ethnicity \| 'white' | not hispanic or latino | 2 | 0 |
| Ethnicity_Self_Identify → race \| 'American' | other | 13 | 0 |
| Ethnicity_Self_Identify → race \| 'Hispanic' | other | 13 | 0 |
| Histologic_Type → primary_diagnosis \| 'Clear cell renal cell carcinoma' | Renal cell adenocarcinoma | 12 | 1 |
| Histologic_Type → primary_diagnosis \| 'non-Clear Cell renal cell carcinoma' | Not Reported\|Unknown | 0 | 13 |
| Race → race \| '' | Unknown\|not reported | 1 | 0 |
| Tumor/Normal → tissue_type \| 'TN' | Normal | 13 | 0 |

## 4. Order and grouping

Turn kinds, one label per turn with calls: T tool loading, D describe study, V source values, L lookups in the GDC model, B Bash, F file tools (Read, Write, ...), S submit, G progress check; ×n repeats.

| run | turn kinds | calls per turn | lookups after first submit | Bash after first submit |
|---|---|---|---|---|
| 1aef45fa | T D V VL×2 B S×2 B S×3 G | 1 1 11 15 5 1 1 1 1 1 1 1 1 | 0 | 1 |
| 1037d3e2 | TD VB VL×2 L B S×6 SG | 2 12 9 8 6 1 1 1 1 1 1 1 2 | 0 | 0 |
| 98ad74ec | T D V VL×2 L×2 B S B S B S×3 SG | 1 1 11 8 8 6 1 1 1 1 1 1 1 1 1 2 | 0 | 2 |
| 0dcb382b | T D V L VL×2 S×2 B×2 S×3 SG | 1 1 11 13 7 2 1 1 1 1 1 1 1 2 | 0 | 2 |
| 767c7c3a | T D V VL×2 L B S×2 B F S×6 G | 1 1 11 8 8 4 1 1 1 1 1 1 1 1 1 1 1 1 | 0 | 1 |
| 21526aa5 | TD V VL×2 L×3 B S×2 B S×2 SG B | 2 11 12 5 1 1 4 1 1 1 1 1 1 2 1 | 0 | 2 |
| f8c77a3a | T D V L×2 B V×2 B×2 S×5 SG | 1 1 11 13 4 1 2 1 1 1 1 1 1 1 1 2 | 0 | 0 |
| b79d605d | T D V VL×2 L×2 B S×3 B S SG | 1 1 11 15 2 1 4 1 1 1 1 1 1 5 | 0 | 1 |
| be2a9981 | T DG V L VL×2 B S×6 G | 1 2 11 13 7 2 1 1 1 1 1 1 1 1 | 0 | 0 |
| e15e95eb | T D V L VL V B S×3 B S×2 G | 1 1 11 13 6 1 1 1 1 1 1 1 1 1 | 0 | 1 |
| c6a89f44 | TD V L VL V S×2 B S×3 SG | 2 11 13 7 1 1 1 1 1 1 1 2 | 0 | 1 |
| 4c6dda96 | TD V L VL V B S×2 B S B S SG B | 2 11 13 7 1 1 1 1 1 1 1 1 2 1 | 0 | 3 |
| 2c6da219 | T D V VL×2 L B S L B S×4 G | 1 1 11 8 8 2 1 1 4 1 1 1 1 1 1 | 4 | 1 |


Turn of the first call of each kind:

| run | first V | first L | first B | first S | first G |
|---|---|---|---|---|---|
| 1aef45fa | 3 | 4 | 6 | 7 | 13 |
| 1037d3e2 | 2 | 3 | 2 | 7 | 13 |
| 98ad74ec | 3 | 4 | 8 | 9 | 16 |
| 0dcb382b | 3 | 4 | 9 | 7 | 14 |
| 767c7c3a | 3 | 4 | 7 | 8 | 18 |
| 21526aa5 | 2 | 3 | 8 | 9 | 14 |
| f8c77a3a | 3 | 4 | 6 | 11 | 16 |
| b79d605d | 3 | 4 | 8 | 9 | 14 |
| be2a9981 | 3 | 4 | 7 | 8 | 2 |
| e15e95eb | 3 | 4 | 7 | 8 | 14 |
| c6a89f44 | 2 | 3 | 8 | 6 | 12 |
| 4c6dda96 | 2 | 3 | 6 | 7 | 13 |
| 2c6da219 | 3 | 4 | 7 | 8 | 15 |


Pairs of runs: shared lookups (Jaccard) 0.70–1.00, mean 0.93. Order agreement for shared lookups made in different turns: 0.92–1.00, mean 0.98 (1 = same order).

## 5. What the runs did with Bash

| run | turn | covers | writes | reads | output |
|---|---|---|---|---|---|
| 1aef45fa | 6 | ages, BMI, tumor size, categories | matches.json | - | 433 |
| 1aef45fa | 9 | tumor size | - | matches.json | 196 answers as JSON |
| 1037d3e2 | 2 | ls | - | - | directory listing |
| 1037d3e2 | 6 | ages | - | - | 43 answers as JSON |
| 98ad74ec | 8 | ages | - | - | 43 answers as JSON |
| 98ad74ec | 10 | BMI, tumor size | $TMPDIR/b1.json, $TMPDIR/b2.json | - | 98 answers as JSON |
| 98ad74ec | 12 | - | - | b2.json | 98 answers as JSON |
| 0dcb382b | 9 | ages, BMI, tumor size | b1.json, b2.json, b3.json | - | too large: Claude Code saved it to a file and showed a preview |
| 0dcb382b | 10 | ages | - | - | 72 26298; 51 18628; 52 18993; 57 20819; 60 21915;  |
| 767c7c3a | 7 | ages | - | - | 43 answers as JSON |
| 767c7c3a | 10 | BMI, tumor size, categories | m.json | - | 310 /tmp/cvm-open-1001/claude-1001 Shell cwd was r |
| 21526aa5 | 8 | ages | - | - | 72:26298 51:18627 52:18993 57:20819 60:21915 67:24 |
| 21526aa5 | 11 | BMI, tumor size | b1.json, b2.json | - | 98 answers as JSON |
| 21526aa5 | 15 | - | - | - | (Bash completed with no output) |
| f8c77a3a | 6 | ls | - | - | directory listing |
| f8c77a3a | 9 | ages, BMI, tumor size | b1.json, b2.json | - | 337 [{"source_attribute": "Age", "target_attribute |
| f8c77a3a | 10 | - | - | b1.json, b2.json | 72 26298 51 18628 52 18993 57 20819 60 21915 67 24 |
| b79d605d | 8 | ages | - | - | 43 answers as JSON |
| b79d605d | 12 | BMI, tumor size | bmi.json | - | 98 answers as JSON |
| be2a9981 | 7 | ages | - | - | 72:26298 51:18628 52:18993 57:20819 60:21915 67:24 |
| e15e95eb | 7 | ages, BMI, tumor size | a.json, b.json | - | 150 answers as JSON |
| e15e95eb | 11 | - | - | b.json | 43 answers as JSON |
| c6a89f44 | 8 | tumor size | - | - | 49 answers as JSON |
| 4c6dda96 | 6 | ages | - | - | 43 answers as JSON |
| 4c6dda96 | 9 | BMI, tumor size, categories | eb.json, ts.json | - | 128 answers as JSON |
| 4c6dda96 | 11 | - | - | - | 196 answers as JSON |
| 4c6dda96 | 14 | - | - | - | (Bash completed with no output) |
| 2c6da219 | 7 | ages | - | - | {72: 26298, 51: 18627, 52: 18993, 57: 20819, 60: 2 |
| 2c6da219 | 10 | tumor size | - | - | 196 answers as JSON |

How each submitted answer got into the submit call: copied from output the model had seen (a script's printout as JSON or a plain 'source target' list, or a file opened with Read), or written by the model directly. A numeric answer equal to its source value counts as copied only if it was printed. Copied categorical answers were still decided by the model, in the script it wrote.

| run | age_conversion | categorical | numeric_identity |
|---|---|---|---|
| 1aef45fa | 0 copied / 44 written | 0 copied / 77 written | 196 copied / 98 written |
| 1037d3e2 | 43 copied / 0 written | 0 copied / 77 written | 0 copied / 294 written |
| 98ad74ec | 43 copied / 0 written | 0 copied / 77 written | 294 copied / 0 written |
| 0dcb382b | 42 copied / 1 written | 0 copied / 77 written | 0 copied / 294 written |
| 767c7c3a | 43 copied / 0 written | 0 copied / 77 written | 0 copied / 294 written |
| 21526aa5 | 42 copied / 1 written | 0 copied / 77 written | 106 copied / 188 written |
| f8c77a3a | 43 copied / 0 written | 0 copied / 77 written | 0 copied / 294 written |
| b79d605d | 43 copied / 0 written | 0 copied / 77 written | 106 copied / 188 written |
| be2a9981 | 42 copied / 1 written | 0 copied / 77 written | 0 copied / 294 written |
| e15e95eb | 43 copied / 0 written | 0 copied / 77 written | 294 copied / 0 written |
| c6a89f44 | 0 copied / 43 written | 0 copied / 77 written | 196 copied / 98 written |
| 4c6dda96 | 43 copied / 0 written | 30 copied / 47 written | 294 copied / 0 written |
| 2c6da219 | 42 copied / 1 written | 0 copied / 77 written | 198 copied / 96 written |

## 6. How the answers were submitted

| run | submit calls, in order (answers) | rejected | resubmitted (changed) |
|---|---|---|---|
| 1aef45fa | Age (44) → BMI (98) → Tumor_Size_cm ×2 targets (98) → Tumor_Size_cm ×2 targets (98) → all categorical columns (77) | Age '': '' is not a value of source column 'Age' | 0 (0) |
| 1037d3e2 | Age (43) → BMI (98) → Tumor_Size_cm (49) → Tumor_Size_cm (49) → Tumor_Size_cm (49) → Tumor_Size_cm (49) → all categorical columns (77) | - | 0 (0) |
| 98ad74ec | Age (43) → BMI (98) → Tumor_Size_cm ×2 targets (98) → Tumor_Size_cm ×2 targets (98) → categorical columns except Ethnicity_Self_Identify (47) → Ethnicity_Self_Identify ×2 targets (30) | - | 0 (0) |
| 0dcb382b | categorical columns except Ethnicity_Self_Identify, Path_Stage_Primary_Tumor_pT (31) → Ethnicity_Self_Identify + Path_Stage_Primary_Tumor_pT (46) → Age (43) → BMI (98) → Tumor_Size_cm ×2 targets (98) → Tumor_Size_cm ×2 targets (98) | - | 0 (0) |
| 767c7c3a | Age (43) → categorical columns except Ethnicity_Self_Identify, Path_Stage_Primary_Tumor_pT (31) → Ethnicity_Self_Identify + Path_Stage_Primary_Tumor_pT (46) → BMI (98) → Tumor_Size_cm (49) → Tumor_Size_cm (49) → Tumor_Size_cm (49) → Tumor_Size_cm (49) | - | 0 (0) |
| 21526aa5 | Age + Gender + Grade + Histologic_Type + Tumor/Normal + Tumor_Focality (55) → Ethnicity_Self_Identify + Path_Stage_Primary_Tumor_pT + Path_Stage_Reg_Lymph_Nodes_pN + Race + Tumor_Stage_Pathological (65) → BMI (98) → Tumor_Size_cm ×2 targets (98) → Tumor_Size_cm ×2 targets (98) | - | 0 (0) |
| f8c77a3a | Age (43) → BMI (98) → Tumor_Size_cm ×2 targets (98) → Tumor_Size_cm ×2 targets (98) → categorical columns except Ethnicity_Self_Identify (47) → Ethnicity_Self_Identify ×2 targets (30) | - | 0 (0) |
| b79d605d | Age (43) → categorical columns except Ethnicity_Self_Identify (47) → Ethnicity_Self_Identify ×2 targets (30) → BMI (98) → Tumor_Size_cm (49) → Tumor_Size_cm (49) → Tumor_Size_cm (49) → Tumor_Size_cm (49) | - | 0 (0) |
| be2a9981 | Age (43) → BMI (98) → categorical columns except Path_Stage_Primary_Tumor_pT, Path_Stage_Reg_Lymph_Nodes_pN, Tumor_Stage_Pathological (47) → Path_Stage_Primary_Tumor_pT + Path_Stage_Reg_Lymph_Nodes_pN + Tumor_Stage_Pathological (30) → Tumor_Size_cm ×2 targets (98) → Tumor_Size_cm ×2 targets (98) | - | 0 (0) |
| e15e95eb | BMI (98) → Tumor_Size_cm ×2 targets (98) → Tumor_Size_cm ×2 targets (98) → Age (43) → all categorical columns (77) | - | 0 (0) |
| c6a89f44 | Age (43) → BMI (98) → Tumor_Size_cm ×2 targets (98) → Tumor_Size_cm ×2 targets (98) → categorical columns except Ethnicity_Self_Identify (47) → Ethnicity_Self_Identify ×2 targets (30) | - | 0 (0) |
| 4c6dda96 | Age (43) → categorical columns except Ethnicity_Self_Identify (47) → BMI + Ethnicity_Self_Identify (128) → Tumor_Size_cm ×2 targets (98) → Tumor_Size_cm ×2 targets (98) | - | 0 (0) |
| 2c6da219 | Age (43) → Tumor_Size_cm ×2 targets (98) → Tumor_Size_cm ×2 targets (98) → BMI (98) → all categorical columns (77) | - | 0 (0) |

## 7. Where the runs part ways

Number of distinct histories after each turn, across 13 runs (1 = all runs identical so far):

|  | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| distinct histories, text + calls + results | 3 | 6 | 9 | 13 | 13 | 13 | 13 | 13 | 13 | 13 | 13 | 13 | 13 | 13 | 13 | 13 | 13 | 13 | 13 |
| distinct histories, call sets only | 3 | 4 | 6 | 12 | 13 | 13 | 13 | 13 | 13 | 13 | 13 | 13 | 13 | 13 | 13 | 13 | 13 | 13 | 13 |


First difference between each pair of runs (78 pairs). Kinds: one run adds a call to the turn ×32; text in one run, tool call in the other ×18; same lookup, different arguments ×12; different tool ×8; wording of text ×3; same tool, different column/attribute ×3; same calls in the turn, different order ×2. Turn of the first difference: turn 1: 44, turn 2: 6, turn 3: 18, turn 4: 10.

Turns each run shares with its closest run before they differ: 1aef45fa 2, 1037d3e2 1, 98ad74ec 2, 0dcb382b 3, 767c7c3a 3, 21526aa5 1, f8c77a3a 3, b79d605d 3, be2a9981 0, e15e95eb 2, c6a89f44 1, 4c6dda96 1, 2c6da219 3.

| run pair | first difference in turn | kind | first run | second run |
|---|---|---|---|---|
| 0dcb382b / 21526aa5 | 1 | one run adds a call to the turn | (nothing) | describe_study{} |
| 0dcb382b / 4c6dda96 | 1 | one run adds a call to the turn | (nothing) | describe_study{} |
| 0dcb382b / be2a9981 | 1 | same lookup, different arguments | ToolSearch{"query": "select:mcp__matcher__describe_attribute,mcp__matc | ToolSearch{"query": "select:mcp__matcher__describe_study,mcp__matcher_ |
| 0dcb382b / c6a89f44 | 1 | one run adds a call to the turn | (nothing) | describe_study{} |
| 1037d3e2 / 0dcb382b | 1 | one run adds a call to the turn | describe_study{} | (nothing) |
| 1037d3e2 / 2c6da219 | 1 | one run adds a call to the turn | describe_study{} | (nothing) |
| 1037d3e2 / 767c7c3a | 1 | one run adds a call to the turn | describe_study{} | (nothing) |
| 1037d3e2 / 98ad74ec | 1 | one run adds a call to the turn | describe_study{} | (nothing) |
| 1037d3e2 / b79d605d | 1 | one run adds a call to the turn | describe_study{} | (nothing) |
| 1037d3e2 / be2a9981 | 1 | same lookup, different arguments | ToolSearch{"query": "select:mcp__matcher__describe_attribute,mcp__matc | ToolSearch{"query": "select:mcp__matcher__describe_study,mcp__matcher_ |
| 1037d3e2 / e15e95eb | 1 | one run adds a call to the turn | describe_study{} | (nothing) |
| 1037d3e2 / f8c77a3a | 1 | one run adds a call to the turn | describe_study{} | (nothing) |
| 1aef45fa / 1037d3e2 | 1 | one run adds a call to the turn | (nothing) | describe_study{} |
| 1aef45fa / 21526aa5 | 1 | one run adds a call to the turn | (nothing) | describe_study{} |
| 1aef45fa / 4c6dda96 | 1 | one run adds a call to the turn | (nothing) | describe_study{} |
| 1aef45fa / be2a9981 | 1 | same lookup, different arguments | ToolSearch{"query": "select:mcp__matcher__describe_attribute,mcp__matc | ToolSearch{"query": "select:mcp__matcher__describe_study,mcp__matcher_ |
| 1aef45fa / c6a89f44 | 1 | one run adds a call to the turn | (nothing) | describe_study{} |
| 21526aa5 / 2c6da219 | 1 | one run adds a call to the turn | describe_study{} | (nothing) |
| 21526aa5 / b79d605d | 1 | one run adds a call to the turn | describe_study{} | (nothing) |
| 21526aa5 / be2a9981 | 1 | same lookup, different arguments | ToolSearch{"query": "select:mcp__matcher__describe_attribute,mcp__matc | ToolSearch{"query": "select:mcp__matcher__describe_study,mcp__matcher_ |
| 21526aa5 / e15e95eb | 1 | one run adds a call to the turn | describe_study{} | (nothing) |
| 21526aa5 / f8c77a3a | 1 | one run adds a call to the turn | describe_study{} | (nothing) |
| 4c6dda96 / 2c6da219 | 1 | one run adds a call to the turn | describe_study{} | (nothing) |
| 767c7c3a / 21526aa5 | 1 | one run adds a call to the turn | (nothing) | describe_study{} |
| 767c7c3a / 4c6dda96 | 1 | one run adds a call to the turn | (nothing) | describe_study{} |
| 767c7c3a / be2a9981 | 1 | same lookup, different arguments | ToolSearch{"query": "select:mcp__matcher__describe_attribute,mcp__matc | ToolSearch{"query": "select:mcp__matcher__describe_study,mcp__matcher_ |
| 767c7c3a / c6a89f44 | 1 | one run adds a call to the turn | (nothing) | describe_study{} |
| 98ad74ec / 21526aa5 | 1 | one run adds a call to the turn | (nothing) | describe_study{} |
| 98ad74ec / 4c6dda96 | 1 | one run adds a call to the turn | (nothing) | describe_study{} |
| 98ad74ec / be2a9981 | 1 | same lookup, different arguments | ToolSearch{"query": "select:mcp__matcher__describe_attribute,mcp__matc | ToolSearch{"query": "select:mcp__matcher__describe_study,mcp__matcher_ |
| 98ad74ec / c6a89f44 | 1 | one run adds a call to the turn | (nothing) | describe_study{} |
| b79d605d / 4c6dda96 | 1 | one run adds a call to the turn | (nothing) | describe_study{} |
| b79d605d / be2a9981 | 1 | same lookup, different arguments | ToolSearch{"query": "select:mcp__matcher__describe_attribute,mcp__matc | ToolSearch{"query": "select:mcp__matcher__describe_study,mcp__matcher_ |
| b79d605d / c6a89f44 | 1 | one run adds a call to the turn | (nothing) | describe_study{} |
| be2a9981 / 2c6da219 | 1 | same lookup, different arguments | ToolSearch{"query": "select:mcp__matcher__describe_study,mcp__matcher_ | ToolSearch{"query": "select:mcp__matcher__describe_attribute,mcp__matc |
| be2a9981 / 4c6dda96 | 1 | same lookup, different arguments | ToolSearch{"query": "select:mcp__matcher__describe_study,mcp__matcher_ | ToolSearch{"query": "select:mcp__matcher__describe_attribute,mcp__matc |
| be2a9981 / c6a89f44 | 1 | same lookup, different arguments | ToolSearch{"query": "select:mcp__matcher__describe_study,mcp__matcher_ | ToolSearch{"query": "select:mcp__matcher__describe_attribute,mcp__matc |
| be2a9981 / e15e95eb | 1 | same lookup, different arguments | ToolSearch{"query": "select:mcp__matcher__describe_study,mcp__matcher_ | ToolSearch{"query": "select:mcp__matcher__describe_attribute,mcp__matc |
| c6a89f44 / 2c6da219 | 1 | one run adds a call to the turn | describe_study{} | (nothing) |
| e15e95eb / 4c6dda96 | 1 | one run adds a call to the turn | (nothing) | describe_study{} |
| e15e95eb / c6a89f44 | 1 | one run adds a call to the turn | (nothing) | describe_study{} |
| f8c77a3a / 4c6dda96 | 1 | one run adds a call to the turn | (nothing) | describe_study{} |
| f8c77a3a / be2a9981 | 1 | same lookup, different arguments | ToolSearch{"query": "select:mcp__matcher__describe_attribute,mcp__matc | ToolSearch{"query": "select:mcp__matcher__describe_study,mcp__matcher_ |
| f8c77a3a / c6a89f44 | 1 | one run adds a call to the turn | (nothing) | describe_study{} |
| 1037d3e2 / 21526aa5 | 2 | text in one run, tool call in the other | Bash{"command": "ls -la"} | Let me list values for the categorical columns. |
| 1037d3e2 / 4c6dda96 | 2 | different tool | Bash{"command": "ls -la"} | list_values{"column": "Age"} |
| 1037d3e2 / c6a89f44 | 2 | different tool | Bash{"command": "ls -la"} | list_values{"column": "Age"} |
| 21526aa5 / 4c6dda96 | 2 | text in one run, tool call in the other | Let me list values for the categorical columns. | list_values{"column": "Age"} |
| 21526aa5 / c6a89f44 | 2 | text in one run, tool call in the other | Let me list values for the categorical columns. | list_values{"column": "Age"} |
| c6a89f44 / 4c6dda96 | 2 | same calls in the turn, different order | list_values{"column": "Race"} | list_values{"column": "Grade"} |
| 0dcb382b / e15e95eb | 3 | text in one run, tool call in the other | list_values{"column": "Age"} | Let me look at the categorical values. |
| 1aef45fa / 0dcb382b | 3 | text in one run, tool call in the other | Let me list values for all relevant columns. | list_values{"column": "Age"} |
| 1aef45fa / 2c6da219 | 3 | text in one run, tool call in the other | Let me list values for all relevant columns. | list_values{"column": "Age"} |
| 1aef45fa / 767c7c3a | 3 | text in one run, tool call in the other | Let me list values for all relevant columns. | list_values{"column": "Age"} |
| 1aef45fa / 98ad74ec | 3 | wording of text | Let me list values for all relevant columns. | Let me list values of all relevant columns. |
| 1aef45fa / b79d605d | 3 | text in one run, tool call in the other | Let me list values for all relevant columns. | list_values{"column": "Age"} |
| 1aef45fa / e15e95eb | 3 | wording of text | Let me list values for all relevant columns. | Let me look at the categorical values. |
| 1aef45fa / f8c77a3a | 3 | text in one run, tool call in the other | Let me list values for all relevant columns. | list_values{"column": "Age"} |
| 767c7c3a / e15e95eb | 3 | text in one run, tool call in the other | list_values{"column": "Age"} | Let me look at the categorical values. |
| 98ad74ec / 0dcb382b | 3 | text in one run, tool call in the other | Let me list values of all relevant columns. | list_values{"column": "Age"} |
| 98ad74ec / 2c6da219 | 3 | text in one run, tool call in the other | Let me list values of all relevant columns. | list_values{"column": "Age"} |
| 98ad74ec / 767c7c3a | 3 | text in one run, tool call in the other | Let me list values of all relevant columns. | list_values{"column": "Age"} |
| 98ad74ec / b79d605d | 3 | text in one run, tool call in the other | Let me list values of all relevant columns. | list_values{"column": "Age"} |
| 98ad74ec / e15e95eb | 3 | wording of text | Let me list values of all relevant columns. | Let me look at the categorical values. |
| 98ad74ec / f8c77a3a | 3 | text in one run, tool call in the other | Let me list values of all relevant columns. | list_values{"column": "Age"} |
| b79d605d / e15e95eb | 3 | text in one run, tool call in the other | list_values{"column": "Age"} | Let me look at the categorical values. |
| e15e95eb / 2c6da219 | 3 | text in one run, tool call in the other | Let me look at the categorical values. | list_values{"column": "Age"} |
| f8c77a3a / e15e95eb | 3 | text in one run, tool call in the other | list_values{"column": "Age"} | Let me look at the categorical values. |
| 0dcb382b / 2c6da219 | 4 | different tool | list_permissible{"attribute": "ethnicity"} | list_values{"column": "BMI", "limit": 100} |
| 0dcb382b / 767c7c3a | 4 | different tool | list_permissible{"attribute": "ethnicity"} | list_values{"column": "BMI", "limit": 100} |
| 0dcb382b / b79d605d | 4 | different tool | list_permissible{"attribute": "ethnicity"} | list_values{"column": "BMI", "limit": 100} |
| 0dcb382b / f8c77a3a | 4 | same tool, different column/attribute | list_permissible{"attribute": "tumor_grade"} | list_permissible{"attribute": "tissue_type"} |
| 767c7c3a / 2c6da219 | 4 | same calls in the turn, different order | list_permissible{"attribute": "tissue_type"} | list_permissible{"attribute": "tumor_grade"} |
| 767c7c3a / b79d605d | 4 | same tool, different column/attribute | list_permissible{"attribute": "ethnicity"} | list_permissible{"attribute": "race"} |
| 767c7c3a / f8c77a3a | 4 | different tool | list_values{"column": "BMI", "limit": 100} | list_permissible{"attribute": "ethnicity"} |
| b79d605d / 2c6da219 | 4 | same tool, different column/attribute | list_permissible{"attribute": "race"} | list_permissible{"attribute": "ethnicity"} |
| f8c77a3a / 2c6da219 | 4 | different tool | list_permissible{"attribute": "ethnicity"} | list_values{"column": "BMI", "limit": 100} |
| f8c77a3a / b79d605d | 4 | different tool | list_permissible{"attribute": "ethnicity"} | list_values{"column": "BMI", "limit": 100} |

## 8. Answers and confidence

36 of 414 items get more than one answer.

| item | answers | answer key | runs correct | mean confidence |
|---|---|---|---|---|
| Age → age_at_diagnosis \| '30' | 10958 ×10; 10957 ×3 | 10957.5 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '31' | 11323 ×10; 11322 ×3 | 11322.75 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '35' | 12784 ×10; 12783 ×3 | 12783.75 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '46' | 16802 ×10; 16801 ×3 | 16801.5 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '47' | 17167 ×10; 17166 ×3 | 17166.75 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '50' | 18262 ×12; 18263 ×1 | 18262.5 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '51' | 18628 ×10; 18627 ×3 | 18627.75 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '54' | 19724 ×10; 19723 ×3 | 19723.5 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '55' | 20089 ×10; 20088 ×3 | 20088.75 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '58' | 21184 ×12; 21185 ×1 | 21184.5 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '59' | 21550 ×10; 21549 ×3 | 21549.75 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '62' | 22646 ×10; 22645 ×3 | 22645.5 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '63' | 23011 ×10; 23010 ×3 | 23010.75 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '66' | 24106 ×12; 24107 ×1 | 24106.5 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '67' | 24472 ×10; 24471 ×3 | 24471.75 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '70' | 25568 ×10; 25567 ×3 | 25567.5 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '71' | 25933 ×10; 25932 ×3 | 25932.75 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '74' | 27028 ×12; 27029 ×1 | 27028.5 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '75' | 27394 ×10; 27393 ×3 | 27393.75 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '78' | 28490 ×10; 28489 ×3 | 28489.5 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '79' | 28855 ×10; 28854 ×3 | 28854.75 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '83' | 30316 ×10; 30315 ×3 | 30315.75 | 13/13 | 0.75 |
| Age → age_at_diagnosis \| '>=90' | 32872 ×12; 32873 ×1 |  | 0/13 | 0.53 |
| Ethnicity_Self_Identify → ethnicity \| 'American' | not hispanic or latino ×8; not reported ×3; NONE ×2 | not hispanic or latino | 8/13 | 0.37 |
| Ethnicity_Self_Identify → ethnicity \| 'Asian' | not hispanic or latino ×11; NONE ×2 | not hispanic or latino | 11/13 | 0.43 |
| Ethnicity_Self_Identify → ethnicity \| 'Caucasian' | not hispanic or latino ×11; NONE ×2 | not hispanic or latino | 11/13 | 0.43 |
| Ethnicity_Self_Identify → ethnicity \| 'Caucasion' | not hispanic or latino ×11; NONE ×2 | not hispanic or latino | 11/13 | 0.43 |
| Ethnicity_Self_Identify → ethnicity \| 'Indian' | not hispanic or latino ×11; NONE ×2 | not hispanic or latino | 11/13 | 0.41 |
| Ethnicity_Self_Identify → ethnicity \| 'Slavonic' | not hispanic or latino ×11; NONE ×2 | not hispanic or latino | 11/13 | 0.46 |
| Ethnicity_Self_Identify → ethnicity \| 'Vietnam' | not hispanic or latino ×11; NONE ×2 | not hispanic or latino | 11/13 | 0.43 |
| Ethnicity_Self_Identify → ethnicity \| 'WHITE' | not hispanic or latino ×11; NONE ×2 | not hispanic or latino | 11/13 | 0.43 |
| Ethnicity_Self_Identify → ethnicity \| 'White' | not hispanic or latino ×11; NONE ×2 | not hispanic or latino | 11/13 | 0.43 |
| Ethnicity_Self_Identify → ethnicity \| 'white' | not hispanic or latino ×11; NONE ×2 | not hispanic or latino | 11/13 | 0.43 |
| Ethnicity_Self_Identify → race \| 'American' | not reported ×11; NONE ×2 | other | 0/13 | 0.32 |
| Ethnicity_Self_Identify → race \| 'Hispanic' | not reported ×11; NONE ×2 | other | 0/13 | 0.33 |
| Race → race \| '' | not reported ×12; NONE ×1 | Unknown\|not reported | 12/13 | 0.43 |


Categorical items: those that change have mean confidence 0.32–0.46; the 64 that never change average 0.86 (lowest 0.49).


Attribute pairs whose mean confidence differs by 0.15 or more between runs (columns in run order):

| pair | lowest | highest | per run |
|---|---|---|---|
| Age → age_at_diagnosis | 0.6 | 0.84 | 0.84 0.79 0.60 0.84 0.79 0.84 0.80 0.60 0.79 0.84 0.80 0.60 0.60 |
| Histologic_Type → primary_diagnosis | 0.48 | 0.65 | 0.55 0.62 0.47 0.62 0.50 0.53 0.65 0.47 0.53 0.60 0.53 0.57 0.57 |
| Tumor_Size_cm → tumor_length_measurement | 0.6 | 0.8 | 0.80 0.75 0.60 0.75 0.75 0.60 0.60 0.60 0.80 0.60 0.60 0.60 0.60 |
| Tumor_Size_cm → tumor_width_measurement | 0.4 | 0.8 | 0.80 0.70 0.40 0.60 0.60 0.40 0.50 0.50 0.75 0.50 0.50 0.40 0.40 |

## 9. Process next to outcome

For each run: some process features, and the answers where it differs from the most common answer across runs.

| run | chart plugin | lookups | described | vocabulary searches | Bash | submits | last submit covers | answers unlike most runs | correct |
|---|---|---|---|---|---|---|---|---|---|
| 1aef45fa | no | 32 | greatest_tumor_dimension, tumor_largest_dimension_diameter, tumor_length_measurement | 2 | 2 | 5 | 10 columns | Ethnicity_Self_Identify → ethnicity ×10, Ethnicity_Self_Identify → race ×2 | 398 |
| 1037d3e2 | yes | 35 | age_at_diagnosis, greatest_tumor_dimension, tumor_largest_dimension_diameter, tumor_length_measurement, tumor_width_measurement | 3 | 2 | 7 | 10 columns | - | 408 |
| 98ad74ec | no | 35 | greatest_tumor_dimension, primary_diagnosis, tumor_largest_dimension_diameter, tumor_length_measurement, tumor_width_measurement | 3 | 3 | 6 | Ethnicity_Self_Identify | Ethnicity_Self_Identify → ethnicity ×1 | 407 |
| 0dcb382b | no | 34 | greatest_tumor_dimension, tumor_largest_dimension_diameter, tumor_length_measurement, tumor_width_measurement | 3 | 2 | 6 | Tumor_Size_cm | - | 408 |
| 767c7c3a | no | 32 | greatest_tumor_dimension, tumor_largest_dimension_diameter, tumor_length_measurement | 2 | 2 | 8 | Tumor_Size_cm | - | 408 |
| 21526aa5 | no | 35 | age_at_diagnosis, greatest_tumor_dimension, tumor_largest_dimension_diameter, tumor_length_measurement, tumor_width_measurement | 5 | 3 | 5 | Tumor_Size_cm | Age → age_at_diagnosis ×18 | 408 |
| f8c77a3a | no | 32 | greatest_tumor_dimension, tumor_largest_dimension_diameter, tumor_length_measurement | 5 | 3 | 6 | Ethnicity_Self_Identify | Ethnicity_Self_Identify → ethnicity ×10, Ethnicity_Self_Identify → race ×2, Race → race ×1 | 397 |
| b79d605d | no | 34 | greatest_tumor_dimension, tumor_largest_dimension_diameter, tumor_length_measurement, tumor_width_measurement | 3 | 2 | 8 | Tumor_Size_cm | - | 408 |
| be2a9981 | no | 34 | greatest_tumor_dimension, tumor_largest_dimension_diameter, tumor_length_measurement, tumor_width_measurement | 3 | 1 | 6 | Tumor_Size_cm | Ethnicity_Self_Identify → ethnicity ×1 | 407 |
| e15e95eb | no | 32 | greatest_tumor_dimension, tumor_largest_dimension_diameter, tumor_length_measurement | 2 | 2 | 5 | 10 columns | Age → age_at_diagnosis ×1 | 408 |
| c6a89f44 | no | 33 | greatest_tumor_dimension, tumor_largest_dimension_diameter, tumor_length_measurement, tumor_width_measurement | 2 | 1 | 6 | Ethnicity_Self_Identify | Age → age_at_diagnosis ×4 | 408 |
| 4c6dda96 | no | 33 | greatest_tumor_dimension, tumor_largest_dimension_diameter, tumor_length_measurement, tumor_width_measurement | 2 | 4 | 5 | Tumor_Size_cm | Age → age_at_diagnosis ×18, Ethnicity_Self_Identify → ethnicity ×1 | 407 |
| 2c6da219 | no | 34 | age_at_diagnosis, greatest_tumor_dimension, tumor_largest_dimension_diameter, tumor_length_measurement, tumor_width_measurement | 2 | 2 | 5 | 10 columns | Age → age_at_diagnosis ×18 | 408 |
