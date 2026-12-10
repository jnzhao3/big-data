# E4 analysis (stages 1 and 2)

Runs analyzed: 109 valid schema-matching runs and 8 value-matching runs; 0 excluded for engine faults. Code: 5cfbc73e1e31349e9fe631eeffd2e2c3e544c277. Outcomes: {'final_table': 109}.

## Checks

- clark Z1 = Z2 bit for bit: True
- Common random numbers: 46 of 46 checks ok
- Flags: [{'step': 'mcdermott:D3x2', 'flags': 'client retry after timeout: driver:30'}]
- Tool calls that raised in schema-matching runs (agent side; the runs count): clark:D1x4 (rank_schema_matches KeyError x1); mcdermott:A5 (rank_schema_matches KeyError x1); wang:D2x1 (preview_domain KeyError x1)

## C1 stability

| study | arm | n_runs | top1_mean | top1_sd | top1_min | top1_max | D_all | D_B | D_initial | fleiss_kappa | columns_changed | columns_off_Z | identical_mapping_pairs | identical_trajectory_pairs | pass@1 | pass@4 | pass^4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clark | Z | 2 | 12.000 | 0.000 | 12.000 | 12.000 | 0.000 |  | 0.000 | 1.000 | 0.000 |  | 1.000 | 1.000 |  |  |  |
| clark | D | 16 | 11.312 | 0.946 | 9.000 | 12.000 | 0.269 | 0.292 | 0.142 | 0.716 | 9.000 | 9.000 | 0.025 | 0.000 | 0.808 | 0.857 | 0.702 |
| clark | T | 8 | 11.625 | 0.518 | 11.000 | 12.000 | 0.234 |  | 0.147 | 0.752 | 8.000 | 8.000 | 0.000 | 0.000 | 0.830 | 0.857 | 0.791 |
| clark | A | 8 | 11.500 | 0.926 | 10.000 | 12.000 | 0.250 |  | 0.000 | 0.736 | 8.000 | 8.000 | 0.036 | 0.000 | 0.821 | 0.857 | 0.745 |
| clark | Qp | 6 | 11.167 | 0.408 | 11.000 | 12.000 | 0.229 |  | 0.125 | 0.758 | 7.000 | 8.000 | 0.067 | 0.000 | 0.798 | 0.857 | 0.719 |
| clark | Q | 6 | 11.833 | 0.408 | 11.000 | 12.000 | 0.183 |  | 0.108 | 0.805 | 7.000 | 7.000 | 0.000 | 0.000 | 0.845 | 0.857 | 0.810 |
| mcdermott | Z | 1 | 9.000 |  | 9.000 | 9.000 |  |  |  |  |  |  |  |  |  |  |  |
| mcdermott | D | 16 | 8.875 | 0.806 | 8.000 | 10.000 | 0.201 | 0.198 | 0.042 | 0.789 | 10.000 | 11.000 | 0.008 | 0.000 | 0.634 | 0.720 | 0.574 |
| mcdermott | T | 6 | 9.167 | 0.408 | 9.000 | 10.000 | 0.164 |  | 0.052 | 0.828 | 7.000 | 10.000 | 0.000 | 0.000 | 0.655 | 0.690 | 0.643 |
| mcdermott | A | 6 | 8.833 | 0.753 | 8.000 | 10.000 | 0.164 |  | 0.000 | 0.828 | 7.000 | 8.000 | 0.000 | 0.000 | 0.631 | 0.690 | 0.576 |
| huang | Z | 1 | 15.000 |  | 15.000 | 15.000 |  |  |  |  |  |  |  |  |  |  |  |
| huang | D | 2 | 14.500 | 0.707 | 14.000 | 15.000 | 0.108 | 0.108 | 0.081 | 0.889 | 4.000 | 11.000 | 0.000 | 0.000 | 0.690 |  |  |
| wang | Z | 1 | 19.000 |  | 19.000 | 19.000 |  |  |  |  |  |  |  |  |  |  |  |
| wang | D | 16 | 19.062 | 0.574 | 18.000 | 20.000 | 0.128 | 0.139 | 0.076 | 0.868 | 9.000 | 10.000 | 0.008 | 0.000 | 0.953 | 0.979 | 0.925 |

## C2 decomposition

Intervals: 95% percentile bootstrap over agent and tool seeds, then also over columns.

| scope | statistic | estimate | ci_seeds | ci_seeds_columns | boot_undefined |
|---|---|---|---|---|---|
| clark | D_B | 0.292 | [0.188, 0.394] | [0.125, 0.500] | 102 |
| clark | D_A | 0.229 | [0.094, 0.369] | [0.044, 0.469] | 47 |
| clark | D_T | 0.242 | [0.135, 0.375] | [0.062, 0.462] | 56 |
| clark | s_agent | 0.049 | [-0.050, 0.156] | [-0.088, 0.216] | 102 |
| clark | s_tool | 0.062 | [-0.050, 0.219] | [-0.100, 0.250] | 102 |
| clark | s_inter | 0.180 | [0.029, 0.347] | [0.000, 0.457] | 102 |
| clark | DA_over_DB | 0.786 | [0.333, 1.167] | [0.200, 1.366] | 103 |
| clark | DT_over_DB | 0.830 | [0.500, 1.171] | [0.333, 1.343] | 103 |
| clark | D_agent_greedy | 0.234 | [0.156, 0.305] | [0.086, 0.398] | 0 |
| clark | D_agent_greedy_over_DB | 0.804 | [0.478, 1.358] | [0.369, 1.696] | 103 |
| clark | D_tool_greedy | 0.250 | [0.179, 0.307] | [0.098, 0.413] | 0 |
| clark | D_tool_greedy_over_DB | 0.857 | [0.556, 1.409] | [0.421, 1.813] | 103 |
| clark | D_Qp | 0.229 | [0.144, 0.288] | [0.062, 0.418] | 2 |
| clark | D_Qp_over_DB | 0.786 | [0.460, 1.299] | [0.279, 1.728] | 105 |
| clark | D_Q | 0.183 | [0.125, 0.250] | [0.048, 0.346] | 1 |
| clark | D_Q_over_DB | 0.629 | [0.384, 1.083] | [0.187, 1.511] | 104 |
| mcdermott | D_B | 0.198 | [0.159, 0.250] | [0.091, 0.337] | 138 |
| mcdermott | D_A | 0.195 | [0.091, 0.273] | [0.059, 0.347] | 75 |
| mcdermott | D_T | 0.218 | [0.150, 0.268] | [0.091, 0.379] | 67 |
| mcdermott | s_agent | -0.020 | [-0.091, 0.052] | [-0.114, 0.082] | 138 |
| mcdermott | s_tool | 0.003 | [-0.068, 0.099] | [-0.108, 0.132] | 138 |
| mcdermott | s_inter | 0.215 | [0.094, 0.318] | [0.052, 0.420] | 138 |
| mcdermott | DA_over_DB | 0.987 | [0.537, 1.399] | [0.389, 1.657] | 138 |
| mcdermott | DT_over_DB | 1.102 | [0.739, 1.507] | [0.626, 1.705] | 138 |
| mcdermott | D_agent_greedy | 0.164 | [0.095, 0.202] | [0.045, 0.311] | 0 |
| mcdermott | D_agent_greedy_over_DB | 0.828 | [0.493, 1.162] | [0.304, 1.543] | 138 |
| mcdermott | D_tool_greedy | 0.164 | [0.112, 0.227] | [0.045, 0.307] | 0 |
| mcdermott | D_tool_greedy_over_DB | 0.828 | [0.517, 1.275] | [0.305, 1.580] | 138 |
| wang | D_B | 0.139 | [0.096, 0.179] | [0.042, 0.257] | 100 |
| wang | D_A | 0.089 | [0.043, 0.149] | [0.012, 0.202] | 47 |
| wang | D_T | 0.134 | [0.077, 0.185] | [0.036, 0.250] | 53 |
| wang | s_agent | 0.005 | [-0.038, 0.041] | [-0.044, 0.070] | 100 |
| wang | s_tool | 0.050 | [-0.004, 0.100] | [-0.030, 0.150] | 100 |
| wang | s_inter | 0.084 | [0.036, 0.168] | [0.004, 0.212] | 100 |
| wang | DA_over_DB | 0.643 | [0.357, 1.020] | [0.152, 1.320] | 102 |
| wang | DT_over_DB | 0.964 | [0.728, 1.279] | [0.511, 1.444] | 102 |
| pooled | D_B | 0.195 | [0.161, 0.230] | [0.121, 0.277] | 331 |
| pooled | D_A | 0.158 | [0.109, 0.209] | [0.082, 0.247] | 169 |
| pooled | D_T | 0.188 | [0.148, 0.232] | [0.111, 0.272] | 172 |
| pooled | s_agent | 0.007 | [-0.029, 0.046] | [-0.042, 0.067] | 331 |
| pooled | s_tool | 0.037 | [-0.006, 0.085] | [-0.026, 0.105] | 331 |
| pooled | s_inter | 0.151 | [0.095, 0.211] | [0.065, 0.250] | 331 |
| pooled | DA_over_DB | 0.811 | [0.583, 1.032] | [0.506, 1.148] | 331 |
| pooled | DT_over_DB | 0.962 | [0.780, 1.154] | [0.696, 1.229] | 331 |

CATANOVA on complete grids:

| scope | n_columns | share_agent | share_tool | share_inter | var_agent | var_tool | var_inter |
|---|---|---|---|---|---|---|---|
| clark | 16.000 | 0.280 | 0.319 | 0.400 | 0.049 | 0.062 | 0.180 |
| mcdermott | 22.000 | 0.134 | 0.224 | 0.642 | -0.020 | 0.003 | 0.215 |
| wang | 28.000 | 0.163 | 0.442 | 0.395 | 0.005 | 0.050 | 0.084 |
| pooled |  | 0.194 | 0.321 | 0.486 |  |  |  |

## C3

Change rate by candidate status (grid runs):

| stratum | n_columns | mean_D | share_changed | mean_off_Z |
|---|---|---|---|---|
| in_candidates | 6 | 0.362 | 1.000 | 0.365 |
| magneto_top1 | 36 | 0.063 | 0.167 | 0.069 |
| not_in_candidates | 6 | 0.329 | 0.667 | 0.490 |
| unannotated | 18 | 0.327 | 0.667 | 0.344 |
- hard_vs_easy:D_D: mean 0.327 vs 0.063, ratio 5.16, permutation p 0.000 (24 vs 36 columns)
- hard_vs_easy:D_off_Z: mean 0.380 vs 0.069, ratio 5.47, permutation p 0.000 (24 vs 36 columns)
- not_easy_vs_easy:D_D: mean 0.334 vs 0.063, ratio 5.27, permutation p 0.000 (30 vs 36 columns)
- not_easy_vs_easy:D_off_Z: mean 0.377 vs 0.069, ratio 5.43, permutation p 0.000 (30 vs 36 columns)
- E1 against E4 on clark: {'n_columns': 10, 'spearman_rho': 0.3615919554296382, 'spearman_p': 0.30457690414157373, 'e1_flagged_unstable_in_e4': 3, 'e1_flagged_present': 3}

Divergence of grid pairs:

| study | pair_type | n_pairs | identical_trajectory | same_final_mapping | first_action_step_median | first_action_before_step3 | final_changed_given_divergent | first_result_call_median | types |
|---|---|---|---|---|---|---|---|---|---|
| clark | A | 24 | 0.000 | 0.125 | 2.000 | 1.000 | 0.875 | 2.000 | {"different_tool": 20, "same_tools_different_args": 4} |
| clark | B | 72 | 0.000 | 0.000 | 2.000 | 1.000 | 1.000 | 1.000 | {"different_tool": 58, "same_tools_different_args": 14} |
| clark | T | 24 | 0.000 | 0.000 | 2.000 | 1.000 | 1.000 | 1.000 | {"different_tool": 19, "same_tools_different_args": 5} |
| mcdermott | A | 24 | 0.000 | 0.042 | 2.000 | 1.000 | 0.958 | 2.000 | {"same_tools_different_args": 6, "different_tool": 18} |
| mcdermott | B | 72 | 0.000 | 0.000 | 2.000 | 1.000 | 1.000 | 1.000 | {"different_tool": 58, "same_tools_different_args": 14} |
| mcdermott | T | 24 | 0.000 | 0.000 | 2.000 | 1.000 | 1.000 | 1.000 | {"different_tool": 20, "same_tools_different_args": 4} |
| wang | A | 24 | 0.000 | 0.042 | 2.000 | 1.000 | 0.958 | 2.000 | {"different_tool": 19, "same_tools_different_args": 5} |
| wang | B | 72 | 0.000 | 0.000 | 2.000 | 1.000 | 1.000 | 1.000 | {"same_tools_different_args": 12, "different_tool": 60} |
| wang | T | 24 | 0.000 | 0.000 | 2.000 | 1.000 | 1.000 | 1.000 | {"same_tools_different_args": 4, "different_tool": 20} |

Agent corrections of Magneto's initial mapping (per run):

| study | arm | n_runs | fixed_per_run | broken_per_run | wrong_to_wrong_per_run | changed_unannotated_per_run |
|---|---|---|---|---|---|---|
| clark | Z | 2 | 2.000 | 0.000 | 0.000 | 2.000 |
| clark | D | 16 | 1.812 | 0.000 | 1.812 | 0.938 |
| clark | T | 8 | 2.250 | 0.000 | 1.750 | 1.125 |
| clark | A | 8 | 1.500 | 0.000 | 1.375 | 0.875 |
| clark | Qp | 6 | 1.833 | 0.000 | 1.833 | 0.833 |
| clark | Q | 6 | 2.500 | 0.000 | 1.833 | 1.667 |
| mcdermott | Z | 1 | 1.000 | 0.000 | 1.000 | 2.000 |
| mcdermott | D | 16 | 0.875 | 0.000 | 0.750 | 2.125 |
| mcdermott | T | 6 | 1.167 | 0.000 | 1.000 | 2.667 |
| mcdermott | A | 6 | 0.833 | 0.000 | 0.667 | 1.333 |
| huang | Z | 1 | 1.000 | 0.000 | 2.000 | 10.000 |
| huang | D | 2 | 1.500 | 0.000 | 1.000 | 4.500 |
| wang | Z | 1 | 1.000 | 0.000 | 0.000 | 2.000 |
| wang | D | 16 | 1.312 | 0.000 | 0.062 | 1.188 |

## C4 perturbations at T=0

| study | run | bitwise_equal | same_final_mapping | columns_changed | top1_minus_Z | first_result_call | first_result_tool | first_result_same_args | first_action_step |
|---|---|---|---|---|---|---|---|---|---|
| clark | clark:P-hash1 | True | True |  | 0 |  |  | None |  |
| clark | clark:P-hash2 | True | True |  | 0 |  |  | None |  |
| clark | clark:P-prompt | False | False | Histologic_Type; Path_Stage_Reg_Lymph_Nodes_pN; Tumor_Site | 0 | 2.000 | rank_schema_matches | False | 2.000 |
| clark | clark:P-row1 | False | False | Histologic_Type; Tumor_Site | 0 | 2.000 | rank_schema_matches | True | 3.000 |
| clark | clark:P-row2 | False | False | Histologic_Type; Path_Stage_Reg_Lymph_Nodes_pN; Tumor_Site | 0 | 1.000 | match_schema | True | 2.000 |
| clark | clark:P-row3 | False | False | Histologic_Type; Path_Stage_Reg_Lymph_Nodes_pN; Tumor_Site | -1 | 1.000 | match_schema | True | 2.000 |
| mcdermott | mcdermott:P-prompt | False | False | History of Hormonal Therapy for Cancer within the Last Five Years?; History of Neo-Adjuvant Treatment to Tumor Specimen Submitted for CPTAC; History of Systemic Chemotherapy?; History or Radiation Therapy for Any Prior Malignancy That Involves Treatment to the Abdomen or Pelvis?; Tumor Residual Disease (for the max diameter of the largest remaining tumor nodule); Tumor Stage (Pathological) Ovary FIGO Staging System | 1 | 2.000 | rank_schema_matches | False | 2.000 |
| mcdermott | mcdermott:P-row1 | False | False | Histological Subtype; History of Hormonal Therapy for Cancer within the Last Five Years? | -1 | 2.000 | rank_schema_matches | True | 3.000 |
| mcdermott | mcdermott:P-row2 | False | False | Histological Subtype | -1 | 2.000 | rank_schema_matches | True | 3.000 |
| mcdermott | mcdermott:P-row3 | False | False | CPTAC Case ID; Histological Subtype; History of Hormonal Therapy for Cancer within the Last Five Years?; History or Radiation Therapy for Any Prior Malignancy That Involves Treatment to the Abdomen or Pelvis?; Ischemia Time for Tumor Tissue; Tumor Residual Disease (for the max diameter of the largest remaining tumor nodule) | 0 | 1.000 | match_schema | True | 2.000 |
| wang | wang:P-prompt | False | False | age; case_id | 0 | 2.000 |  | False | 2.000 |
| wang | wang:P-row1 | False | False | age; case_id; expert_path_review_num_segments; path_diag_to_last_contact_days | 1 | 2.000 | rank_schema_matches | True | 3.000 |
| wang | wang:P-row2 | False | False | case_id; expert_path_review_num_segments; path_diag_to_last_contact_days | 1 | 2.000 | rank_schema_matches | True | 4.000 |
| wang | wang:P-row3 | False | False | age; case_id; expert_path_review_num_segments; path_diag_to_last_contact_days | 1 | 2.000 | rank_schema_matches | True | 3.000 |

## Stage 2 (doc §9.5)

Sampling settings on clark. Every pair of runs differs in both seeds, so each is compared with the grid's D_B; intervals over seeds and columns:

- T=1.0, top_p 1.0 (grid D_B): 0.292 [0.125, 0.500]
- T=1.0, top_p 0.95 (Qp): 0.229 [0.062, 0.418]; share of D_B 0.786 [0.279, 1.728]
- T=0.6, top_p 0.95 (Q): 0.183 [0.048, 0.346]; share of D_B 0.629 [0.187, 1.511]
- T=0 (Z1, Z2): bitwise equal, so 0

Greedy arms, share of D_B that is left:

- clark: agent greedy (T arm) 0.804 [0.369, 1.696]; tools greedy (A arm) 0.857 [0.421, 1.813]
- mcdermott: agent greedy (T arm) 0.828 [0.304, 1.543]; tools greedy (A arm) 0.828 [0.305, 1.580]

Magneto's first output against the final mapping (mean pairwise disagreement within an arm):

| study | arm | n_runs | D_initial | D_all | top1_mean |
|---|---|---|---|---|---|
| clark | D | 16 | 0.142 | 0.269 | 11.312 |
| clark | T | 8 | 0.147 | 0.234 | 11.625 |
| clark | A | 8 | 0.000 | 0.250 | 11.500 |
| clark | Qp | 6 | 0.125 | 0.229 | 11.167 |
| clark | Q | 6 | 0.108 | 0.183 | 11.833 |
| mcdermott | D | 16 | 0.042 | 0.201 | 8.875 |
| mcdermott | T | 6 | 0.052 | 0.164 | 9.167 |
| mcdermott | A | 6 | 0.000 | 0.164 | 8.833 |
| huang | D | 2 | 0.081 | 0.108 | 14.500 |
| wang | D | 16 | 0.076 | 0.128 | 19.062 |

T=0 perturbations by study (against the study's T=0 reference):

- clark P-row: final mapping changed in 3/3; first difference is a tool result for the same call in 3/3 (match_schema 2, rank_schema_matches 1); columns changed [2, 3, 3]
- clark P-prompt: final mapping changed in 1/1; first difference is a tool result for the same call in 0/1; columns changed [3]
- clark P-hash: final mapping changed in 0/2; first difference is a tool result for the same call in 0/2; columns changed [0, 0]
- mcdermott P-row: final mapping changed in 3/3; first difference is a tool result for the same call in 3/3 (rank_schema_matches 2, match_schema 1); columns changed [2, 1, 6]
- mcdermott P-prompt: final mapping changed in 1/1; first difference is a tool result for the same call in 0/1; columns changed [6]
- wang P-row: final mapping changed in 3/3; first difference is a tool result for the same call in 3/3 (rank_schema_matches 3); columns changed [4, 3, 4]
- wang P-prompt: final mapping changed in 1/1; first difference is a tool result for the same call in 0/1; columns changed [2]

Value matching on clark, scored on the 5 attribute pairs the vm_pairs prompt names (15 GDC-VM items; hbench's study-wide headline also counts the pairs never asked for):

| study | arm | n_runs | n_items | micro_mean | micro_sd | micro_min | micro_max | coverage_mean | D | items_changed | identical_prediction_pairs | bitwise_equal_pairs | runs_with_tool_errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clark | V | 6 | 15 | 0.922 | 0.050 | 0.867 | 1.000 | 1.000 | 0.084 | 2 | 0.067 | 0.000 | 3 |
| clark | VZ | 2 | 15 | 0.867 | 0.000 | 0.867 | 0.867 | 1.000 | 0.000 | 0 | 1.000 | 1.000 | 0 |

- clark:V1: rank_value_matches ValueError x1
- clark:V2: rank_value_matches ValidationError x1; rank_value_matches ValueError x1
- clark:V5: rank_value_matches ValueError x1

## Stage-2 rules (doc §9.4, §9.5)

- Rule 1: does not fire. pooled D_B < 0.03: stage 2 moves to krug and wang, and Q becomes T=1.0, top_p 0.95. Value: {'estimate': 0.1955, 'ci': [0.1211, 0.2767]}. Basis: pooled over clark, mcdermott, wang (3 complete grids).
- Rule 2: does not fire. tool-dominated, D_A/D_B < 0.5: A arm on mcdermott first; value-matching block earlier. Value: {'estimate': 0.8105, 'ci': [0.5062, 1.1485]}. Basis: pooled over clark, mcdermott, wang (3 complete grids).
- Rule 3: does not fire. agent-dominated, D_T/D_B < 0.5: T arm on mcdermott first; add the Q arm. Value: {'estimate': 0.9623, 'ci': [0.6958, 1.2294]}. Basis: pooled over clark, mcdermott, wang (3 complete grids).
- Rule 4: does not fire. a study with >= 2 timeouts or truncations: stop its grid, give the time to wang. Value: {}. Basis: per study.
- Rule 5: does not fire. every clark P run bitwise equal to Z: mcdermott's P block runs only row x3. Value: 2/6 bitwise equal. Basis: per study.
- Rule 9.5: does not fire. clark D_Qp or D_Q < 0.1: run that setting 6 times on mcdermott or wang. Value: {'D_Qp': 0.2292, 'D_Q': 0.1833}. Basis: clark.

## Predictions (doc §12; S2.x: doc §9.5)

| id | prediction | observed | verdict |
|---|---|---|---|
| P1 | clark Z1 and Z2 bitwise equal | True | held |
| P2 clark | D_B in [0.05, 0.25] | 0.292 | not held |
| P2 clark | 25%-50% of columns deviate from Z at least once | 0.562 | not held |
| P2 clark | mean top-1 within 1 column of Z; run sd <= 1 | -0.688, sd 0.946 | held |
| P2 clark | Fleiss kappa >= 0.75 | 0.716 | not held |
| P2 mcdermott | D_B in [0.12, 0.3] | 0.198 | held |
| P2 mcdermott | 25%-50% of columns deviate from Z at least once | 0.500 | held |
| P2 mcdermott | mean top-1 within 1 column of Z; run sd <= 1 | -0.125, sd 0.806 | held |
| P2 mcdermott | Fleiss kappa >= 0.75 | 0.789 | held |
| P2 wang | D_B in [0.12, 0.3] | 0.139 | held |
| P2 wang | 25%-50% of columns deviate from Z at least once | 0.357 | held |
| P2 wang | mean top-1 within 1 column of Z; run sd <= 1 | 0.062, sd 0.574 | held |
| P2 wang | Fleiss kappa >= 0.75 | 0.868 | held |
| P3 | >= 95% of runs start with match_schema | 1.000 | held |
| P3 | >= 80% of diverging grid pairs diverge before step 3 | 1.000 | held |
| P3 | <= 10% of grid pairs have identical trajectories | 0.000 | held |
| P3 | clark: 10%-50% of grid pairs have the same final mapping | 0.025 | not held |
| P4 | change rate of hard columns >= 2x Magneto-top-1 columns | ratio 5.47, p 0.000 | held |
| P4 | >= 2 of E1's 3 unstable clark columns also unstable | 3/3 | held |
| P5 | D_A >= 0.25 D_B and D_T >= 0.25 D_B | D_A/D_B 0.811, D_T/D_B 0.962 | held |
| P5 | D_T >= D_A (tools at least as much as the agent) | D_T 0.188, D_A 0.159 | held |
| P5 | small interaction: D_B <= D_A + D_T | 0.196 vs 0.347 | held |
| P6 | agent greedy (T arm) leaves >= 0.5 D_B | 0.804 | held |
| P6 | tools greedy (A arm) leaves <= 0.7 D_B | 0.857 | not held |
| P7 | P-hash: 2/2 bitwise equal to Z | 2/2 | held |
| P7 | row order: final mapping changes in <= 1 of 3 | 3/3 | not held |
| P7 | prompt variant: top-1 within 1 of Z | 0 | held |
| P8 | <= 10% of runs without a final table | 0.000 | held |
| P8 | 0 timeouts on clark and mcdermott; <= 1 on the third study | {} | held |
| P9 | 10%-40% of final-table runs have a claim/state mismatch | needs the E7 claims check | pending |
| P10 | clark sampled runs take 24-30 min | median 27.0 min | held |
| P10 | mcdermott sampled runs take 27-36 min | median 35.0 min | held |
| P10 | huang sampled runs take 35-50 min | median 62.2 min | not held |
| P10 | tool LLM >= 60% of a run | 0.705 | held |
| S2.1 | tail sampling is the main cause: Qp (T=1.0, top_p 0.95) brings clark's D below 0.15 | D_Qp 0.229 [0.062, 0.418]; grid D_B 0.292 [0.125, 0.500] | not held |
| S2.2 | chaos: Q (T=0.6, top_p 0.95) keeps clark's D >= 0.15 | D_Q 0.183 [0.048, 0.346] | held |
| S2.3 | the 3 fragile clark columns (moved by a T=0 perturbation) still vary across Q runs | 3/3 vary (Histologic_Type, Path_Stage_Reg_Lymph_Nodes_pN, Tumor_Site) | held |
| S2.4 | mcdermott agent greedy (T arm): D in [0.18, 0.22] | 0.164 [0.045, 0.311] | not held |
| P6 mcdermott T | agent greedy (T arm) leaves >= 0.5 D_B | 0.828 [0.304, 1.543] | held |
| P6 mcdermott A | tools greedy (A arm) leaves <= 0.7 D_B | 0.828 [0.305, 1.580] | not held |
| P7 mcdermott | row order: final mapping changes in <= 1 of 3 | 3/3 changed; first difference is a tool result for the same call in 3/3 (rank_schema_matches 2, match_schema 1) | not held |
| P7 wang | row order: final mapping changes in <= 1 of 3 | 3/3 changed; first difference is a tool result for the same call in 3/3 (rank_schema_matches 3) | not held |
