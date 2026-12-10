See the final schema matches for `clark.csv` against GDC. No data was materialized.

| Source Attribute | Target Attribute | Status | Reason |
|---|---|---|---|
| `BMI` | `bmi` | ✅ OK | Exact match |
| `Race` | `race` | ✅ OK | Exact match |
| `Tumor_Focality` | `tumor_focality` | ✅ OK | Exact match |
| `Gender` | `gender` | ✅ OK | Exact match |
| `Tumor_Stage_Pathological` | `ajcc_pathologic_stage` | ✅ OK | Overall pathologic stage |
| `Grade` | `tumor_grade` | ✅ OK | Tumor grade |
| `Path_Stage_Primary_Tumor_pT` | `ajcc_pathologic_t` | ✅ OK | Pathologic T category |
| `Age` | `age_at_index` | ✅ OK | Best fit; source time point unspecified |
| `Tumor_Size_cm` | `greatest_tumor_dimension` | ⚠️ AI-corrected | From `tumor_length_measurement`; assumes largest dimension |
| `Ethnicity_Self_Identify` | `ethnicity` | ⚠️ AI-corrected | From `race`; partial match. Race labels do not imply non-Hispanic ethnicity. |
| `Path_Stage_Reg_Lymph_Nodes_pN` | `ajcc_pathologic_n` | ⚠️ AI-corrected | From `peripancreatic_lymph_nodes_positive`; pN is a stage, not a count |
| `Case_ID` | `submitter_id` (case) | ⚠️ AI-corrected | From `cases`; project-specific case identifier |
| `Tumor_Site_Other` | — | ⚠️ AI-corrected | Removed `laterality`; free text mixes location and side |
| `Tumor/Normal` | `tissue_type` | ⚠️ AI-corrected | From `tumor_regression_grade`; tumor vs. normal tissue |
| `Histologic_Type` | `primary_diagnosis` | ⚠️ AI-corrected | From `cog_renal_stage`; histology, not stage |
| `Tumor_Site` | — | ⚠️ AI-corrected | Removed `greatest_tumor_dimension`; no direct match for kidney pole |