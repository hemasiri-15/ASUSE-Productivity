
# EDA-01: Overall Productivity and Group Comparisons

Status: Completed
Dataset: ASUSE 2023-24
Primary sample: 504,304 establishments
Unique PSUs: 16,584
Outcome: asinh_gva_per_worker

## Overall statistics

Weighted mean: 9.576056
Weighted median: 9.729134
Weighted SD: 0.992237

Unweighted mean: 9.700671
Unweighted median: 9.855347
Unweighted SD: 0.956797

## Main observations

- Weighted and unweighted descriptive estimates differ.
- Urban establishments have a higher weighted transformed
  productivity mean than rural establishments.
- Computer and internet users have higher weighted transformed
  productivity means than non-users.
- Manufacturing has a lower weighted transformed productivity
  mean than trade and other services.

## Methodological limitations

- These comparisons are descriptive, not causal.
- Differences have not yet been adjusted for other characteristics.
- Ownership and proprietor-gender mappings require verification
  against the original questionnaire/codebook.
- ICT count applicability must be distinguished from ICT usage.

## Output files

- EDA01_overall_productivity.csv
- EDA01_all_group_comparisons.csv
- EDA01_productivity_by_broad_activity.csv
- EDA01_productivity_by_rural_urban.csv
- EDA01_productivity_by_ownership_204.csv
- EDA01_productivity_by_proprietor_gender.csv
- EDA01_productivity_by_uses_computer.csv
- EDA01_productivity_by_uses_internet.csv
- EDA01_metadata.json
