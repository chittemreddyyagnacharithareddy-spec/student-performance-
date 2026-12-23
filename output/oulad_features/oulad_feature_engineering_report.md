# OULAD Week-4 Feature Engineering Report

- Rows: 27515
- Columns: 38
- Prediction cutoff: End of Week 4 (day <= 28)
- Prediction record: Student-module-presentation
- No synthetic records generated.
- No model training performed.

## Target distribution
At_Risk
0    15378
1    12137

## Missing values
                         column  missing_count  missing_pct
                       imd_band           1027         3.73
             avg_score_by_week4           7913        28.76
             min_score_by_week4           7913        28.76
             max_score_by_week4           7913        28.76
             std_score_by_week4           7913        28.76
avg_days_early_submission_week4           7907        28.74
    weighted_avg_score_by_week4           7913        28.76
       submission_rate_by_week4           4988        18.13
           vle_first_active_day            898         3.26
            vle_last_active_day            898         3.26

## VLE duplicate audit
{
  "raw_rows": 10655280,
  "rows_within_cutoff": 2847851,
  "exact_duplicate_rows_excluded": 175524,
  "unique_rows_after_exact_deduplication": 2672327,
  "rows_after_student_site_day_aggregation": 2307032,
  "duplicate_handling": "Exact duplicate rows removed using SQLite primary key. Remaining records sharing student/site/day were summed."
}

## Leakage controls
- final_result excluded from input features
- Exam scores excluded
- Post-cutoff assessments excluded
- Post-cutoff VLE activity excluded
- Students already withdrawn by Week 4 excluded
- Exact VLE duplicate rows removed
- VLE records aggregated by student/site/day
- Student IDs excluded from model predictors