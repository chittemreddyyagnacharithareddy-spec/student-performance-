# OULAD Dataset Inspection & Analysis Report

- **Dataset folder (inspected, not modified):** `C:/Users/c.charithareddy/Downloads/open+university+learning+analytics+dataset`
- **Project existing dataset:** NOT modified
- **Synthetic records:** NOT generated
- **Model training:** NOT performed (inspection/analysis only)

## 1) CSV files, row counts, column counts
| file | rows | columns | total_missing_cells | full_row_duplicate_count | key_duplicate_count | size_bytes |
| --- | --- | --- | --- | --- | --- | --- |
| assessments.csv | 206 | 6 | 0 | 0 | 0 | 8211 |
| courses.csv | 22 | 3 | 0 | 0 | 0 | 526 |
| studentAssessment.csv | 173912 | 5 | 0 | 0 | 0 | 5690483 |
| studentInfo.csv | 32593 | 12 | 0 | 0 | 0 | 3462763 |
| studentRegistration.csv | 32593 | 5 | 0 | 0 | 0 | 1132550 |
| studentVle.csv | 10655280 | 6 | 0 | 787170 | 2195960 | 453836331 |
| vle.csv | 6364 | 6 | 0 | 0 | 0 | 270612 |

## 2) Column names and data types (per file)
### assessments.csv
| column | dtype | missing_count | missing_pct |
| --- | --- | --- | --- |
| code_module | str | 0 | 0.0 |
| code_presentation | str | 0 | 0.0 |
| id_assessment | int64 | 0 | 0.0 |
| assessment_type | str | 0 | 0.0 |
| date | str | 0 | 0.0 |
| weight | float64 | 0 | 0.0 |

### courses.csv
| column | dtype | missing_count | missing_pct |
| --- | --- | --- | --- |
| code_module | str | 0 | 0.0 |
| code_presentation | str | 0 | 0.0 |
| module_presentation_length | int64 | 0 | 0.0 |

### studentAssessment.csv
| column | dtype | missing_count | missing_pct |
| --- | --- | --- | --- |
| id_assessment | int64 | 0 | 0.0 |
| id_student | int64 | 0 | 0.0 |
| date_submitted | int64 | 0 | 0.0 |
| is_banked | int64 | 0 | 0.0 |
| score | str | 0 | 0.0 |

### studentInfo.csv
| column | dtype | missing_count | missing_pct |
| --- | --- | --- | --- |
| code_module | str | 0 | 0.0 |
| code_presentation | str | 0 | 0.0 |
| id_student | int64 | 0 | 0.0 |
| gender | str | 0 | 0.0 |
| region | str | 0 | 0.0 |
| highest_education | str | 0 | 0.0 |
| imd_band | str | 0 | 0.0 |
| age_band | str | 0 | 0.0 |
| num_of_prev_attempts | int64 | 0 | 0.0 |
| studied_credits | int64 | 0 | 0.0 |
| disability | str | 0 | 0.0 |
| final_result | str | 0 | 0.0 |

### studentRegistration.csv
| column | dtype | missing_count | missing_pct |
| --- | --- | --- | --- |
| code_module | str | 0 | 0.0 |
| code_presentation | str | 0 | 0.0 |
| id_student | int64 | 0 | 0.0 |
| date_registration | str | 0 | 0.0 |
| date_unregistration | str | 0 | 0.0 |

### studentVle.csv
| column | dtype | missing_count | missing_pct |
| --- | --- | --- | --- |
| code_module | str | 0 | 0.0 |
| code_presentation | str | 0 | 0.0 |
| id_student | int64 | 0 | 0.0 |
| id_site | int64 | 0 | 0.0 |
| date | int64 | 0 | 0.0 |
| sum_click | int64 | 0 | 0.0 |

### vle.csv
| column | dtype | missing_count | missing_pct |
| --- | --- | --- | --- |
| id_site | int64 | 0 | 0.0 |
| code_module | str | 0 | 0.0 |
| code_presentation | str | 0 | 0.0 |
| activity_type | str | 0 | 0.0 |
| week_from | str | 0 | 0.0 |
| week_to | str | 0 | 0.0 |

## 3) Missing values and duplicate records
### 3a. Missing values
- Pandas NaN nulls: **0 across all files** (no empty/null cells detected as NaN).
- However, OULAD uses `"?"` placeholders in some fields (must be treated as missing/unknown):
| file | column | question_mark_count | question_mark_pct | note |
| --- | --- | --- | --- | --- |
| assessments.csv | date | 11 | 5.3398 |  '?' used as placeholder/missing |
| studentAssessment.csv | score | 173 | 0.0995 |  '?' used as placeholder/missing |
| studentInfo.csv | imd_band | 1111 | 3.4087 |  '?' used as placeholder/missing |
| studentRegistration.csv | date_registration | 45 | 0.1381 |  '?' used as placeholder/missing |
| studentRegistration.csv | date_unregistration | 22521 | 69.0977 |  '?' used as placeholder/missing |
| vle.csv | week_from | 5243 | 82.3853 |  '?' used as placeholder/missing |
| vle.csv | week_to | 5243 | 82.3853 |  '?' used as placeholder/missing |

### 3b. Duplicate records
| file | full_row_duplicates | key_duplicate_count |
| --- | --- | --- |
| assessments.csv | 0 | 0 |
| courses.csv | 0 | 0 |
| studentAssessment.csv | 0 | 0 |
| studentInfo.csv | 0 | 0 |
| studentRegistration.csv | 0 | 0 |
| studentVle.csv | 787170 | 2195960 |
| vle.csv | 0 | 0 |

Notes:
- `studentVle.csv` has significant full-row duplicates (787,170) and key duplicates (2,195,960) on (`code_module`,`code_presentation`,`id_student`,`id_site`,`date`). These should be aggregated (e.g., sum clicks) during feature engineering; do not alter source files.
- `studentAssessment.csv` has 0 full-row duplicates and 0 key duplicates on (`id_assessment`,`id_student`).

## 4) Student assessment and academic performance columns
- **assessments.csv:** `assessment_type` (TMA/CMA/Exam), `date` (due day relative to module start; Exam dates may be missing in source conventions), `weight` (Exams 100%; other assessments sum to 100%), `id_assessment`, module/presentation keys.
- **studentAssessment.csv:** `score` (0-100), `date_submitted` (days relative to start), `is_banked` (previously banked result flag), linked by `id_assessment`+`id_student`.
- **studentInfo.csv:** `final_result` (Distinction/Pass/Fail/Withdrawn), `num_of_prev_attempts`, `studied_credits`.
- **studentRegistration.csv:** `date_registration`, `date_unregistration` (withdrawal timing; many "?" = not unregistered).
- **courses.csv:** `module_presentation_length` (context).
- **studentVle.csv / vle.csv:** engagement signals (`sum_click`, `activity_type`, `date`) — behavioral, not marks.

## 5) Inputs suitable for Student Performance Early Warning System (use with time cutoff)
| feature_source | candidate_input | suitability | leakage_risk |
| --- | --- | --- | --- |
| studentInfo.csv | gender, region, highest_education, imd_band, age_band, disability | Good (known at registration/start) | Low |
| studentInfo.csv | num_of_prev_attempts, studied_credits | Good (known at start) | Low |
| studentRegistration.csv | date_registration; registration status before start; early unregistration flag (time-capped) | Use with caution/time cutoff | Medium if using future unregistration info |
| studentAssessment.csv + assessments.csv | scores/submit timing/count for assessments due BEFORE prediction cutoff (e.g., first TMAs/CMAs); cumulative average so far | Very good for early warning if time-capped | HIGH if using assessments due after cutoff, Exam, or full-course aggregates |
| studentVle.csv + vle.csv | sum_click counts in early weeks (e.g., first N weeks), active days, activity-type engagement before cutoff | Good engagement proxy (early-window) | HIGH if using full-course clicks including post-outcome period |
| courses.csv | module_presentation_length (context only) | Context feature / not predictive alone | Low |
| studentInfo.csv | final_result | NOT an input feature | TARGET/OUTCOME LEAKAGE |

## 6) Suitable target variable for At-Risk prediction
| candidate_target | definition | pros | cons | recommended |
| --- | --- | --- | --- | --- |
| final_result == Withdrawn | Binary: 1 if Withdrawn else 0 | Clear withdrawal-risk label; common in OULAD literature | Withdrawn may happen at different times; need cutoff to avoid using post-withdrawal behavior | Possible (with time-based cutoff) |
| final_result in {Withdrawn, Fail} | Binary: 1 if Withdrawn/Fail else 0 | Common "at-risk" definition; aligns with early warning | Mixes two outcomes; still needs temporal cutoff; Distinction/Pass treated as not-at-risk | Yes - common choice (define clearly) |
| final_result == Fail | Binary: 1 if Fail else 0 | Simple | Ignores Withdrawn students (also at-risk) and timing issues | Less preferred alone |
| Early dropout by date (from date_unregistration) | Binary: 1 if unregistered by chosen early cutoff | Truly early-warning oriented | Needs careful definition; unregistration date may be missing for completers | Good alternative if defined prospectively |

Recommended (common OULAD early-warning definition): **At_Risk = 1 if final_result in {Fail, Withdrawn} else 0** (Pass/Distinction = 0). This must be documented clearly. For true early warning, also define a prediction point (e.g., week 4/8) and use only pre-cutoff features.

## 7) Data leakage risks
| risk | severity | notes |
| --- | --- | --- |
| Using final_result as input | Critical | final_result is the outcome/target source. |
| Using full-course assessment aggregates | High | Including Exam scores or TMAs submitted after prediction point leaks future info. |
| Using full-course VLE clicks | High | Clicks after prediction cutoff or after withdrawal/fail point leak outcome-related behavior. |
| Using date_unregistration without cutoff | High | Unregistration date reveals dropout outcome/time. |
| Using post-cutoff derived features | High | Any feature computed using data after the chosen early-warning prediction point (e.g., end-of-course). |
| Random row split when same student appears across module-presentations | Medium | studentInfo has student-module-presentation rows; same id_student can appear multiple times. Group split by id_student may be needed depending on design. |
| Assessment banked/late submission handling | Medium | is_banked and missing scores need careful interpretation; do not impute outcome-bearing fields blindly. |
| Temporal leakage in target definition | Medium | If predicting "at risk at week 4", features must only use weeks 0-4. |

## 8) Availability of attendance, study hours, internal assessment, assignment marks
| item | available | evidence |
| --- | --- | --- |
| Attendance (daily/class attendance %) | No (not directly provided) | No attendance table/column in OULAD. VLE click logs exist (studentVle.csv) which can be used as engagement proxy, not actual attendance. |
| Study hours | No (not directly provided) | No study-hours field. Possible weak proxies: sum_click and date-span of VLE activity (engagement), but not study hours. |
| Internal assessment marks | Partial/Yes (assessment scores) | studentAssessment.csv has score, date_submitted, is_banked; assessments.csv defines assessment_type (TMA/CMA/Exam), date, weight. TMAs/CMAs can act as internal/continuous assess... |
| Demographics/background | Yes | studentInfo.csv: gender, region, highest_education, imd_band, age_band, disability, num_of_prev_attempts, studied_credits. |
| Academic performance/progress | Yes | studentAssessment.csv scores + assessments metadata; final_result in studentInfo.csv; registration/unregistration timing. |
| Engagement/behavior | Yes | studentVle.csv (daily sum_click by site/date) and vle.csv activity types. |
| Final outcome / pass-fail | Yes | studentInfo.csv final_result values include Pass/Fail/Withdrawn/Distinction (per OULAD). |

## 9) Key observations / recommendations
| topic | observation |
| --- | --- |
| Structure | OULAD is relational (7 CSVs) linked by keys: code_module/code_presentation, id_student, id_assessment, id_site. Modeling requires feature engineering/aggregation to a student-mo... |
| Scale | studentVle.csv is large (10,655,280 rows). Aggregation (e.g., clicks by week/window, active days) is needed before ML. |
| Missing values | No NaN nulls detected by pandas, BUT placeholder "?" values exist: studentInfo.imd_band (1,111), studentRegistration.date_unregistration (22,521; expected for non-unregistered/c... |
| Duplicates | No full-row duplicates in core tables except studentVle.csv (787,170 full-row duplicates; 2,195,960 duplicate key rows on module/presentation/student/site/date). studentVle dupl... |
| Attendance/study hours | Not directly available. No attendance or study-hours columns. VLE sum_click/date activity is an engagement proxy only (not attendance/study time). |
| Internal/assignment marks | Available via studentAssessment.csv score joined to assessments.csv. assessment_type distinguishes TMA (Tutor Marked Assessment), CMA (Computer Marked Assessment), and Exam. TMA... |
| Target | Natural outcome is studentInfo.final_result (Pass=12,361; Withdrawn=10,156; Fail=7,052; Distinction=3,024). Common at-risk label: Withdrawn+Fail vs Pass+Distinction (binary). Mu... |
| Leakage | Major leakage risks: using final_result, post-cutoff assessments/clicks, Exam scores, or unregistration date without a time cutoff. Same id_student appears across modules/presen... |
| Real-world validity | OULAD is a specific Open University UK context (2013-2014 modules). Results cannot be claimed as real-world accuracy for other institutions without independent validation. |

## Files saved in this analysis folder
- `oulad_analysis_report.md` (this report)
- `oulad_analysis_report.xlsx`
- `oulad_file_summary.csv`
- `oulad_missing_values.csv`
- `oulad_placeholder_missing.csv`
- `oulad_duplicates.csv`
- `oulad_feature_availability.csv`
- `oulad_candidate_inputs.csv`
- `oulad_target_candidates.csv`
- `oulad_leakage_risks.csv`
- `oulad_key_observations.csv`
- `analyze_oulad.py` (inspection script)