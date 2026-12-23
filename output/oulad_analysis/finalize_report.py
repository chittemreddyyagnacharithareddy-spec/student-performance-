import pandas as pd
from pathlib import Path

OUT = Path(r"C:\Users\c.charithareddy\OneDrive\Desktop\Documents\Default Project\output\oulad_analysis")
DATA = Path(r"C:\Users\c.charithareddy\Downloads\open+university+learning+analytics+dataset")

summary = pd.read_csv(OUT/'oulad_file_summary.csv')
missing = pd.read_csv(OUT/'oulad_missing_values.csv')
dups = pd.read_csv(OUT/'oulad_duplicates.csv')
avail = pd.read_csv(OUT/'oulad_feature_availability.csv')
inputs = pd.read_csv(OUT/'oulad_candidate_inputs.csv')
targets = pd.read_csv(OUT/'oulad_target_candidates.csv')
leakage = pd.read_csv(OUT/'oulad_leakage_risks.csv')

# augment missing/quality notes with placeholder '?' checks
placeholder_rows = []
for name in summary['file']:
    df = pd.read_csv(DATA/name)
    q = (df.astype(str) == '?').sum()
    q = q[q>0]
    for col, cnt in q.items():
        placeholder_rows.append({'file':name,'column':col,'question_mark_count':int(cnt),'question_mark_pct':round(cnt/len(df)*100,4),'note':" '?' used as placeholder/missing"})
placeholder = pd.DataFrame(placeholder_rows)
placeholder.to_csv(OUT/'oulad_placeholder_missing.csv', index=False)

# key observations
obs = pd.DataFrame([
    {'topic':'Structure','observation':'OULAD is relational (7 CSVs) linked by keys: code_module/code_presentation, id_student, id_assessment, id_site. Modeling requires feature engineering/aggregation to a student-module-presentation grain.'},
    {'topic':'Scale','observation':'studentVle.csv is large (10,655,280 rows). Aggregation (e.g., clicks by week/window, active days) is needed before ML.'},
    {'topic':'Missing values','observation':'No NaN nulls detected by pandas, BUT placeholder "?" values exist: studentInfo.imd_band (1,111), studentRegistration.date_unregistration (22,521; expected for non-unregistered/completers), studentRegistration.date_registration (45), vle.week_from/week_to (5,243 each), studentAssessment.score (173). These must be handled explicitly.'},
    {'topic':'Duplicates','observation':'No full-row duplicates in core tables except studentVle.csv (787,170 full-row duplicates; 2,195,960 duplicate key rows on module/presentation/student/site/date). studentVle duplicates should be investigated/aggregated during feature engineering (not by modifying source).'},
    {'topic':'Attendance/study hours','observation':'Not directly available. No attendance or study-hours columns. VLE sum_click/date activity is an engagement proxy only (not attendance/study time).'},
    {'topic':'Internal/assignment marks','observation':'Available via studentAssessment.csv score joined to assessments.csv. assessment_type distinguishes TMA (Tutor Marked Assessment), CMA (Computer Marked Assessment), and Exam. TMAs/CMAs are suitable as internal/assignment-like marks when time-capped.'},
    {'topic':'Target','observation':'Natural outcome is studentInfo.final_result (Pass=12,361; Withdrawn=10,156; Fail=7,052; Distinction=3,024). Common at-risk label: Withdrawn+Fail vs Pass+Distinction (binary). Must be defined explicitly and paired with a prediction cutoff.'},
    {'topic':'Leakage','observation':'Major leakage risks: using final_result, post-cutoff assessments/clicks, Exam scores, or unregistration date without a time cutoff. Same id_student appears across modules/presentations (group-aware split recommended).'},
    {'topic':'Real-world validity','observation':'OULAD is a specific Open University UK context (2013-2014 modules). Results cannot be claimed as real-world accuracy for other institutions without independent validation.'},
])
obs.to_csv(OUT/'oulad_key_observations.csv', index=False)

# markdown (manual)
def df_to_md(df):
    cols = list(df.columns)
    lines = []
    lines.append('| ' + ' | '.join(cols) + ' |')
    lines.append('| ' + ' | '.join(['---']*len(cols)) + ' |')
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if pd.isna(v): v = ''
            s = str(v).replace('\n',' ').replace('|','/')
            if len(s) > 180: s = s[:177]+'...'
            vals.append(s)
        lines.append('| ' + ' | '.join(vals) + ' |')
    return '\n'.join(lines)

md = []
md.append('# OULAD Dataset Inspection & Analysis Report')
md.append('')
md.append('- **Dataset folder (inspected, not modified):** `C:/Users/c.charithareddy/Downloads/open+university+learning+analytics+dataset`')
md.append('- **Project existing dataset:** NOT modified')
md.append('- **Synthetic records:** NOT generated')
md.append('- **Model training:** NOT performed (inspection/analysis only)')
md.append('')
md.append('## 1) CSV files, row counts, column counts')
md.append(df_to_md(summary[['file','rows','columns','total_missing_cells','full_row_duplicate_count','key_duplicate_count','size_bytes']]))
md.append('')
md.append('## 2) Column names and data types (per file)')
for name in summary['file']:
    sub = missing[missing['file']==name][['column','dtype','missing_count','missing_pct','question_mark_count'] if 'question_mark_count' in missing.columns else ['column','dtype','missing_count','missing_pct']]
    md.append(f'### {name}')
    md.append(df_to_md(sub))
    md.append('')
md.append('## 3) Missing values and duplicate records')
md.append('### 3a. Missing values')
md.append('- Pandas NaN nulls: **0 across all files** (no empty/null cells detected as NaN).')
md.append('- However, OULAD uses `"?"` placeholders in some fields (must be treated as missing/unknown):')
md.append(df_to_md(placeholder))
md.append('')
md.append('### 3b. Duplicate records')
md.append(df_to_md(dups))
md.append('')
md.append('Notes:')
md.append('- `studentVle.csv` has significant full-row duplicates (787,170) and key duplicates (2,195,960) on (`code_module`,`code_presentation`,`id_student`,`id_site`,`date`). These should be aggregated (e.g., sum clicks) during feature engineering; do not alter source files.')
md.append('- `studentAssessment.csv` has 0 full-row duplicates and 0 key duplicates on (`id_assessment`,`id_student`).')
md.append('')
md.append('## 4) Student assessment and academic performance columns')
md.append('- **assessments.csv:** `assessment_type` (TMA/CMA/Exam), `date` (due day relative to module start; Exam dates may be missing in source conventions), `weight` (Exams 100%; other assessments sum to 100%), `id_assessment`, module/presentation keys.')
md.append('- **studentAssessment.csv:** `score` (0-100), `date_submitted` (days relative to start), `is_banked` (previously banked result flag), linked by `id_assessment`+`id_student`.')
md.append('- **studentInfo.csv:** `final_result` (Distinction/Pass/Fail/Withdrawn), `num_of_prev_attempts`, `studied_credits`.')
md.append('- **studentRegistration.csv:** `date_registration`, `date_unregistration` (withdrawal timing; many "?" = not unregistered).')
md.append('- **courses.csv:** `module_presentation_length` (context).')
md.append('- **studentVle.csv / vle.csv:** engagement signals (`sum_click`, `activity_type`, `date`) — behavioral, not marks.')
md.append('')
md.append('## 5) Inputs suitable for Student Performance Early Warning System (use with time cutoff)')
md.append(df_to_md(inputs))
md.append('')
md.append('## 6) Suitable target variable for At-Risk prediction')
md.append(df_to_md(targets))
md.append('')
md.append('Recommended (common OULAD early-warning definition): **At_Risk = 1 if final_result in {Fail, Withdrawn} else 0** (Pass/Distinction = 0). This must be documented clearly. For true early warning, also define a prediction point (e.g., week 4/8) and use only pre-cutoff features.')
md.append('')
md.append('## 7) Data leakage risks')
md.append(df_to_md(leakage))
md.append('')
md.append('## 8) Availability of attendance, study hours, internal assessment, assignment marks')
md.append(df_to_md(avail))
md.append('')
md.append('## 9) Key observations / recommendations')
md.append(df_to_md(obs))
md.append('')
md.append('## Files saved in this analysis folder')
md.append('- `oulad_analysis_report.md` (this report)')
md.append('- `oulad_analysis_report.xlsx`')
md.append('- `oulad_file_summary.csv`')
md.append('- `oulad_missing_values.csv`')
md.append('- `oulad_placeholder_missing.csv`')
md.append('- `oulad_duplicates.csv`')
md.append('- `oulad_feature_availability.csv`')
md.append('- `oulad_candidate_inputs.csv`')
md.append('- `oulad_target_candidates.csv`')
md.append('- `oulad_leakage_risks.csv`')
md.append('- `oulad_key_observations.csv`')
md.append('- `analyze_oulad.py` (inspection script)')

(OUT/'oulad_analysis_report.md').write_text('\n'.join(md), encoding='utf-8')

with pd.ExcelWriter(OUT/'oulad_analysis_report.xlsx', engine='openpyxl') as w:
    summary.to_excel(w, sheet_name='File_Summary', index=False)
    missing.to_excel(w, sheet_name='Missing_Values', index=False)
    placeholder.to_excel(w, sheet_name='Placeholder_Missing', index=False)
    dups.to_excel(w, sheet_name='Duplicates', index=False)
    avail.to_excel(w, sheet_name='Availability', index=False)
    inputs.to_excel(w, sheet_name='Candidate_Inputs', index=False)
    targets.to_excel(w, sheet_name='Target_Candidates', index=False)
    leakage.to_excel(w, sheet_name='Leakage_Risks', index=False)
    obs.to_excel(w, sheet_name='Key_Observations', index=False)

print('ok')
