import pandas as pd, numpy as np, os, json
from pathlib import Path

DATA_DIR = Path(r"C:\Users\c.charithareddy\Downloads\open+university+learning+analytics+dataset")
OUT_DIR = Path(r"C:\Users\c.charithareddy\OneDrive\Desktop\Documents\Default Project\output\oulad_analysis")
OUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(DATA_DIR.glob('*.csv'))
summary_rows = []
missing_rows = []
dtype_rows = []
dup_rows = []
sample_rows = []

# Known OULAD schema notes for interpretation
schema_notes = {
    'courses.csv': 'Module presentation metadata (module code, presentation code, length).',
    'assessments.csv': 'Assessments per module-presentation (type TMA/CMA/Exam, date, weight).',
    'vle.csv': 'VLE materials/pages (activity type, week availability).',
    'studentInfo.csv': 'Student demographics + registration context + final_result (key outcome table).',
    'studentRegistration.csv': 'Registration/unregistration dates per student-module-presentation.',
    'studentAssessment.csv': 'Student assessment submissions/scores (date_submitted, is_banked, score).',
    'studentVle.csv': 'Student VLE click interactions by date and site (sum_click). Large log table.',
}

for p in files:
    name = p.name
    print(f'Analyzing {name}...')
    # row count fast
    with open(p, 'rb') as f:
        line_count = sum(1 for _ in f)
    row_count = max(line_count - 1, 0)

    # read fully except studentVle (chunked)
    if name.lower() == 'studentvle.csv':
        # sample for dtypes
        sample = pd.read_csv(p, nrows=200000)
        dtypes = sample.dtypes.astype(str).to_dict()
        cols = list(sample.columns)
        col_count = len(cols)
        # missing + duplicates via chunks
        missing = {c:0 for c in cols}
        total = 0
        # for duplicate detection use hash of rows in chunks (memory-safe-ish)
        seen = set()
        dup_count = 0
        # also key duplicates
        key_cols = ['code_module','code_presentation','id_student','id_site','date']
        seen_keys = set()
        key_dup_count = 0
        for chunk in pd.read_csv(p, chunksize=500000):
            total += len(chunk)
            for c in cols:
                missing[c] += int(chunk[c].isna().sum())
            # full row dup
            h = pd.util.hash_pandas_object(chunk, index=False)
            for v in h.values:
                if v in seen:
                    dup_count += 1
                else:
                    seen.add(v)
            # key dup
            if all(k in chunk.columns for k in key_cols):
                kh = pd.util.hash_pandas_object(chunk[key_cols], index=False)
                for v in kh.values:
                    if v in seen_keys:
                        key_dup_count += 1
                    else:
                        seen_keys.add(int(v))
        missing_total = sum(missing.values())
    else:
        df = pd.read_csv(p)
        cols = list(df.columns)
        col_count = len(cols)
        dtypes = df.dtypes.astype(str).to_dict()
        total = len(df)
        missing = {c:int(df[c].isna().sum()) for c in cols}
        missing_total = int(df.isna().sum().sum())
        dup_count = int(df.duplicated().sum())
        key_dup_count = None
        # key duplicate heuristics
        key_map = {
            'courses.csv': ['code_module','code_presentation'],
            'assessments.csv': ['id_assessment'],
            'vle.csv': ['id_site'],
            'studentInfo.csv': ['code_module','code_presentation','id_student'],
            'studentRegistration.csv': ['code_module','code_presentation','id_student'],
            'studentAssessment.csv': ['id_assessment','id_student'],
        }
        k = key_map.get(name)
        if k and all(x in df.columns for x in k):
            key_dup_count = int(df.duplicated(k).sum())
        # samples
        sample_rows.append({'file':name,'sample':df.head(3).to_dict(orient='records')})

    summary_rows.append({
        'file': name,
        'description': schema_notes.get(name,''),
        'rows': row_count,
        'rows_read': total,
        'columns': col_count,
        'column_names': ', '.join(cols),
        'total_missing_cells': missing_total,
        'full_row_duplicate_count': dup_count,
        'key_duplicate_count': key_dup_count,
        'size_bytes': p.stat().st_size,
    })

    for c in cols:
        miss = missing.get(c, 0)
        pct = (miss/total*100) if total else 0
        missing_rows.append({'file':name,'column':c,'dtype':dtypes.get(c,''),'missing_count':miss,'missing_pct':round(pct,4),'non_null_count':total-miss})
        dtype_rows.append({'file':name,'column':c,'dtype':dtypes.get(c,'')})

    dup_rows.append({'file':name,'full_row_duplicates':dup_count,'key_duplicate_count':key_dup_count})

# Build reports
summary_df = pd.DataFrame(summary_rows)
missing_df = pd.DataFrame(missing_rows)
dup_df = pd.DataFrame(dup_rows)

# Suitability / leakage / availability analysis (manual, evidence-based)
availability = pd.DataFrame([
    {'item':'Attendance (daily/class attendance %)', 'available':'No (not directly provided)', 'evidence':'No attendance table/column in OULAD. VLE click logs exist (studentVle.csv) which can be used as engagement proxy, not actual attendance.'},
    {'item':'Study hours', 'available':'No (not directly provided)', 'evidence':'No study-hours field. Possible weak proxies: sum_click and date-span of VLE activity (engagement), but not study hours.'},
    {'item':'Internal assessment marks', 'available':'Partial/Yes (assessment scores)', 'evidence':'studentAssessment.csv has score, date_submitted, is_banked; assessments.csv defines assessment_type (TMA/CMA/Exam), date, weight. TMAs/CMAs can act as internal/continuous assessments; Exam is final assessment.'},
    {'item':'Demographics/background', 'available':'Yes', 'evidence':'studentInfo.csv: gender, region, highest_education, imd_band, age_band, disability, num_of_prev_attempts, studied_credits.'},
    {'item':'Academic performance/progress', 'available':'Yes', 'evidence':'studentAssessment.csv scores + assessments metadata; final_result in studentInfo.csv; registration/unregistration timing.'},
    {'item':'Engagement/behavior', 'available':'Yes', 'evidence':'studentVle.csv (daily sum_click by site/date) and vle.csv activity types.'},
    {'item':'Final outcome / pass-fail', 'available':'Yes', 'evidence':'studentInfo.csv final_result values include Pass/Fail/Withdrawn/Distinction (per OULAD).'},
])

inputs = pd.DataFrame([
    {'feature_source':'studentInfo.csv','candidate_input':'gender, region, highest_education, imd_band, age_band, disability','suitability':'Good (known at registration/start)','leakage_risk':'Low'},
    {'feature_source':'studentInfo.csv','candidate_input':'num_of_prev_attempts, studied_credits','suitability':'Good (known at start)','leakage_risk':'Low'},
    {'feature_source':'studentRegistration.csv','candidate_input':'date_registration; registration status before start; early unregistration flag (time-capped)','suitability':'Use with caution/time cutoff','leakage_risk':'Medium if using future unregistration info'},
    {'feature_source':'studentAssessment.csv + assessments.csv','candidate_input':'scores/submit timing/count for assessments due BEFORE prediction cutoff (e.g., first TMAs/CMAs); cumulative average so far','suitability':'Very good for early warning if time-capped','leakage_risk':'HIGH if using assessments due after cutoff, Exam, or full-course aggregates'},
    {'feature_source':'studentVle.csv + vle.csv','candidate_input':'sum_click counts in early weeks (e.g., first N weeks), active days, activity-type engagement before cutoff','suitability':'Good engagement proxy (early-window)','leakage_risk':'HIGH if using full-course clicks including post-outcome period'},
    {'feature_source':'courses.csv','candidate_input':'module_presentation_length (context only)','suitability':'Context feature / not predictive alone','leakage_risk':'Low'},
    {'feature_source':'studentInfo.csv','candidate_input':'final_result','suitability':'NOT an input feature','leakage_risk':'TARGET/OUTCOME LEAKAGE'},
])

targets = pd.DataFrame([
    {'candidate_target':'final_result == Withdrawn','definition':'Binary: 1 if Withdrawn else 0','pros':'Clear withdrawal-risk label; common in OULAD literature','cons':'Withdrawn may happen at different times; need cutoff to avoid using post-withdrawal behavior','recommended':'Possible (with time-based cutoff)'},
    {'candidate_target':'final_result in {Withdrawn, Fail}','definition':'Binary: 1 if Withdrawn/Fail else 0','pros':'Common "at-risk" definition; aligns with early warning','cons':'Mixes two outcomes; still needs temporal cutoff; Distinction/Pass treated as not-at-risk','recommended':'Yes - common choice (define clearly)'},
    {'candidate_target':'final_result == Fail','definition':'Binary: 1 if Fail else 0','pros':'Simple','cons':'Ignores Withdrawn students (also at-risk) and timing issues','recommended':'Less preferred alone'},
    {'candidate_target':'Early dropout by date (from date_unregistration)','definition':'Binary: 1 if unregistered by chosen early cutoff','pros':'Truly early-warning oriented','cons':'Needs careful definition; unregistration date may be missing for completers','recommended':'Good alternative if defined prospectively'},
])

leakage = pd.DataFrame([
    {'risk':'Using final_result as input','severity':'Critical','notes':'final_result is the outcome/target source.'},
    {'risk':'Using full-course assessment aggregates','severity':'High','notes':'Including Exam scores or TMAs submitted after prediction point leaks future info.'},
    {'risk':'Using full-course VLE clicks','severity':'High','notes':'Clicks after prediction cutoff or after withdrawal/fail point leak outcome-related behavior.'},
    {'risk':'Using date_unregistration without cutoff','severity':'High','notes':'Unregistration date reveals dropout outcome/time.'},
    {'risk':'Using post-cutoff derived features','severity':'High','notes':'Any feature computed using data after the chosen early-warning prediction point (e.g., end-of-course).'},
    {'risk':'Random row split when same student appears across module-presentations','severity':'Medium','notes':'studentInfo has student-module-presentation rows; same id_student can appear multiple times. Group split by id_student may be needed depending on design.'},
    {'risk':'Assessment banked/late submission handling','severity':'Medium','notes':'is_banked and missing scores need careful interpretation; do not impute outcome-bearing fields blindly.'},
    {'risk':'Temporal leakage in target definition','severity':'Medium','notes':'If predicting "at risk at week 4", features must only use weeks 0-4.'},
])

# Save
summary_df.to_csv(OUT_DIR/'oulad_file_summary.csv', index=False)
missing_df.to_csv(OUT_DIR/'oulad_missing_values.csv', index=False)
dup_df.to_csv(OUT_DIR/'oulad_duplicates.csv', index=False)
availability.to_csv(OUT_DIR/'oulad_feature_availability.csv', index=False)
inputs.to_csv(OUT_DIR/'oulad_candidate_inputs.csv', index=False)
targets.to_csv(OUT_DIR/'oulad_target_candidates.csv', index=False)
leakage.to_csv(OUT_DIR/'oulad_leakage_risks.csv', index=False)

# Markdown report
lines = []
lines.append('# OULAD Dataset Analysis (Inspection Only)')
lines.append('')
lines.append('**Dataset folder:** `'+str(DATA_DIR)+'`')
lines.append('**Analysis output:** `'+str(OUT_DIR)+'`')
lines.append('')
lines.append('**Note:** Inspection/analysis only. No existing project dataset modified. No synthetic records generated. No models trained.')
lines.append('')
lines.append('## 1. Files, row counts, column counts')
lines.append(summary_df[['file','rows','columns','total_missing_cells','full_row_duplicate_count','key_duplicate_count','size_bytes']].to_markdown(index=False))
lines.append('')
lines.append('## 2. Column names and data types')
for name in summary_df['file']:
    sub = missing_df[missing_df['file']==name][['column','dtype','non_null_count','missing_count','missing_pct']]
    lines.append(f'### {name}')
    lines.append(sub.to_markdown(index=False))
    lines.append('')
lines.append('## 3. Missing values / duplicates')
lines.append(dup_df.to_markdown(index=False))
lines.append('')
lines.append('## 4. Assessment / academic performance columns')
lines.append('- `assessments.csv`: `assessment_type` (TMA/CMA/Exam), `date` (due day), `weight` (Exam=100; other assessments sum to 100).')
lines.append('- `studentAssessment.csv`: `id_assessment`, `id_student`, `date_submitted`, `is_banked`, `score` (0-100 style score).')
lines.append('- `studentInfo.csv`: `final_result` (Pass/Fail/Withdrawn/Distinction), `num_of_prev_attempts`, `studied_credits`.')
lines.append('- `studentRegistration.csv`: `date_registration`, `date_unregistration` (dropout/withdrawal timing signal; leakage-sensitive).')
lines.append('- `studentVle.csv`: `sum_click`, `date` (engagement proxy).')
lines.append('')
lines.append('## 5. Availability check (attendance/study hours/internal assessment)')
lines.append(availability.to_markdown(index=False))
lines.append('')
lines.append('## 6. Candidate inputs for Student Performance Early Warning System')
lines.append(inputs.to_markdown(index=False))
lines.append('')
lines.append('## 7. Suitable target for At-Risk prediction')
lines.append(targets.to_markdown(index=False))
lines.append('')
lines.append('## 8. Data leakage risks')
lines.append(leakage.to_markdown(index=False))
lines.append('')
lines.append('## 9. Key observations / recommendations (no training performed)')
lines.append('- OULAD is relational (7 CSVs). For an early-warning model, you must define a prediction cutoff (e.g., week 4/8/12) and build features using only data available before cutoff.')
lines.append('- `studentVle.csv` is large (~10.6M rows) and will require aggregation (e.g., clicks per week/window) before modeling.')
lines.append('- No direct attendance or study-hours columns exist; VLE clicks are only an engagement proxy.')
lines.append('- Internal assessment marks exist (TMA/CMA scores), but Exam/full-course aggregates are leakage-prone depending on cutoff.')
lines.append('- `final_result` is the natural outcome source; recommended at-risk label is typically `Withdrawn/Fail` vs `Pass/Distinction`, but must be defined explicitly.')
lines.append('- Same `id_student` appears across modules/presentations; use group-aware splits when appropriate.')
lines.append('- Do not claim real-world validity without independent real-student validation; OULAD is a specific OU context.')

report_md = OUT_DIR/'oulad_analysis_report.md'
report_md.write_text('\n'.join(lines), encoding='utf-8')

with pd.ExcelWriter(OUT_DIR/'oulad_analysis_report.xlsx', engine='openpyxl') as w:
    summary_df.to_excel(w, sheet_name='File_Summary', index=False)
    missing_df.to_excel(w, sheet_name='Missing_Values', index=False)
    dup_df.to_excel(w, sheet_name='Duplicates', index=False)
    availability.to_excel(w, sheet_name='Availability', index=False)
    inputs.to_excel(w, sheet_name='Candidate_Inputs', index=False)
    targets.to_excel(w, sheet_name='Target_Candidates', index=False)
    leakage.to_excel(w, sheet_name='Leakage_Risks', index=False)

print('DONE')
print('Files:', [p.name for p in sorted(OUT_DIR.glob('*'))])
