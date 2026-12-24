"""
Apply ML to pathogenicity of missense variants of SLC19A2 (Rogers syndrome / TRMA)
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import gzip
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedGroupKFold  # group-aware CV instead of RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline # to avoid leakage
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, roc_auc_score
from Bio.Align import substitution_matrices  # for full BLOSUM62
from xgboost import XGBClassifier
import os, time
import argparse # for easier and more reproducible pipeline without my original peths to files

parser = argparse.ArgumentParser(description="SLC19A2 missense pathogenicity pipeline")
parser.add_argument('--data-dir', default='data/raw', help='folder with the three input files')
parser.add_argument('--out-dir', default='results', help='folder for output tables and figures')
args = parser.parse_args()

# Input files (download links are in README.md)
am_path = os.path.abspath(os.path.join(args.data_dir, 'AlphaMissense_hg38.tsv.gz'))
gnomad_path = os.path.abspath(os.path.join(args.data_dir, 'gnomad_slc19a2.csv'))
vcf_path = os.path.abspath(os.path.join(args.data_dir, 'clinvar.vcf.gz'))

# All outputs (csv, png) are saved to the current directory -> switch to the output folder
os.makedirs(args.out_dir, exist_ok=True)
os.chdir(args.out_dir)

df_gnomad = pd.read_csv(gnomad_path)
clinvar_data = []

# Recording the ClinVar date, because database is updated regularly

print("ClinVar file date:", time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(vcf_path))))

positive_sig = {'Pathogenic', 'Likely_pathogenic', 'Pathogenic/Likely_pathogenic'}
negative_sig = {'Benign', 'Likely_benign', 'Benign/Likely_benign'}

# Since we deal with .gz-file, we need to extract data
with gzip.open(vcf_path, 'rt') as f:
    for line in f:
        if line.startswith('##fileDate'):
            print("ClinVar release date (VCF header):", line.strip().split('=')[1])
        if line.startswith('##') or line.startswith('#CHROM'): # skipping metadata & titles
            continue

        parts = line.strip().split('\t')
        chrom, pos, var_id, ref, alt, _, _, info = parts[:8]   # keeping  Variation ID (needed for deduplication)

        info_dict = {} # it will be more conveniebt to make a dictionary for quick access instead of "key=value"
        for item in info.split(';'): # here we separate the pairs "key=value" from the "info" column which includes strings "key=value; key=value"
            if '=' in item:
                k, v = item.split('=', 1)
                info_dict[k] = v
            else:
                info_dict[item] = True

        mc = info_dict.get('MC', '') # in 'MC' we have info about the type of mutation, we need to extract solely missense variants for the task
        if 'missense_variant' not in mc:
            continue

        # In this analysis we decided to keep SNV only, so multi-allelic ALT would be deleted
        if info_dict.get('CLNVC') != 'single_nucleotide_variant' or ',' in alt:
            continue

        cl_data = info_dict.get('CLNSIG', '')
        if cl_data in positive_sig:
            label = 1 # pathogenic variant -> 1
        elif cl_data in negative_sig:
            label = 0 # benign -> 0
        elif cl_data == 'Uncertain_significance' or cl_data.startswith('Conflicting'):
            label = np.nan # not used for training, saved separately below
        else:
            continue # risk factor, drug response, etc.

        geneinfo = info_dict.get('GENEINFO', '').split(':')[0]
        alt_allele = alt.split(',')[0]

        # Save clean data
        clinvar_data.append({
            'ID': var_id,                                       
            'CHROM': chrom, 'POS': int(pos), 'REF': ref,
            'ALT': alt_allele,'GENEINFO': geneinfo,
            'CLNREVSTAT': info_dict.get('CLNREVSTAT', ''),
            'CLNSIG': cl_data,
            'Label': label
        })

# Transform list of dicts into a df form
df_clinvar = pd.DataFrame(clinvar_data).drop_duplicates('ID')
df_clinvar_all = df_clinvar.copy()   # all ClinVar classes: needed to show ClinVar status of gnomAD variants

# In this analisys we need to focus on whether one allele has labels of different classes (if it does, we exclude it from training)
key_cols = ['CHROM', 'POS', 'REF', 'ALT']
labeled = df_clinvar[df_clinvar['Label'].notna()]
n_classes = labeled.groupby(key_cols)['Label'].nunique().rename('n_classes').reset_index()
conflict_alleles = n_classes[n_classes['n_classes'] > 1][key_cols]
labeled = labeled.merge(conflict_alleles.assign(_bad=1), on=key_cols, how='left')
labeled[labeled['_bad'] == 1].drop(columns='_bad').to_csv('variants_conflicting_alleles.csv', index=False)
labeled = labeled[labeled['_bad'].isna()].drop(columns='_bad').drop_duplicates(key_cols)   # same allele, same class -> keep one
df_unlabeled = df_clinvar[df_clinvar['Label'].isna()]            # VUS + Conflicting, kept for the application step
df_unlabeled.to_csv('variants_vus_conflicting_raw.csv', index=False)
df_clinvar = labeled
print("Labeled alleles:", len(df_clinvar), "| excluded (conflicting labels):", len(conflict_alleles))

if 'VEP Annotation' in df_gnomad.columns:
    df_gnomad = df_gnomad[df_gnomad['VEP Annotation'].astype(str).str.contains('missense', case=False, na=False)].copy()
else:
    df_gnomad = df_gnomad.iloc[0:0]

# gnomAD ID looks like "1-12345-A-G" -> same key (CHROM, POS, REF, ALT) as ClinVar/AlphaMissense
gn_parts = df_gnomad['gnomAD ID'].astype(str).str.replace('^chr', '', regex=True).str.extract(r'^([0-9XYM]+)-(\d+)-([ACGT])-([ACGT])$')
df_gnomad[key_cols] = gn_parts.values
df_gnomad = df_gnomad.dropna(subset=key_cols).copy()
df_gnomad['POS'] = df_gnomad['POS'].astype(int)

clinvar_keys = set(zip(df_clinvar['CHROM'], df_clinvar['POS'], df_clinvar['REF'], df_clinvar['ALT']))
clinvar_keys |= set(zip(df_unlabeled['CHROM'], df_unlabeled['POS'], df_unlabeled['REF'], df_unlabeled['ALT']))
clinvar_keys |= set(zip(df_gnomad['CHROM'], df_gnomad['POS'], df_gnomad['REF'], df_gnomad['ALT']))
am_filtered = [] # Start working with alpha missense data

# AlphaMissense contains every possible substitution, so the largest residue number seen
# for a transcript = protein length -> needed for a correct relative position
max_pos = {}

with gzip.open(am_path, 'rt') as f:
    for line in f:
        if line.startswith('#'):
            continue

        parts = line.strip().split('\t')
        if len(parts) < 9:
            continue

        chrom = parts[0].replace('chr', '') # in AM - "chr1" while in CV - "1", so we'd better remove the 'chr'-prefix
        pos = int(parts[1])
        ref = parts[2]
        alt = parts[3]

        # track protein length for every transcript (must be done for all rows, not only matched ones)
        tr = parts[6]
        aa_pos = int(parts[7][1:-1])
        if aa_pos > max_pos.get(tr, 0):
            max_pos[tr] = aa_pos

        if (chrom, pos, ref, alt) in clinvar_keys:
            am_filtered.append({
                'CHROM': chrom, 'POS': pos, 'REF': ref, 'ALT': alt,
                'transcript_id': tr, 
                'protein_variant': parts[7], 'am_pathogenicity': float(parts[8])
            })

df_am = pd.DataFrame(am_filtered)
if not df_am.empty:
    # one row per allele (an allele can be annotated by several transcripts) -> keep the longest protein
    df_am['prot_len'] = df_am['transcript_id'].map(max_pos)
    df_am = df_am.sort_values('prot_len', ascending=False).drop_duplicates(key_cols)

if not df_am.empty: # merging two dfs: df_clinvar from previous step & df_am
    df_merged = pd.merge(df_am, df_clinvar, on=['CHROM', 'POS', 'REF', 'ALT'], how='inner')
else:
    print("No intersection of ClinVar and AlphaMissense data!")
    df_merged = pd.DataFrame(columns=['am_pathogenicity', 'protein_variant', 'GENEINFO', 'Label'])

"""
Grantham-матрица оценивает физико-химические различия между аминокислотами для прогноза патогенности мутаций,
а матрица BLOSUM62 основана на эволюционной частоте замен и используется для выравнивания последовательностей.
В нашей задаче важно учитывать обе матрицы для учёта 2 сигналов, которые друг друга дополняют:
1) локальные физ-химические изменения важно учитывать, так как мы рассматриваем ген,
кодирующий трансмембранный транспортёр (THTR-1);
2) глобальная эволюционная допустимость изменений
"""
# Loading full blosum62 from biopython
blosum62 = substitution_matrices.load("BLOSUM62")

# Loading full Grantham params
GRANTHAM_PROPS = {
    'A': (0.00, 8.1,  31.0), 'R': (0.65, 10.5, 124.0), 'N': (1.33, 11.6, 56.0),
    'D': (1.38, 13.0, 54.0), 'C': (2.75, 5.5,  55.0),  'Q': (0.89, 10.5, 85.0),
    'E': (0.92, 12.3, 83.0), 'G': (0.74, 9.0,  3.0),   'H': (0.58, 10.4, 96.0),
    'I': (0.00, 5.2,  111.0),'L': (0.00, 4.9,  111.0), 'K': (0.33, 11.3, 119.0),
    'M': (0.00, 5.7,  105.0),'F': (0.00, 5.2,  132.0), 'P': (0.39, 8.0,  32.5),
    'S': (1.42, 9.2,  32.0), 'T': (0.71, 8.6,  61.0),  'W': (0.13, 5.4,  170.0),
    'Y': (0.20, 6.2,  136.0),'V': (0.00, 5.9,  84.0)
}

def get_blosum62_score(wt, mut):
    if pd.isna(wt) or pd.isna(mut): return np.nan
    wt, mut = str(wt).upper(), str(mut).upper()
    try:
        return float(blosum62[wt, mut])
    except (KeyError, IndexError):
        return np.nan # handling stop-codons (*) or unknown aminoacids (X)

def get_grantham_distance(wt, mut):
    if pd.isna(wt) or pd.isna(mut): return np.nan
    wt, mut = str(wt).upper(), str(mut).upper()
    if wt == mut: return 0.0
    if wt not in GRANTHAM_PROPS or mut not in GRANTHAM_PROPS:
        return np.nan

    c1, p1, v1 = GRANTHAM_PROPS[wt]
    c2, p2, v2 = GRANTHAM_PROPS[mut]

    dist = 50.723 * (1.833 * (c1 - c2)**2 + 0.1018 * (p1 - p2)**2 + 0.000399 * (v1 - v2)**2) ** 0.5 # alpha=1.833, beta=0.1018, gamma=0.000399; 50.723 = Grantham's scaling factor (scale 5-215)
    return dist

def calculate_features(row):
    pv = row['protein_variant']
    if pd.isna(pv) or len(pv) < 3:
        return pd.Series([np.nan, np.nan, np.nan]) # protection from empty

    ref_aa = pv[0]
    pos = int(pv[1:-1])
    alt_aa = pv[-1]

    # Calculate needed features using functions we built above in the code
    grantham = get_grantham_distance(ref_aa, alt_aa)
    blosum = get_blosum62_score(ref_aa, alt_aa)
    rel_pos = pos / row['prot_len']

    return pd.Series([grantham, blosum, rel_pos])

df_merged[['grantham', 'blosum', 'rel_position']] = df_merged.apply(calculate_features, axis=1)

# VUS / Conflicting: same features as for labeled variants + original ClinVar classification (CLNSIG)
df_unl = df_unlabeled.merge(df_am, on=key_cols, how='inner')
df_unl[['grantham', 'blosum', 'rel_position']] = df_unl.apply(calculate_features, axis=1)
df_unl = df_unl.dropna(subset=['grantham', 'blosum', 'am_pathogenicity', 'rel_position'])
df_unl.to_csv('variants_vus_conflicting.csv', index=False)
print("VUS/Conflicting with features:", df_unl.shape, "\n", df_unl['CLNSIG'].value_counts())

# We now have full and accurate matrices -> no need in strings with no calculated features e.g. stop-codons
rows_before = len(df_merged)
df_merged = df_merged.dropna(subset=['grantham', 'blosum', 'am_pathogenicity', 'rel_position'])
print(f"Удалено строк с неполными данными: {rows_before - len(df_merged)}")

df_merged.to_csv('variants_labeled.csv', index=False)
print("Class balance (1 = pathogenic):\n", df_merged['Label'].value_counts(normalize=True).round(3))

features = ['am_pathogenicity', 'grantham', 'blosum', 'rel_position']

# SLC19A2 is the application target -> keeping it out of training/testing completely
df_slc = df_merged[df_merged['GENEINFO'] == 'SLC19A2']
df_merged = df_merged[(df_merged['GENEINFO'] != 'SLC19A2') & (~df_merged['CLNREVSTAT'].isin(['', 'no_assertion_criteria_provided', 'no_classification_provided', 'no_classifications_from_unflagged_records']))]

X = df_merged[features]
y = df_merged['Label'].astype(int)
print("Feature matrix X:", X.shape, ", y:", y.shape)

unique_genes = df_merged['GENEINFO'].unique()
train_genes, test_genes = train_test_split(unique_genes, test_size=0.3, random_state=42) # 30% since enough sample size

train_mask = df_merged['GENEINFO'].isin(train_genes)
X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[~train_mask], y[~train_mask]
groups_train = df_merged.loc[train_mask, 'GENEINFO']
print("X_train:", X_train.shape, ", X_test:", X_test.shape)
print("Genes train / test:", len(train_genes), "/", len(test_genes))

# Protection from leakage
pipeline = make_pipeline(StandardScaler(), LogisticRegression(random_state=42, class_weight='balanced'))

cv_strategy = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
param_grid = {'logisticregression__C': [0.01, 0.1, 1.0, 10.0]}

grid_search = GridSearchCV(pipeline, param_grid, cv=cv_strategy, scoring='f1', n_jobs=-1)
grid_search.fit(X_train, y_train, groups=groups_train)

best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1:", f1_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, best_model.predict_proba(X_test)[:, 1]))
print("Classification Report:", classification_report(y_test, y_pred))

am_pred = (X_test['am_pathogenicity'] >= 0.56).astype(int)
print("Baseline AlphaMissense only -> accuracy:", accuracy_score(y_test, am_pred),
      ", F1:", f1_score(y_test, am_pred),
      ", ROC-AUC:", roc_auc_score(y_test, X_test['am_pathogenicity']))

# XGBoost (same genes-aware CV as for logistic regression)
scale_pos = (y_train == 0).sum() / (y_train == 1).sum()   # analogue of class_weight='balanced'
xgb = XGBClassifier(objective='binary:logistic', tree_method='hist', scale_pos_weight=scale_pos,
                    eval_metric='logloss', random_state=42, n_jobs=1)
xgb_grid = {'max_depth': [3, 5], 'n_estimators': [200, 400], 'learning_rate': [0.05, 0.1]}
grid_xgb = GridSearchCV(xgb, xgb_grid, cv=cv_strategy, scoring='f1', n_jobs=-1)
grid_xgb.fit(X_train, y_train, groups=groups_train)
xgb_model = grid_xgb.best_estimator_

y_pred_xgb = xgb_model.predict(X_test)
print("XGBoost best params:", grid_xgb.best_params_)
print("XGBoost -> Accuracy:", accuracy_score(y_test, y_pred_xgb),
      ", F1:", f1_score(y_test, y_pred_xgb),
      ", ROC-AUC:", roc_auc_score(y_test, xgb_model.predict_proba(X_test)[:, 1]))

# final model is chosen by CV score on train genes (not on the test set)
print("CV F1: LogReg", round(grid_search.best_score_, 4), "| XGBoost", round(grid_xgb.best_score_, 4))
final_model = xgb_model if grid_xgb.best_score_ > grid_search.best_score_ else best_model
print("Final model:", "XGBoost" if final_model is xgb_model else "LogisticRegression")

cm = confusion_matrix(y_test, final_model.predict(X_test))
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Benign', 'Pathogenic'], yticklabels=['Benign', 'Pathogenic'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion matrix on test genes')
plt.savefig('ml_confusion_matrix.png')

# Implementation on SLC19A2

if len(df_gnomad) > 0 and not df_am.empty:
    df_gnomad = df_gnomad.merge(df_am, on=key_cols, how='inner')      # adds protein_variant, am_pathogenicity, prot_len
    df_gnomad[['grantham', 'blosum', 'rel_position']] = df_gnomad.apply(calculate_features, axis=1)
    df_gnomad = df_gnomad.dropna(subset=features).copy()
    # ClinVar status of every gnomAD variant (original CLNSIG); no record -> 'not in ClinVar'
    df_gnomad = df_gnomad.merge(df_clinvar_all.drop_duplicates(key_cols)[key_cols + ['CLNSIG']], on=key_cols, how='left')
    df_gnomad['CLNSIG'] = df_gnomad['CLNSIG'].fillna('not in ClinVar')

if len(df_gnomad) > 0:
    X_gnomad = df_gnomad[features]

    predictions = final_model.predict_proba(X_gnomad)[:, 1]

    df_gnomad['ML_Pathogenicity_Score'] = predictions
    df_gnomad = df_gnomad.sort_values(by='ML_Pathogenicity_Score', ascending=False)
    df_gnomad.to_csv('slc19a2_ranked_variants.csv', index=False)

    print("Топ-5 скрыто патогенных вариантов гена SLC19A2:")
    print(df_gnomad[['gnomAD ID', 'HGVS Consequence', 'ML_Pathogenicity_Score']].head().to_string())

    # (1) control table: SLC19A2 variants with known ClinVar classification (not used in training)
    if len(df_slc) > 0:
        df_ctrl = df_slc.copy()
        df_ctrl['ML_Pathogenicity_Score'] = final_model.predict_proba(df_ctrl[features])[:, 1]
        df_ctrl = df_ctrl[['protein_variant', 'ML_Pathogenicity_Score', 'am_pathogenicity', 'CLNSIG', 'Label']] \
            .sort_values('ML_Pathogenicity_Score', ascending=False)
        print("Контрольная таблица SLC19A2 (n =", len(df_ctrl), "):")
        print(df_ctrl.round(3).to_string(index=False))
        df_ctrl.to_csv('slc19a2_control_table.csv', index=False)
        if df_ctrl['Label'].nunique() == 2:   # illustrative only: very small sample
            print("ROC-AUC (иллюстративно): model", round(roc_auc_score(df_ctrl['Label'], df_ctrl['ML_Pathogenicity_Score']), 3),
                  "| AlphaMissense", round(roc_auc_score(df_ctrl['Label'], df_ctrl['am_pathogenicity']), 3))

    # (2) top-10 "hidden pathogenic": only VUS and variants without a ClinVar record (df_gnomad is already sorted by score)
    hidden = df_gnomad[df_gnomad['CLNSIG'].isin(['Uncertain_significance', 'not in ClinVar'])
                       & (df_gnomad['ML_Pathogenicity_Score'] >= 0.5)]
    extra_cols = [c for c in df_gnomad.columns if any(k in c for k in ('Allele Frequency', 'Homozygote', 'REVEL', 'CADD', 'phyloP', 'PhyloP'))]
    top10 = hidden[['gnomAD ID', 'HGVS Consequence', 'ML_Pathogenicity_Score', 'am_pathogenicity', 'CLNSIG'] + extra_cols].head(10).copy()

    # topology from UniProt O60779 (one request) + known ClinVar P/LP at the same residue
    import requests
    try:
        resp = requests.get("https://rest.uniprot.org/uniprotkb/O60779.json",
                            params={'fields': 'ft_transmem,ft_topo_dom'}, timeout=30)
        resp.raise_for_status()
        regions = [(f['type'], f.get('description', ''), int(f['location']['start']['value']), int(f['location']['end']['value']))
                   for f in resp.json().get('features', [])]
    except Exception as e:   # no internet / UniProt down -> continuing without topology
        print("UniProt request failed, topology skipped:", e)
        regions = []

    def locate(aa_pos):
        for t, d, start, end in regions:
            if start <= aa_pos <= end:
                return t + (': ' + d if d else '')
        return 'not annotated'

    top10['aa_pos'] = top10['HGVS Consequence'].str.extract(r'(\d+)')[0].astype(int)
    top10['UniProt_region'] = top10['aa_pos'].apply(locate)
    path_pos = df_slc[df_slc['Label'] == 1].assign(aa_pos=lambda d: d['protein_variant'].str[1:-1].astype(int)) \
        .groupby('aa_pos')['protein_variant'].apply(', '.join)
    top10['ClinVar_P/LP_same_residue'] = top10['aa_pos'].map(path_pos).fillna('-')
    print("Топ-10 скрыто патогенных (VUS и без записи в ClinVar):")
    print(top10.round(3).to_string(index=False))
    top10.to_csv('slc19a2_top10_hidden_pathogenic.csv', index=False)
else:
    print("Warning: no missense-variants in gnomAD")

# Visualization

# the impact of features
lr_model = best_model.named_steps['logisticregression']
coefficients = lr_model.coef_[0]
plt.figure(figsize=(8, 5))
sns.barplot(x=coefficients, y=features, hue=features, palette='viridis', legend=False)
plt.title('Вклад признаков в предсказание патогенности')
plt.xlabel('Вес признака')
plt.ylabel('Признак')
plt.axvline(x=0, color='black', linestyle='--')
plt.tight_layout()
plt.savefig('ml_feature_importance.png')

# the distribution of ml-values for pathogenicity
plt.figure(figsize=(8, 5))
sns.histplot(df_gnomad['ML_Pathogenicity_Score'], bins=30, kde=True, color='#98DB2C')
plt.title('Распределение ML-оценок патогенности для вариантов SLC19A2')
plt.xlabel('Вероятность быть патогенным (0 - доброкачественные, 1 - патогенные)')
plt.ylabel('n вариантов')
plt.axvline(x=0.5, color='#6533FF', linestyle='--', label='Порог 0.5')
plt.legend()
plt.tight_layout()
plt.savefig('ml_score_distribution.png')

# the comparison of AM-scores and Ml-predictions
plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_gnomad['am_pathogenicity'], y=df_gnomad['ML_Pathogenicity_Score'], alpha=0.5)
plt.title('Сравнение AlphaMissense и предсказания ML-модели')
plt.xlabel('AlphaMissense оценка патогенности')
plt.ylabel('ML оценка патогенности')
plt.tight_layout()
plt.savefig('am_vs_ml.png')

# the balance of classes in train subset
personal_pallete = ['#6533FF', '#98DB2C']

plt.figure(figsize=(6, 4))
sns.countplot(x=y_train, hue=y_train, palette=personal_pallete, legend=False)
plt.title('Баланс классов в обучающей выборке')
plt.xlabel('Класс (0 - доброкачественные, 1 - патогенные)')
plt.ylabel('n вариантов')
plt.xticks([0, 1], ['Доброкачественные', 'Патогенные'])
plt.tight_layout()
plt.savefig('ml_class_balance.png')