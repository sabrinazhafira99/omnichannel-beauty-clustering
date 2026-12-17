"""Inter-coder agreement for the manually coded attributes (A3, A5, A6, A7).
Usage: python second_coder_agreement.py ../data/Dataset_Clustering_A1-A7_Revisi_Audit.xlsx ../data/Second_coder_A3_A5_A6_A7.xlsx ../results
First coder = the dataset (sheet 01_Data_Asli_A1-A7); second coder = the form in data/Second_coder_A3_A5_A6_A7.xlsx.
Cohen's kappa is undefined for an attribute that is constant across brands (A5, A7); percent agreement is reported for all four."""
import sys, numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
src, form, out = sys.argv[1:4]
c1 = pd.read_excel(src, sheet_name='01_Data_Asli_A1-A7'); c1.columns = ['Brand','A1','A2','A3','A4','A5','A6','A7']; c1 = c1.set_index('Brand')
c2 = pd.read_excel(form, sheet_name='Formulir', nrows=10).set_index('Brand')
c2 = c2.rename(columns={'A3 (0/1)':'A3','A5 (0/1)':'A5','A6 (0/1)':'A6','A7 (0/1/2)':'A7'})
rows = []
for a in ('A3','A5','A6','A7'):
    x, y = c1.loc[c2.index, a].astype(int).values, c2[a].astype(int).values
    kappa = cohen_kappa_score(x, y) if len(set(x)) > 1 or len(set(y)) > 1 else np.nan
    rows.append((a, len(x), int((x == y).sum()), round(100 * (x == y).mean(), 1), None if np.isnan(kappa) else round(kappa, 3), ', '.join(c2.index[x != y])))
R = pd.DataFrame(rows, columns=['Attribute','n_brands','n_agree','Percent_agreement','Cohen_kappa','Brands_that_differ'])
print(R.to_string(index=False)); print('Overall agreement:', int(R.n_agree.sum()), 'of', int(R.n_brands.sum()), 'codes')
R.to_csv(f'{out}/Second_coder_agreement.csv', index=False)
