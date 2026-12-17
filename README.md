# Exploratory Mapping of Website–Shopee Omnichannel Characteristics of Indonesian Local Beauty Brands Using K-Means and Gower-Based K-Medoids Clustering

Data and code supporting the manuscript *Exploratory Mapping of Website–Shopee Omnichannel Characteristics of Indonesian Local Beauty Brands Using K-Means and Gower-Based K-Medoids Clustering* (Adrellia and Mayatopani).

The study maps ten Indonesian local beauty brands (Mad For Makeup, Raecca, True To Skin, Somethinc, Luxcrime, Secondate, Guèle, Skin Game, Trueve, Rollover Reaction) from publicly observable data on their official websites and Shopee Official Stores. Web data observation period: September–November 2026.

## Folder structure

| Folder | Content |
|---|---|
| `data/` | Final brand-level dataset (A1–A7: original, imputed, and clustering matrices; attribute audit; missing-value handling) and the revised A1 calculations for Somethinc and Rollover Reaction. Also `Second_coder_A3_A5_A6_A7.xlsx`: the independent second coding of A3, A5, A6 and A7 for the ten brands (form with the page checked, a link to the evidence folder, and notes).|
| `raw_data/website_and_shopee/` | Raw product and variant listings collected from brand websites and Shopee Official Stores. |
| `raw_data/a1_a2_calculations/` | Per-brand calculations of A1 (price difference of matched pairs) and A2 (product-count difference), with exclusion audits. |
| `notebooks/` | `Notebook_Analisis_Lengkap_Colab.ipynb` (Google Colab, upload the dataset xlsx) and `analysis_reproduce.py` (command line) reproduce every number and table of the manuscript (standardization, K-Means, K-Medoids/PAM, Gower distance, cross-distance silhouette, ARI, rule-based baselines, stability, A1 treatments, leave-one-out, weight sensitivity). Also `second_coder_agreement.py` computes the inter-coder agreement between the dataset codes (first coder) and an independent second coder for A3, A5, A6 and A7.|
| `results/` | `Results_all_tables.xlsx` (output of the script) and the manuscript figures (PNG). |
| `evidence/` | Evidence for manually coded attributes (A3, A5, A6, A7): `Manual_Observation_Evidence.xlsx` lists the page URL checked for each manual code (A3, A5, A6, A7) with notes; screenshots are stored in one folder per brand. |

## Attributes

A1 price difference of matched products across channels (%); A2 product-count difference (%); A3 direct link from the website to the Shopee Official Store (0/1); A4 website product-information completeness (0–1; five indicators on up to five products per brand, two for Secondate); A5 account/member feature (0/1, constant); A6 website loyalty/points program (0/1); A7 website checkout (0–2, constant). A5 and A7 are constant across the ten brands and are excluded from clustering. A1 of Secondate is missing (no comparable regular product pair).

## Methods in brief

- K-Means: scikit-learn, `random_state = 42`, `n_init = 20`, on Z-score standardized data.
- K-Medoids: PAM implemented in Python (random initial medoids, best-swap iterations; 100 maximum iterations for Euclidean, 200 for Gower; best of 10 random starts for Euclidean and of 200 for Gower).
- Gower distance: range-normalized numerical attributes, simple matching for binary attributes, equal weights, pairwise omission of the missing A1.
- Evaluation: silhouette coefficient on both Euclidean and Gower distances (k = 2–4; k = 5 as an additional check), Adjusted Rand Index, rule-based groupings (A3 for k = 2; A3 × A6 for k = 3), leave-one-brand-out, binary-attribute weight sensitivity, A1 treatments, and a coding-sensitivity check for Raecca (A3).
- Main result: k = 2 has the highest silhouette on Gower distance (0.4690; k = 3: 0.4608); the two clusters are identical to the grouping by A3 (direct website-to-Shopee link).
- Sensitivity to the removal of A3 or A6 (each removed in turn), K-Medoids objective values (sum of Gower distances to the nearest medoid; all medoid sets evaluated exhaustively, and 200 random starts compared with the optimum), and inter-coder agreement for the manually coded attributes.

## How to run

`python notebooks/analysis_reproduce.py data/Dataset_Clustering_A1-A7_Revisi_Audit.xlsx results` (the script prints all tables and writes `results/Results_all_tables.xlsx`). `python notebooks/second_coder_agreement.py data/Dataset_Clustering_A1-A7_Revisi_Audit.xlsx data/Second_coder_A3_A5_A6_A7.xlsx results`
(writes `results/Second_coder_agreement.csv`). Cohen's kappa is undefined for A5 and A7 because they are constant across brands; percent agreement is reported for all four attributes.

## Software

Python 3.13.18 and scikit-learn 1.6.1 in the Google Colab environment; other libraries: numpy, pandas, matplotlib.

## License and citation

License: code under the MIT License (see LICENSE); data, evidence and results under CC BY 4.0 (see DATA_LICENSE.md). Citation: to be added after publication.

## Notes

Prices and listings were observed during the observation period and may have changed since. Figure 4 (`results/Figure4_heatmap_k2.png`) shows the cluster means on a fixed 0–100 scale (the natural range of each attribute; A4 multiplied by 100). Results_all_tables.xlsx contains two new sheets: `Table9_drop_A3_A6` and `KMedoids_objective`.
