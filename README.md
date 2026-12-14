# AI-330 Machine Learning Course Projects

<img width="130" height="145" alt="capital-university" src="https://github.com/user-attachments/assets/9c54c09a-8d41-4d43-90d2-c283edc93fc2" align="right" />

**Faculty of Computing and Artificial Intelligence**
**Capital University** *~(Formerly Helwan University)*

**Course:** Machine Learning (AI-330)  
**Instructor:** Assistant Prof. Salwa Osama  
**Academic Year:** 2026/2027

<br>

---

## Project Overview

This repository presents an end-to-end machine learning project covering three distinct data modalities — **numerical regression**, **image classification & clustering**, and **Arabic text classification** — wrapped in an interactive **Streamlit GUI** (`app.py`) that performs real-time inference using only the saved model artifacts in `models/` (with zero retraining, zero hardcoded predictions/metrics, and zero test-set leakage).

All three bonus components from the project guidelines are implemented:
- **Ensemble Learning (Part A):** Voting, Bagging, AdaBoost, and **Stacking (`LR + KNN → Ridge`)** compared against base regressors on the same test split.
- **From-Scratch NumPy Implementations (Parts A & C):** Batch Gradient Descent Linear Regression (Part A) and One-vs-Rest L2-regularized Logistic Regression with Momentum (Part C).
- **Arabic NLP Classification (Part C):** End-to-end Arabic text cleaning, normalization, stopword removal, stemming comparison, TF-IDF vectorization, and classification on a 47,540-article Youm7 dataset.

### Repository Structure

```text
├── app.py                                 # Streamlit GUI entry point (8 exported models)
├── dashboard/                             # Modular GUI tabs, model loaders, preprocessing & bar charts
├── datasets/                              # Raw, cleaned, and processed datasets (Parts A, B, C)
├── models/
│   ├── a_numerical_regression/            # linear_regression_pipeline.pkl, knn_regressor_pipeline.pkl, stacking_pipeline.pkl
│   ├── b_image_classification/            # best_logreg.pkl, best_knn.pkl, best_kmeans.pkl
│   └── c_text_classification/             # text_classifier_lr_no_stem_model.pkl, text_classifier_linear_svm_no_stem_model.pkl
├── notebooks/
│   ├── a_numerical_regression/            # EDA&Cleaning, Preprocessing, Pipeline.py, linear_regression, knn_regressor, Ensemble
│   ├── b_image_classification/            # 1_data_cleaning -> 7_evaluation_comparison
│   └── c_text_classification/             # 01_data_preprocessing -> 05_linear_svm
└── requirements.txt
```

---

## Datasets Information

### Part A — Numerical Regression: Used Car Prices
- **Dataset:** Used Car Prices (`datasets/a_regression_car_price/car_prices_dataset.csv` → cleaned to `cleaned_car_prices.csv`).
- **Task:** Predict continuous selling `Price` in Indian Rupees (₹ Lakhs).
- **Samples:** **6,019 raw rows** (14 columns) → **6,013 cleaned rows** (12 features + target `Price`) after removing 1 pure electric vehicle, 3 extreme outliers (`Price ≥ 120` or `Kilometers_Driven ≥ 6,000,000`), and 2 exact duplicates.
- **Target Distribution:** `Price` ranges from `0.44` to `< 120` Lakhs (raw median `5.64` Lakhs; training skewness `2.92`).
- **Data Split (`random_state=42`):** **70% Train (`4,209` rows)** / **30% Test (`1,804` rows)**, with **5-fold cross-validation** on the training split for hyperparameter tuning and stacking meta-features.

### Part B — Image Classification & Clustering: Flowers Recognition
- **Dataset:** Flowers Recognition (`datasets/b_classification_flowers/b_classification_flowers_original/` → cleaned to `b_classification_flowers_clean/`).
- **Samples:** **4,311 original images** → **4,309 clean images** across **5 flower classes** (0 unreadable images, 2 same-class MD5 duplicate copies removed from `sunflower`, 0 cross-class duplicates).
- **Image Dimensions:** 386 unique original dimensions (most frequent `240×320` and `333×500`, aspect ratios `0.56`–`5.48`, mean `1.33`) → uniformly letterboxed to **`128 × 128 × 3` RGB** (and interpolated to `224 × 224 × 3` for MobileNetV2 feature extraction).
- **Stratified Split (`random_state=42`):** **70% Train (`3,016`)** / **15% Validation (`646`)** / **15% Test (`647`)**.

| Class | Original Images | Clean Images | Test Support |
| --- | ---: | ---: | ---: |
| `daisy` | 764 | 764 | 115 |
| `dandelion` | 1,051 | 1,051 | 158 |
| `rose` | 783 | 783 | 118 |
| `sunflower` | 733 | 731 | 109 |
| `tulip` | 980 | 980 | 147 |
| **Total** | **4,311** | **4,309** | **647** |

### Part C — Arabic Text Classification: Youm7 News
- **Dataset:** Youm7 Arabic News (`datasets/c_text_youm7/youm7_raw_data.csv` → `youm7_cleaned_data.csv` → `youm7_nlp_preprocessed_data.csv`), scraped from [Youm7](https://www.youm7.com/).
- **Samples:** **55,519 raw articles** (14 columns) → **47,540 cleaned articles** across **6 balanced Arabic news categories** (after HTML stripping, deduplication, dropping empty rows, and balancing/merging `محافظات_ومجتمع` with `سياسة_وأخبار_مصر` via 50% subsampling of each).
- **Text Field Used:** Article `summary` (average `24.91` words, `149.16` characters, lexical diversity `0.961`); `title` was dropped as too short and less informative.
- **Stratified Split (`random_state=42`):** **70% Train (`33,278`)** / **15% Validation/Dev (`7,131`)** / **15% Test (`7,131`)**. After hyperparameter tuning on Dev, final models were refitted on `Train + Dev` (`40,409`) and evaluated once on the untouched `Test` set (`7,131`).

| Category (Arabic) | Meaning | Total Clean Samples | Share | Test Support |
| --- | --- | ---: | ---: | ---: |
| `فن_وثقافة` | Arts & Culture | 7,984 | 16.79% | 1,197 |
| `علوم_وتكنولوجيا` | Science & Technology | 7,984 | 16.79% | 1,198 |
| `سياسة_وأخبار_مصر` | Politics & Egypt News | 7,974 | 16.77% | 1,196 |
| `رياضة_مصرية` | Egyptian Sports | 7,917 | 16.65% | 1,187 |
| `اقتصاد_وبورصة` | Economy & Stock Market | 7,891 | 16.60% | 1,184 |
| `حوادث_وقضايا` | Accidents & Cases | 7,790 | 16.39% | 1,169 |
| **Total** | — | **47,540** | **100.00%** | **7,131** |

---

## Preprocessing and Feature Extraction Steps

All scalers, imputers, encoders, and vectorizers are fit strictly on training data inside pipelines/training splits to prevent data leakage.

### Part A — Car Price Regression (`EDA&Cleaning.ipynb`, `Preprocessing.ipynb`, `Pipeline.py`)
1. **Cleaning & Feature Engineering:**
   - Dropped `Unnamed: 0` and `New_Price` (`86.31%` missing).
   - Parsed `Brand` and `Model` from `Name` (handling multi-word brands/models like `Land Rover`, `Swift Dzire`, `Grand i10`, `Wagon R`, `Range Rover`, `Land Cruiser`, `Santa Fe`, `Countryman`; unified `ISUZU` → `Isuzu`).
   - Stripped units from `Engine` (`CC`), `Power` (`bhp`, converting 107 `"null bhp"` strings to `NaN`), and `Mileage` (standardizing `km/kg` to `kmpl`-equivalent: CNG `/ 1.40`, LPG `/ 1.25`).
   - Converted impossible zeros (`68` zero `Mileage`, `1` zero `Seats`) to `NaN` for median imputation.
   - Reclassified Toyota Prius (`Electric` → `Petrol`), removed the single remaining `Electric` row, and engineered `Car_Age = 2019 - Year`.
   - Applied `log1p(Price)` target transformation during training and `expm1` at prediction time to handle right-skewed prices.
2. **ColumnTransformer Pipeline (`12` raw features → `69` final features):**
   - `num_log` (`Kilometers_Driven`, `Engine`, `Power` → **9 features**): Median Imputer → `log1p` → `RobustScaler` → `PolynomialFeatures(degree=2, include_bias=False)`.
   - `num_other` (`Mileage`, `Seats`, `Car_Age` → **9 features**): Median Imputer → `RobustScaler` → `PolynomialFeatures(degree=2, include_bias=False)`.
   - `ordinal` (`Owner_Type` → **1 feature**): Most-Frequent Imputer → `OrdinalEncoder` (`Fourth & Above < Third < Second < First`) → `MinMaxScaler`.
   - `onehot` (`Location`, `Fuel_Type`, `Transmission`, `Brand` → **42 features**): Most-Frequent Imputer → `OneHotEncoder(drop="if_binary", handle_unknown="ignore")`.
   - `binary` (`Model` → **8 features**): Most-Frequent Imputer → `BinaryEncoder`.

### Part B — Flower Image Classification (`1_data_cleaning.ipynb`, `3_preprocessing.ipynb`)
1. **Image Standardization:** Convert to RGB, aspect-ratio-preserving bilinear resize (`thumbnail`) to fit `128 × 128`, center on a neutral gray `(127, 127, 127)` canvas, and normalize pixel intensities to `[0, 1]`.
2. **Three Feature Representations Compared** (each standardized using `StandardScaler` fit on `X_train` only):
   - **Raw Pixels (Flattened):** `128 × 128 × 3` → **49,152 features**.
   - **HOG:** Grayscale conversion + `skimage.feature.hog(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys')` → **8,100 features**.
   - **MobileNetV2 (CNN Embeddings — Selected for all 3 exported models):** Bilinear resize to `224 × 224`, ImageNet channel normalization, pretrained `MobileNetV2` (`MobileNet_V2_Weights.DEFAULT`) convolutional features + global `adaptive_avg_pool2d((1, 1))` → **1,280 features**.

### Part C — Arabic News Classification (`01_data_preprocessing.ipynb`, `03_nlp_preprocessing.ipynb`)
1. **HTML & Text Cleaning:** Stripped HTML via BeautifulSoup, removed URLs and punctuation, collapsed whitespace, removed empty/duplicate rows.
2. **Arabic Normalization:** Removed diacritics (Tashkeel) and Tatweel (`[\u064B-\u065F\u0670\u0640]`), unified Alef forms (`أ إ آ ٱ` → `ا`), normalized `ى` → `ي` and `ة` → `ه`, removed digits/non-letter characters, separated attached Arabic/English characters, and removed the repetitive date token `نوفمبر`.
3. **Tokenization, Stopwords & Stemming Comparison:**
   - Tokenized with `spacy.blank("ar")`.
   - Removed normalized NLTK Arabic stopwords plus 6 high-frequency non-discriminative words (`اليوم`, `خلال`, `وذلك`, `ضمن`, `محمد`, `احمد`).
   - Built both **non-stemmed** (`63,815` unique corpus words vs. `64,215` before stopword removal) and **ISRIStemmer** (`15,356` unique words) datasets to evaluate stemming impact.
4. **TF-IDF Feature Extraction:** `TfidfVectorizer(ngram_range=(1, 2), norm="l2", sublinear_tf=True, min_df=3, max_df=0.9)` fit inside the scikit-learn `Pipeline` on training data only → **Final vocabulary size: `61,656` features** (for the exported non-stemmed models).

---

## Models Hyperparameters

### Part A — Car Price Regression

| Model | Hyperparameters Explored | Selection Method | Final Configuration | Exported Artifact |
| --- | --- | --- | --- | --- |
| **Linear Regression (sklearn)** | Default OLS on 69 engineered features (`log1p` target) | Direct fit on train | `LinearRegression()` | `linear_regression_pipeline.pkl` |
| **Linear Regression (NumPy BGD)** | `learning_rate=0.02`, `precision=1e-6`, `max_iter=30000` | Cost convergence (`2.3066 → 0.0173`) | Batch GD (`30,000` iters) | Notebook comparison |
| **KNN Regressor** | `n_neighbors ∈ {3,5,7,9,11,15,25}`, `weights ∈ {uniform, distance}`, `p ∈ {1,2}` (28 combos) | 5-fold `GridSearchCV` (`neg_mean_squared_error`, best CV log-RMSE `0.2075`) | `n_neighbors=7`, `weights='distance'`, `p=1` (Manhattan) | `knn_regressor_pipeline.pkl` |
| **Voting / Bagging / AdaBoost** | Voting (`LR+KNN`); Bagging (`10` est. on `LR`/`KNN`); AdaBoost (`20` est. on `LR`) | Test comparison (`Ensemble.ipynb`) | Compared against Stacking | Notebook comparison |
| **Stacking Ensemble** | Base: `LR` + `KNN(k=7, p=1, distance)`; Meta: `Ridge()` | 5-fold out-of-fold stacking (`cv=5`); learned Ridge weights `[0.5787, 0.4471]` | `StackingRegressor([LR, KNN], final_estimator=Ridge(), cv=5)` | `stacking_pipeline.pkl` |

### Part B — Flower Image Classification

All model families were tuned across **Raw Pixels**, **HOG**, and **MobileNetV2 (CNN)** strictly on the **646-image validation set** (`7_evaluation_comparison.ipynb`), exporting only the validation winner per family:

| Model Family | Hyperparameters Explored | Validation Accuracy (Raw / HOG / CNN) | Final Selected Configuration | Exported Artifact |
| --- | --- | --- | --- | --- |
| **Logistic Regression** | `C ∈ {0.01, 0.1, 1, 10}`, `max_iter=2000` | `0.4288` / `0.3731` / **`0.8684`** | MobileNetV2 features, `C=0.01`, `max_iter=2000` | `best_logreg.pkl` |
| **KNN Classifier** | `n_neighbors ∈ {3,5,7,9,11,15}`, `weights ∈ {uniform, distance}`, `metric ∈ {euclidean, manhattan}` | `0.3777` / `0.4071` / **`0.7988`** | MobileNetV2 features, `n_neighbors=9`, `weights='distance'`, `metric='euclidean'` | `best_knn.pkl` |
| **K-Means Clustering** | `n_clusters ∈ {5,6,7,8,9,10,12,15,20}`, `init='k-means++'`, `n_init=20`, `random_state=42` | `0.3622` / `0.3390` / **`0.6796`** | MobileNetV2 features, `n_clusters=15` + training-only majority-vote cluster mapping | `best_kmeans.pkl` |

### Part C — Arabic News Classification

Both algorithms were tuned on the **7,131-article Dev split** using **Macro F1** for both stemmed and non-stemmed corpora:

| Model | Hyperparameters Explored | Best Dev Macro F1 | Final Configuration | Exported Artifact |
| --- | --- | ---: | --- | --- |
| **Logistic Regression (NumPy Scratch OVR)** | `C ∈ {0.001, 0.01, 0.1, 1, 2, 5, 10, 20, 50, 100}`, `lr=5.0`, `iterations=1000`, `momentum=0.9` | Stem: `0.9384` (`C=5`)<br>No-Stem: **`0.9431`** (`C=20`) | No-Stem TF-IDF (`61,656` feats) + `LogisticRegressionScratch(C=20, lr=5.0, iterations=1000, momentum=0.9)` | `text_classifier_lr_no_stem_model.pkl` |
| **Linear SVM (`LinearSVC`)** | `C ∈ {0.001, 0.01, 0.1, 1, 2, 5, 10, 20, 50, 100, 500, ..., 50000}`, `random_state=42` | Stem: `0.9463` (`C=1`)<br>No-Stem: **`0.9484`** (`C=1`) | No-Stem TF-IDF (`61,656` feats) + `LinearSVC(C=1, random_state=42)` | `text_classifier_linear_svm_no_stem_model.pkl` |

---

## Results on the Test Set

### Part A — Car Price Regression (Test Set: `1,804` cars, ₹ Lakhs)

| Model | Train R² | Test MAE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: | ---: |
| **Stacking (LR + KNN → Ridge)** *(Exported)* | 0.9695 | **1.4224** | **2.9950** | **0.9298** |
| Voting (LR + KNN) | 0.9739 | 1.4634 | 3.2310 | 0.9182 |
| **Linear Regression (sklearn)** *(Exported)* | 0.8965 | 1.6314 | 3.3381 | 0.9127 |
| Bagging (LR, 10 estimators) | 0.8950 | 1.6486 | 3.4576 | 0.9064 |
| Linear Regression (NumPy Scratch BGD) | 0.8946 | 1.67 | 3.62 | 0.8975 |
| **KNN Regressor (`k=7`, Manhattan, distance)** *(Exported)* | 1.0000 | 1.7479 | 4.2104 | 0.8612 |
| Bagging (KNN, 10 estimators) | 0.9723 | 1.7906 | 4.3686 | 0.8505 |
| AdaBoost (LR, 20 estimators) | 0.8502 | 2.1606 | 4.7526 | 0.8231 |

### Part B — Flower Image Classification (Test Set: `647` images)

#### Overall Comparison Across Feature Extractors & Models

| Model | Raw Pixels (49,152) | HOG (8,100) | MobileNetV2 CNN (1,280) |
| --- | ---: | ---: | ---: |
| **Logistic Regression** | 41.89% | 40.49% | **88.25%** *(Exported)* |
| **KNN Classifier** | 36.79% | 35.09% | **78.21%** *(Exported)* |
| **K-Means (Mapped)** | 30.60% | 36.01% | **68.01%** *(Exported)* |

#### Per-Class Test Metrics for the Three Exported MobileNetV2 Models

| Class (Support) | LogReg P / R / F1 | KNN P / R / F1 | K-Means P / R / F1 |
| --- | :---: | :---: | :---: |
| `daisy` (115) | 0.93 / 0.85 / 0.89 | 0.74 / 0.86 / 0.80 | 0.56 / 0.69 / 0.62 |
| `dandelion` (158) | 0.88 / 0.94 / 0.91 | 0.82 / 0.90 / 0.86 | 0.79 / 0.68 / 0.73 |
| `rose` (118) | 0.85 / 0.85 / 0.85 | 0.82 / 0.59 / 0.69 | 0.73 / 0.65 / 0.69 |
| `sunflower` (109) | 0.89 / 0.93 / 0.91 | 0.79 / 0.81 / 0.80 | 0.77 / 0.51 / 0.62 |
| `tulip` (147) | 0.86 / 0.84 / 0.85 | 0.74 / 0.73 / 0.74 | 0.63 / 0.82 / 0.71 |
| **Macro Avg / Accuracy** | **0.88 / 0.88 / 0.88 (88.25%)** | **0.78 / 0.78 / 0.78 (78.21%)** | **0.70 / 0.67 / 0.67 (68.01%)** |

- **K-Means (`K=15`, MobileNetV2) Silhouette Score:** Validation `-0.0315`; Test `-0.0296` (500-sample) / `-0.0348` (full test set).
- **K-Means Cluster-to-Class Mapping (learned from training labels only):**
  - `daisy`: `C4` · `dandelion`: `C3, C6, C8, C10` · `rose`: `C1, C5, C11` · `sunflower`: `C0, C2, C12` · `tulip`: `C7, C9, C13, C14`.

### Part C — Arabic News Classification (Test Set: `7,131` articles)

#### Overall Model Comparison

| Model | Variant | Test Accuracy | Test Macro F1 | Macro ROC-AUC | Macro PR-AUC | Macro Specificity |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Linear SVM (`C=1`)** *(Exported)* | No-Stem | **95.40%** | **0.9539** | **0.9946** | **0.9820** | **0.9908** |
| Linear SVM (`C=1`) | Stemmed | 95.46% | 0.9545 | — | — | — |
| **Logistic Regression Scratch (`C=20`)** *(Exported)* | No-Stem | **94.94%** | **0.9494** | **0.9946** | **0.9794** | **0.9899** |
| Logistic Regression Scratch (`C=5`) | Stemmed | 94.39% | 0.9439 | — | — | — |

#### Per-Class Test Metrics for the Exported Non-Stemmed Models

| Category (Support) | Logistic Regression Scratch P / R / F1 | Linear SVM P / R / F1 |
| --- | :---: | :---: |
| `اقتصاد_وبورصة` (1,184) | 0.97 / 0.95 / 0.96 | 0.97 / 0.96 / 0.96 |
| `حوادث_وقضايا` (1,169) | 0.96 / 0.95 / 0.95 | 0.95 / 0.96 / 0.95 |
| `رياضة_مصرية` (1,187) | 0.98 / 0.99 / 0.99 | 0.99 / 0.99 / 0.99 |
| `سياسة_وأخبار_مصر` (1,196) | 0.91 / 0.90 / 0.90 | 0.93 / 0.89 / 0.91 |
| `علوم_وتكنولوجيا` (1,198) | 0.94 / 0.98 / 0.96 | 0.96 / 0.98 / 0.97 |
| `فن_وثقافة` (1,197) | 0.94 / 0.94 / 0.94 | 0.94 / 0.94 / 0.94 |
| **Macro Avg** | **0.95 / 0.95 / 0.95** | **0.95 / 0.95 / 0.95** |

---

## Comparison and Discussion

### Part A — Car Price Regression
- **Linear Regression vs. KNN:** Linear Regression (`R² = 0.9127`, `RMSE = 3.34`) significantly outperformed KNN (`R² = 0.8612`, `RMSE = 4.21`) because the `log1p` target transform combined with degree-2 polynomial features captures smooth global price-depreciation curves (age, power, engine size, brand premiums), whereas KNN suffers from high-dimensional sparsity across 69 encoded features (`Train R² = 1.0000` with distance weighting vs. `CV R² = 0.8619`).
- **From-Scratch Validation:** Our NumPy Batch Gradient Descent implementation (`R² = 0.8975`, `RMSE = 3.62`) closely tracked scikit-learn's closed-form OLS solution, confirming correctness of the gradient derivation and feature scaling.
- **Why Stacking Won:** Combining global linear trends (`LR`, Ridge weight `0.58`) with local similarity lookups (`KNN`, Ridge weight `0.45`) via a `Ridge` meta-learner (`Stacking`) reduced Test RMSE from `3.34` to **`3.00`** and boosted Test R² to **`0.9298`**, outperforming both base models as well as Voting, Bagging, and AdaBoost (which degraded LR due to sensitivity to high-price outliers).

### Part B — Flower Image Classification
- **Feature Representation Impact:** Pretrained **MobileNetV2 embeddings** (`1,280` dims) dramatically outperformed both flattened Raw Pixels (`49,152` dims) and HOG (`8,100` dims) across every algorithm (`+45%` to `+47%` accuracy gain), because raw pixels and HOG are highly sensitive to background clutter, scale, and lighting variations in natural flower photos.
- **Supervised Classifiers vs. Unsupervised K-Means:**
  - **Logistic Regression (`88.25%`)** beat **KNN (`78.21%`)** because CNN embeddings are nearly linearly separable in 1,280-D space, while KNN degrades with high-dimensional Euclidean distances (most notably dropping `rose` recall to `0.59`, often confused with `tulip` due to similar red/pink petal colors).
  - **K-Means (`68.01%`, Silhouette `-0.03`)** is purely **unsupervised**: it partitions feature space by geometric variance without seeing class labels during training. Using `K=15` sub-clusters allowed multiple visual sub-modes per flower species, yielding respectable mapped accuracy (`68.01%`) despite a near-zero/slightly negative Silhouette score typical of overlapping spherical clusters in 1,280 dimensions.

### Part C — Arabic News Classification
- **Linear SVM vs. Logistic Regression (Scratch):** Both models achieved ~95% test accuracy on 6 balanced Arabic news categories, with **Linear SVM (`95.40%` accuracy, `0.9539` Macro F1)** edging out our from-scratch **Logistic Regression (`94.94%`, `0.9494` Macro F1)** because max-margin optimization generalizes slightly better in sparse 61,656-dimensional TF-IDF bigram spaces.
- **Effect of Arabic Stemming:** Aggressive root-based stemming (`ISRIStemmer`) collapsed vocabulary from `63,815` to `15,356` unique tokens but conflated distinct domain terms, reducing Logistic Regression Test Macro F1 (`0.9494` → `0.9439`) while leaving SVM nearly unchanged. Therefore, the **non-stemmed** pipelines were chosen for deployment.
- **Error Patterns:** `رياضة_مصرية` (`0.99` F1) and `علوم_وتكنولوجيا` (`0.97` F1) have highly distinctive terminology (teams, leagues, tech companies). Most misclassifications occur in `سياسة_وأخبار_مصر` (`0.90`–`0.91` F1), which shares vocabulary with `اقتصاد_وبورصة` (government economic announcements) and `حوادث_وقضايا` (official ministry statements).

---

## Team Members & Responsibilities

| Name                  | GitHub                                                             | Module |
|-----------------------|--------------------------------------------------------------------|--------|
| Abdelhalim Yasser     | [@abdelhalimyasser](https://github.com/abdelhalimyasser)           | `c_text_classification` (Arabic NLP, LR Scratch, Linear SVM) |
| Ali Samy              | [@AliSamy12](https://github.com/Aly-Sami)                          | `c_text_classification` (Arabic NLP, EDA, Modeling) |
| Nour Eldeen Shaban    | [@noureldeenshaaban](https://github.com/noureldeenshaaban)         | `b_image_classification` (Cleaning, Feature Extraction, Models) |
| Yousef Mohamed        | [@yousefmass](https://github.com/yousefmass)                       | `b_image_classification` (EDA, Tuning, Evaluation) |
| Sarah Mohamed         | [@sarrahmuhamed27](https://github.com/sarrahmuhamed27)             | `a_numerical_regression` (EDA, Cleaning, Modeling) |
| Dina Ahmed            | [@don-06don](https://github.com/don-06don)                         | `a_numerical_regression` (Preprocessing Pipeline, Ensemble) |

---

## Getting Started

1. **Clone the repository**
```bash
git clone https://github.com/abdelhalimyasser/machine-learning-models-2026-fcai-cu.git
cd machine-learning-models-2026-fcai-cu
```

2. **Create a virtual environment and install dependencies**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

3. **Run the Notebooks (optional — trained models are already saved in `models/`)**
   - **Part A (`notebooks/a_numerical_regression/`):** `EDA&Cleaning.ipynb` → `Preprocessing.ipynb` → `linear_regression.ipynb`, `knn_regressor.ipynb`, `Ensemble.ipynb`
   - **Part B (`notebooks/b_image_classification/`):** `1_data_cleaning.ipynb` → `2_eda.ipynb` → `3_preprocessing.ipynb` → `4_KNN.ipynb`, `5_logistic_regression.ipynb`, `6_kmeans.ipynb` → `7_evaluation_comparison.ipynb`
   - **Part C (`notebooks/c_text_classification/`):** `01_data_preprocessing.ipynb` → `02_eda.ipynb` → `03_nlp_preprocessing.ipynb` → `04_logistic_regression.ipynb`, `05_linear_svm.ipynb`

4. **Launch the Streamlit Dashboard GUI**
```bash
# With venv activated
streamlit run app.py

# Or directly using venv
./venv/bin/streamlit run app.py
```

---

## Verification Screenshots

| Page | Screenshot |
| --- | --- |
| Car Price Prediction | ![Car Price Prediction](assets/screenshots/a_numerical_regression.png) |
| Flower Image Classification | ![Flower Image Classification](assets/screenshots/b_image_classification.png) |
| Arabic News Classification | ![Arabic News Classification](assets/screenshots/c_text_classification.png) |

---

<p align="center">
  <strong>FCAI – Capital University ~ (Formerly Helwan University) </strong><br>
  Machine Learning · AI-330 · Final Project · 2026/2027<br>
</p>
