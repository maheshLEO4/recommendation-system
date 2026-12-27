<div align="center">

# 🛍️ Amazon Hybrid Product Recommendation System

### An end-to-end machine learning recommendation system that integrates content-based filtering, collaborative filtering, personalized search, and popularity-based ranking to deliver relevant product recommendations, with offline evaluation and MLOps monitoring.

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Flask-Web_App-000000?style=for-the-badge&logo=flask&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/TF--IDF-Content_Based-6C5CE7?style=for-the-badge" />
  <img src="https://img.shields.io/badge/MLOps-Model_Lifecycle-0A7B83?style=for-the-badge" />
</p>

<p>
  <b>Hybrid Recommendations · Personalized Search · Cold Start · Offline Evaluation · Model Monitoring</b>
</p>

</div>

---

## 📌 About the Project

The **Amazon Hybrid Product Recommendation System** is an end-to-end machine learning project that explores how online product catalogs can be transformed into personalized discovery experiences. Built with Python and a public Amazon India product-listing dataset, it recommends products by combining **content-based filtering**—which identifies products with similar names, categories, and descriptions—with **item-item collaborative filtering**, which looks for products reviewed by overlapping groups of reviewers.

The system goes beyond generating a ranked list. It includes product-family preprocessing to reduce duplicate-variant leakage, personalized search, recommendations for new users and new products, short recommendation explanations, a Flask web interface, offline ranking evaluation, and an MLOps workflow for model versioning, candidate validation, canary rollout, rollback, and monitoring.

Because the dataset contains reviewer IDs associated with products rather than individual user ratings or purchase events, reviewer activity is treated as **binary implicit feedback**. The project is therefore a practical learning and experimentation platform—not a claim of production-grade Amazon personalization or real purchase prediction.

### ✨ What it demonstrates

- Combining multiple recommendation signals in a hybrid ranking approach
- Building product similarity from text with TF-IDF and cosine similarity
- Modeling reviewer-item activity as a sparse binary matrix
- Handling new-user and new-product recommendation scenarios
- Evaluating ranked recommendations with a leave-one-out protocol
- Serving recommendations and search through Flask
- Tracking model versions, drift, and recommendation quality
- Designing monitoring and deployment workflows around an ML application

---

## 🧭 System Architecture

```mermaid
flowchart TD
    A[(amazon.csv)] --> B[Clean listing data]
    B --> C[Merge duplicate product IDs]
    C --> D[Build product text]
    D --> E[Merge review-sharing variants into product families]

    E --> F[TF-IDF content vectors]
    E --> G[Binary reviewer-item matrix]
    E --> H[Bayesian weighted popularity]

    F --> I[Content similarity]
    G --> J[Item-item collaborative similarity]
    I --> K[Hybrid ranking]
    J --> K
    H --> L[Cold-start / popularity fallback]
    K --> M[Recommendations and similar products]
    L --> M

    E --> N[Personalized search]
    M --> O[Flask web application]
    N --> O

    O --> P[Interaction event logs]
    P --> Q[Quality and interest monitoring]
    E --> R[Data drift checks]
    Q --> S[MLflow / model lifecycle]
    R --> S
    S --> T[Candidate retraining / promotion / rollback]
```

---

## 🚀 Features

| Feature | Description |
|---|---|
| 🧠 **Hybrid recommendation** | Blends TF-IDF content similarity with item-item reviewer overlap |
| 🔎 **Similar products** | Finds related product families and explains recommendation signals |
| 👤 **Reviewer-based personalization** | Aggregates recommendation scores across a reviewer’s known history |
| 🛒 **Personalized search** | Matches a query to product text, then reorders results using reviewer history |
| 🆕 **User cold start** | Falls back to Bayesian weighted popularity when history is missing |
| 📦 **Product cold start** | Recommends existing products from a new product’s text description |
| 📊 **Offline evaluation** | Uses leave-one-out evaluation and ranking metrics |
| 🌐 **Flask interface** | Provides product discovery, details, reviews, search, and similar products |
| 🧾 **Recommendation explanations** | Adds a short reason to returned recommendation results |
| 🔁 **Model lifecycle** | Supports model versioning, candidate comparison, promotion, and rollback |
| 📉 **Drift detection** | Checks product-data distribution and category-interest changes |
| 📈 **Monitoring** | Tracks quality metrics, coverage, diversity, and website interaction rates |
| 🧪 **Tests** | Includes assertion-based recommender and MLOps test scripts |

---

## 📂 Dataset

The project uses `amazon.csv`, a public Amazon India product-listing dataset.

| Property | Value |
|---|---:|
| Rows | 1,465 |
| Columns | 16 |
| Unique product listings | 1,351 |
| Merged product families | 1,181 |
| Main categories | Electronics, Home & Kitchen, Computers & Accessories |

### Dataset fields

| Column | Description |
|---|---|
| `product_id` | Listing identifier |
| `product_name` | Product title |
| `category` | Hierarchical product category |
| `discounted_price` | Listed discounted price |
| `actual_price` | Listed original price |
| `discount_percentage` | Displayed discount |
| `rating` | Aggregate product rating |
| `rating_count` | Number of ratings |
| `about_product` | Product description |
| `user_id` | Sampled reviewer IDs associated with the listing |
| `user_name` | Reviewer display names |
| `review_id` | Associated review identifiers |
| `review_title` | Review title text |
| `review_content` | Review text |
| `img_link` | Product image URL |
| `product_link` | Amazon listing URL |

### ⚠️ Data quality and interpretation

- `user_id` is a list of sampled reviewers per product, not a user-by-product rating table.
- The project has no individual ratings, purchases, add-to-cart events, timestamps, or original search logs.
- Reviewer-to-product activity is represented as `1` (reviewed) or `0` (not observed as reviewed).
- Many listings are variants that share review IDs. They are grouped into product families to reduce duplicate signals and evaluation leakage.
- Of approximately 9,050 reviewers, only 201 have two or more distinct product families in their history.
- The data is small, sparse, and sampled. Results describe this dataset and should not be generalized to Amazon users or production traffic.

---

## ⚙️ Recommendation Methods

### 1. Content-Based Filtering

Product name, category, and description are combined into a text representation. **TF-IDF (Term Frequency–Inverse Document Frequency)** transforms that text into weighted numerical vectors. Cosine similarity compares the vectors and identifies products with similar text.

Review text is excluded from recommendation features to reduce the risk of leaking held-out review information into offline evaluation.

### 2. Item-Item Collaborative Filtering

A binary reviewer-item matrix represents which product families each reviewer has reviewed. The system compares item columns using cosine similarity: products reviewed by overlapping groups of people receive stronger collaborative similarity.

This is **implicit feedback**, not explicit preference scoring. A review association is treated as a signal of activity, not as a positive rating or confirmed purchase.

### 3. Hybrid Ranking

The two similarity signals are normalized and combined:

```text
hybrid_score =
    alpha * normalized_content_score
    + (1 - alpha) * normalized_collaborative_score
```

- `alpha` controls the contribution of content similarity.
- `1 - alpha` controls the contribution of collaborative similarity.
- The implementation tests candidate alpha values on validation users and selects the value with the best NDCG@10.

The selected value reported for the seed-42 evaluation is **0.75**, giving content similarity more weight. This is a data-specific validation result, not a universal optimal setting.

### 4. User-Based Collaborative Filtering

An optional `user_based` method finds reviewers with overlapping product-family histories and uses their reviewed items to generate recommendations. It is available through the API but is not included in the hybrid score.

The dataset has very limited reviewer overlap, so this method performed poorly in the reported evaluation.

### 5. Popularity and Cold-Start Handling

When a user has no usable history, the system ranks products using Bayesian weighted rating. This balances a product’s average rating against the dataset-wide mean, reducing the influence of products with very few ratings.

For a new product, the supplied text is transformed using the existing TF-IDF vocabulary and matched against known product families. Similarity and popularity are used to rank the results.

### 6. Personalized Search

Search matches the query against product names, categories, and descriptions. When a reviewer ID is supplied, matching results can be reordered using that reviewer’s known history. Without a known user, it behaves as ordinary text-based search.

Search is demonstrated in the application but is not evaluated as a personalized search system because the dataset contains no real search logs or query-result interaction labels.

---

## 🔬 Evaluation

The recommender is evaluated using **leave-one-out testing** on reviewers with at least two distinct product families.

1. One reviewed product family is held out for each eligible reviewer.
2. The hidden interaction is removed before fitting the collaborative signal.
3. Eligible reviewers are divided into validation and test groups.
4. Candidate `alpha` values are compared using validation NDCG@10.
5. The selected hybrid is scored on the held-out test users.

### Reported seed-42 test results

| Metric | Hybrid |
|---|---:|
| Precision@10 | 0.0089 |
| Recall@10 | 0.0891 |
| NDCG@10 | 0.0452 |
| MAP@10 | 0.0324 |

**Metric notes**

- **Precision@10:** Relevant hidden items found among the top 10, divided by 10.
- **Recall@10:** Fraction of the hidden relevant items recovered in the top 10.
- **NDCG@10:** Rewards finding relevant items and placing them higher in the ranking.
- **MAP@10:** Summarizes ranking performance across evaluated users.

Each test user has only one hidden relevant item, so Precision@10 cannot exceed **0.1** in this protocol. Across seeds 0–9, NDCG@10 ranged roughly from 0.03 to 0.07. User-based collaborative filtering scored zero on the reported metrics across those seeds.

The results indicate that the sparse reviewer overlap provides little measurable collaborative signal in this dataset. Evaluation is useful as an experiment, but it is not evidence of real-world conversion or customer satisfaction.

---

## 🧪 Example Recommendation

For **AmazonBasics Flexible Premium HDMI Cable, 3-Foot**, the content-based similarity pipeline returns related products such as:

1. AmazonBasics High-Speed Braided HDMI Cable, 3 Feet
2. Tizum High Speed HDMI Cable with Ethernet
3. BlueRigger High Speed HDMI Cable with Ethernet
4. Amazon Basics HDMI Coupler
5. Rts High Speed HDMI Cable, 10 Meters

Recommendations include a short reason such as similar product description, reviewer overlap, or high overall rating.

---

## 🌐 Web Application

The main application is built with Flask and uses the recommender for search and similar-product discovery.

### Run the application

```bash
python frontend/app.py
```

Open the local address printed by Flask. The app supports:

- Product discovery and search
- Product detail pages
- Review pages
- Similar-product recommendations
- Optional reviewer-personalized recommendations
- Amazon listing links
- Interaction event logging
- A `/metrics` endpoint for Prometheus

Personalized homepage example:

```text
/?user=<user_id>
```

Search example:

```text
/?query=cable
```

### Lightweight demonstration app

A separate `demo/frontend/app.py` provides a simpler demonstration without loading the trained recommender pickle, MLOps registry, or core recommender module. It uses CSV-based search and popularity/category ranking rules.

```bash
python demo/frontend/app.py
```

This is a rule-based demo, not the hybrid ML recommendation engine.

---

## 📓 Jupyter Notebook

`AmazonRecommendationSystem.ipynb` provides an exploratory walkthrough of the data and recommendation workflow, including:

- Dataset overview and column descriptions
- Data cleaning and category hierarchy processing
- Product statistics and visualizations
- Price, rating, and rating-count analysis
- Review sentiment exploration with TextBlob
- Recommendation model construction
- Leave-one-out evaluation
- Recommendation examples
- Cold-start demonstrations
- User-based collaborative filtering
- Personalized search examples

Sentiment analysis is an exploratory notebook component; it is **not used to rank recommendations** in the hybrid model.

---

## 🔁 MLOps and Model Lifecycle

The MLOps workflow in `mlops.py` provides a local model lifecycle around retraining and monitoring.

### Model versioning and retraining

```bash
python mlops.py retrain amazon.csv
python mlops.py versions
```

The workflow stores versioned data and model artifacts, evaluates a candidate model against the current model on the same hidden products, and promotes a candidate only when its NDCG@10 is within the configured tolerance (no more than 0.005 lower).

### Rollback

```bash
python mlops.py rollback
```

Rollback switches the registry to the previous model version. Restart the Flask app so it loads the updated model.

### Canary workflow

```bash
python mlops.py retrain new_data.csv --canary
python mlops.py promote
python mlops.py abort
```

The web app can route a configured 10% of visitors to a canary model using a stable cookie assignment. This is a rollout mechanism, not a statistically powered A/B testing system; meaningful comparison requires real traffic.

---

## 📊 Monitoring and Drift Detection

### Data drift

```bash
python mlops.py drift new_data.csv
```

The workflow compares distributions of:

- Product category
- Rating
- Discounted price

It calculates Population Stability Index (PSI), flags values above the configured 0.2 threshold, and includes additional checks such as KS tests, chi-square, KL divergence, and an Evidently HTML report.

### Recommendation and interaction monitoring

```bash
python mlops.py monitor
```

Monitoring includes:

- Recall@10 and NDCG@10
- Test-user count
- Recommendation coverage and diversity
- Weekly interaction counts
- Recommendation click-through rate
- Buy-click rate
- Category-interest drift
- ADWIN change detection on interaction streams

The Flask application records searches, product views, search-result clicks, recommendation clicks, and buy-link clicks in `logs/interactions.csv`. These events are currently used for monitoring, **not model training**.

A buy click is only a click on an outbound Amazon link. It is not a confirmed purchase or conversion.

### MLflow tracking

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

MLflow records retraining and monitoring runs, including model version, data hash, promotion decision, canary status, alpha, evaluation metrics, and artifacts.

### Prometheus and Grafana

The monitoring configuration is in `monitoring/`.

```bash
docker compose up
```

- Prometheus collects application metrics from `/metrics`.
- Grafana provides dashboards for event counts, model quality, click-through rate, and buy-click rate.

The dashboard setup is included in the repository; it should be validated in the target environment before being treated as a live monitoring deployment.

---

## 🛠️ Tech Stack

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white" />
  <img src="https://img.shields.io/badge/MLflow-0194E2?style=flat-square&logo=mlflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Prometheus-E6522C?style=flat-square&logo=prometheus&logoColor=white" />
  <img src="https://img.shields.io/badge/Grafana-F46800?style=flat-square&logo=grafana&logoColor=white" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white" />
  <img src="https://img.shields.io/badge/River-ADWIN-4B5563?style=flat-square" />
  <img src="https://img.shields.io/badge/Evidently-Drift_Monitoring-6C5CE7?style=flat-square" />
  <img src="https://img.shields.io/badge/Airflow-Workflow_Scheduling-017CEE?style=flat-square&logo=apacheairflow&logoColor=white" />
</p>

---

## 💻 Installation and Usage

### 1. Clone the repository

```bash
git clone <repository-url>
cd <repository-folder>
```

### 2. Create a virtual environment

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Place `amazon.csv` in the project root, next to the notebook and recommender files.

### 5. Run tests

```bash
python test_recommender.py
python test_mlops.py
```

### 6. Explore the notebook

```bash
jupyter notebook AmazonRecommendationSystem.ipynb
```

### 7. Use the recommender

```python
from recommender import Recommender

rec = Recommender("amazon.csv")

# Find products similar to a listing
rec.similar_products("<product_id>", k=10)

# Recommend products based on reviewer history
rec.recommend_for_user("<user_id>", k=10)

# Optional user-based collaborative method
rec.recommend_for_user("<user_id>", k=10, method="user_based")

# Search and personalize matching products
rec.search("cable", user_id="<user_id>", k=10)

# Recommend existing products from a new product description
rec.recommend_for_text("wireless keyboard and mouse combo", k=10)
```

---

## 📁 Project Components

| Component | Responsibility |
|---|---|
| `recommender.py` | Data processing, similarity matrices, recommendation methods, ranking, and evaluation |
| `AmazonRecommendationSystem.ipynb` | Data exploration, visualizations, model demonstrations, and evaluation walkthrough |
| `frontend/app.py` | Main Flask application using the hybrid recommender |
| `demo/frontend/app.py` | Lightweight CSV-based demonstration app |
| `mlops.py` | Retraining, model registry, promotion, rollback, drift, and monitoring |
| `export_model.py` | Exports the recommender object to a pickle file |
| `test_recommender.py` | Assertion-based tests for recommendation logic |
| `test_mlops.py` | Assertion-based tests for model lifecycle and monitoring |
| `monitoring/` | Prometheus and Grafana configuration |
| `logs/` | Interaction and quality-monitoring history |
| `models/` | Versioned model and dataset artifacts |
| `reports/` | Generated drift reports |
| `requirements.txt` | Python dependencies |

---

## ▶️ Quick Commands

| Task | Command |
|---|---|
| Test recommendation logic | `python test_recommender.py` |
| Test MLOps workflow | `python test_mlops.py` |
| Run notebook | `jupyter notebook AmazonRecommendationSystem.ipynb` |
| Start hybrid web app | `python frontend/app.py` |
| Start lightweight demo | `python demo/frontend/app.py` |
| Retrain and version model | `python mlops.py retrain amazon.csv` |
| Detect data drift | `python mlops.py drift new_data.csv` |
| Run quality monitoring | `python mlops.py monitor` |
| List model versions | `python mlops.py versions` |
| Roll back model | `python mlops.py rollback` |
| Start MLflow UI | `mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001` |
| Start monitoring stack | `docker compose up` |

---

## ⚖️ Limitations and Future Work

### Current limitations

- The dataset does not contain individual user ratings or confirmed purchases.
- Reviewer histories are extremely sparse, limiting collaborative filtering.
- Reviewer IDs may not represent stable real-world customer identities.
- Product variants and repeated reviews require careful preprocessing.
- Offline metrics are sensitive to the small evaluation sample and random seed.
- Search is not evaluated against real query logs.
- Website interaction logs are not yet used to train the recommender.
- Buy-click rate is only an outbound-link proxy, not purchase conversion.
- Canary rollout needs real traffic to produce useful evidence.
- Monitoring infrastructure is configured in the project but should be validated before live use.
- The Flask application loads its model at startup, so model promotion or rollback requires a restart.

### Future improvements

- Collect privacy-conscious, real user-item interaction events with timestamps.
- Build a denser user-item dataset with explicit ratings or richer implicit feedback.
- Retrain from validated interaction logs rather than monitoring them only.
- Compare additional ranking and collaborative-filtering methods when data supports them.
- Run controlled online experiments with sufficient traffic.
- Validate monitoring and deployment workflows in a production-like environment.

---

## 📄 Project Disclaimer

This project is an educational and engineering demonstration built on a public, limited Amazon India listing dataset. It does not represent Amazon's internal recommendation algorithms, use Amazon purchase histories, or claim production-level recommendation quality. Evaluation results apply only to the dataset and protocol described here.

---

<div align="center">

### Built with Python · Machine Learning · Flask · MLOps

*Exploring the full lifecycle of a recommendation system—from data preparation and ranking to evaluation, serving, and monitoring.*

</div>
