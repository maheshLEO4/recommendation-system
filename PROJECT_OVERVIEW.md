# Project Overview

This is an **Amazon product recommender system** built with Python. It combines:

- Content-based recommendations
- Item-item collaborative filtering
- Personalized search
- User cold-start handling
- Product cold-start handling
- A Flask website
- Offline evaluation
- MLOps versioning and rollback
- Data and interaction drift monitoring
- Prometheus and Grafana dashboards
- Optional AWS SageMaker deployment
- Optional Airflow scheduling

The project does not train on purchases or explicit user ratings. It infers reviewer interests from the `user_id` and `review_id` fields in the Amazon listing dataset.

---

## Main Data Flow

```text
amazon.csv
    |
    v
load_listings()
    |
    +--> Clean product information
    +--> Combine duplicate product IDs
    +--> Create product text
    |
    v
build_families()
    |
    +--> Merge listings sharing review IDs
    |
    v
Recommender
    |
    +--> TF-IDF content similarity
    +--> Binary reviewer-item matrix
    +--> Item-item collaborative similarity
    +--> Bayesian weighted popularity
    |
    +--> Similar products
    +--> Recommendations for users
    +--> Personalized search
    +--> New-product recommendations
    |
    v
Flask website / SageMaker / notebook
```

The core implementation is in `recommender.py`.

---

# Dataset

The project uses `amazon.csv`.

The README describes it as containing:

- 1,465 rows
- 16 columns
- 1,351 unique `product_id` values
- 1,181 merged product families after removing review-sharing variants
- Products mainly from Electronics, Home and Kitchen, and Computers and Accessories

## Columns

| Column | Meaning |
|---|---|
| `product_id` | Unique identifier for a listing |
| `product_name` | Product title |
| `category` | Pipe-separated category hierarchy |
| `discounted_price` | Current or discounted price |
| `actual_price` | Original price |
| `discount_percentage` | Displayed discount |
| `rating` | Average rating |
| `rating_count` | Number of ratings |
| `about_product` | Product description |
| `user_id` | Sampled reviewer IDs associated with the listing |
| `user_name` | Reviewer display names |
| `review_id` | IDs of associated reviews |
| `review_title` | Review titles |
| `review_content` | Review text |
| `img_link` | Product image URL |
| `product_link` | External Amazon product URL |

## Important Dataset Limitations

There is no real per-user rating dataset.

The `user_id` column contains a comma-separated list of people who reviewed a listing. Therefore, this project uses a binary interpretation:

```text
Reviewer reviewed product = 1
Reviewer did not review product = 0
```

It does not know:

- Exact rating each user gave
- Purchase timestamps
- Purchase events
- Add-to-cart events
- Search logs
- Real click-through behavior
- Whether a reviewer bought or only looked at the listing

Accordingly, this project should not be considered a production-level personalization system.

---

# Product-Family Processing

The most important preprocessing step is variant merging.

Listings can represent colour, size or cable-length variants of the same product. These variants often share the same review IDs. Treating every variant as a separate item could let review data leak into evaluation.

## `build_families()`

The function in `recommender.py`:

1. Reads all `review_id` values.
2. Creates one column for each review ID.
3. Builds a sparse listing-to-review matrix.
4. Calculates `incidence @ incidence.T`.
5. Uses connected components to identify listings linked through shared reviews.
6. Assigns every listing a numeric `family` ID.

For example:

```text
Cable A --- review r1 --- Cable A2
                         |
                         r2
                         |
Cable B
```

If they share a review, they belong to one product family.

## Representative Listing

For each family, the project keeps the listing with the highest `rating_count` as the representative item.

```python
self.items = (
    self.listings
    .drop_duplicates("family")
    .sort_values("family")
    .reset_index(drop=True)
)
```

This means recommendations operate at **family level**, not raw listing level.

---

# Recommendation Methods

## 1. Content-Based Filtering

The project converts product text into TF-IDF vectors.

The text consists of:

```text
product name
+
top-level and full category
+
product description
```

It deliberately excludes review text. This prevents a held-out user's review from leaking into a content score during evaluation.

TF-IDF then calculates cosine similarity between all item pairs:

```text
cosine(name, category, description)
```

A return of `1` means the item text is very similar; `0` means no meaningful text overlap.

The output is stored as:

```python
self.content
```

---

## 2. Collaborative Filtering

The project builds a reviewer-item matrix.

Rows represent reviewers, and columns represent product families.

```text
              Cable  Keyboard  Mouse  Kettle
Reviewer A       1        1      0      0
Reviewer B       1        0      1      0
Reviewer C       0        1      0      1
```

The matrix values are binary:

- `1`: reviewer reviewed an item
- `0`: reviewer did not review an item

Column vectors are normalized and multiplied with their transposed versions:

```python
self.collab = (columns.T @ columns).toarray()
```

This produces item-item cosine similarity.

The diagonal is set to zero so a recommendation is not based solely on the item itself.

---

## 3. User-Based Collaborative Filtering

The method is available through:

```python
recommend_for_user(user_id, method="user_based")
```

It:

1. Finds users with overlapping review history.
2. Re-normalizes those overlaps.
3. Adds the items reviewed by those users.
4. Ranks the resulting items.
5. Removes the user's existing history.

The method is generally weak here because reviewer overlap is small.

The README reports:

- 201 reviewers have at least two distinct items
- Most of the 9,050 reviewers have no meaningful overlap
- User-based filtering scored zero on the offline metrics in tested seeds

---

## 4. Hybrid Recommender

The main recommendation formula is:

```text
hybrid_score =
    alpha × normalized_content_score
    +
    (1 - alpha) × normalized_collaborative_score
```

Where:

- `content` is product-description similarity
- `collaborative` is reviewer-co-review behavior
- `alpha` is between `0` and `1`
- Both scores are scaled by their maximum value

The default is:

```python
alpha = 0.75
```

This gives content similarity 75% of the hybrid weight and collaborative similarity 25%.

The project considers:

```text
0
0.1
0.25
0.5
0.75
0.9
1
```

It picks the value with the highest validation NDCG@10.

---

## 5. Popularity Fallback

Unknown users and users without history receive Bayesian weighted ratings:

```text
weighted_rating =
    (rating_count × rating + median_votes × mean_rating)
    /
    (rating_count + median_votes)
```

This:

- Rewards highly rated products
- Pulls products with few ratings toward the overall mean
- Gives more stable new-user recommendations
- Does not assume information that the data does not contain

This fallback is used when:

- `user_id` is unknown
- The user has no review history
- A cold-start method is selected

---

## 6. New-Product Recommendations

```python
recommend_for_text(description)
```

This function:

1. Converts the supplied description into the existing TF-IDF vocabulary.
2. Calculates similarity with existing product families.
3. Returns the most text-similar items.
4. Ranks equally similar items using popularity.

This handles a product that has no review history.

---

## 7. Personalized Search

```python
search(query, user_id)
```

Search uses TF-IDF on:

- Product name
- Category
- Description

The score is:

```text
query match score
+
0.3 × normalized user taste score
```

By default:

- Only products matching the query are returned
- Personalization reorders matching items
- Unknown users receive plain search
- Search text is matched without review text

This is not used in offline evaluation because the dataset has no real search logs.

---

# Ranking and Explanations

The internal `_rank()` function:

1. Calculates a score for every product family.
2. Sets reviewed or previously viewed families to negative infinity.
3. Sorts primarily by predicted score.
4. Breaks ties by popularity.
5. Returns up to `k` valid results.

The `_table()` function adds an explanation to each result:

| Situation | Reason |
|---|---|
| No user history | "Highly rated overall" |
| Collaborative overlap | "Reviewed by people who reviewed your item(s)" |
| Content similarity | "Similar product description" |
| User-based method | "Reviewed by people with similar reviews" |
| No matching signal | "Highly rated overall" |

---

# Evaluation

Evaluation is implemented in `evaluate()` in `recommender.py`.

## Leave-One-Out Procedure

1. Identify reviewers with at least two product families.
2. Shuffle them using the requested random seed.
3. Randomly hide one item for every eligible reviewer.
4. Remove the hidden interactions.
5. Refit the collaborative matrix.
6. Divide users:
   - Half are validation users
   - Half are test users
7. Try each alpha value on validation users.
8. Measure test users with the selected alpha.
9. Restore the full collaborative matrix.

## Metrics

| Metric | Meaning |
|---|---|
| Precision@10 | Fraction of recommendations that is relevant in the top 10 |
| Recall@10 | Fraction of hidden items found in the top 10 |
| NDCG@10 | Ranking quality, weighted by position |
| MAP@10 | Mean reciprocal-rank-style score |

In this dataset, each user has at most one hidden item.

Therefore:

```text
Maximum Precision@10 = 1 / 10 = 0.1
```

The README reports seed-42 hybrid results of approximately:

| Metric | Value |
|---|---|
| Precision@10 | 0.0089 |
| Recall@10 | 0.0891 |
| NDCG@10 | 0.0452 |
| MAP@10 | 0.0324 |

These values represent the quality of this specific sample, not a guarantee of real-world performance.

---

# Jupyter Notebook

The notebook is `AmazonRecommendationSystem.ipynb`.

It contains approximately 35 cells covering:

1. Project introduction
2. Dataset description
3. Imports
4. Raw data preview
5. Column documentation
6. Data cleaning
7. Hierarchical category conversion
8. Product-level metrics
9. Price and rating plots
10. Rating distributions
11. Sentiment analysis
12. Recommendation training
13. Leave-one-out evaluation
14. Recommendation examples
15. Cold-start recommendations
16. User-based collaborative filtering
17. Personalized search demonstration

## Sentiment Analysis

The notebook uses TextBlob:

- Polarity greater than `0.1`: Positive
- Polarity less than `-0.1`: Negative
- Everything else: Neutral

It groups ratings by sentiment and plots the distribution.

Sentiment is an exploratory notebook feature. It is not used to generate hybrid recommendations.

---

# Model Export

`export_model.py` has a single purpose:

```python
pickle.dump(Recommender("amazon.csv"), f)
```

It creates:

```text
recommender.pkl
```

The exported object contains:

- Listings
- Merged families
- TF-IDF matrices
- Collaborative matrices
- Reviewer histories
- Popularity scores
- Selected alpha

The Flask app first tries to load `recommender.pkl` or a versioned MLOps model.

---

# Flask Web Application

The web app is `frontend/app.py`.

It runs with:

```bash
python frontend/app.py
```

## Startup

At startup it:

1. Reads the stable model registry entry.
2. Loads that model's data and pickle file.
3. Falls back to `amazon.csv` and `recommender.pkl`.
4. Calculates the offline MAP.
5. Loads an optional canary model.
6. Registers Prometheus metrics.
7. Calculates and publishes quality gauges.

## Routes

| Route | Purpose |
|---|---|
| `/` | Product search and featured recommendations |
| `/product/<id>` | Product details, reviews and similar products |
| `/product/<id>/reviews` | Full review list |
| `/buy/<id>` | Logs a buy click and redirects to Amazon |
| `/metrics` | Prometheus metrics |

## Home Page

`/?user=<user_id>` returns personalized recommendations.

`/?query=<search>` returns search results.

When neither is supplied, the homepage randomly samples 12 products.

## Product Page

The product page:

- Shows product details
- Shows up to five reviews
- Calculates five similar products
- Calculates hybrid similarity for each recommendation
- Links to the Amazon listing

The template is `index.html`, `product.html`, and `reviews.html`.

## Buy Click

The `/buy/<product_id>` route is a stand-in for conversion.

It does not confirm a purchase. It only confirms that a visitor clicked a link.

---

# MLOps

The MLOps implementation is `mlops.py`.

Everything is stored locally:

```text
models/
logs/
reports/
mlruns/
mlflow.db
```

## Model Registry

`models/registry.json` tracks:

- Current model version
- Previous versions
- Canary version
- Data hash
- Item count
- Offline metrics
- Creation time
- Promotion status

The currently registered version is v1.

## Retraining

```bash
python mlops.py retrain amazon.csv
```

The retraining process:

1. Copies the new CSV into `models/vN.csv`.
2. Creates `Recommender`.
3. Pickles it as `models/vN.pkl`.
4. Builds the same hidden-product test pairs.
5. Scores the new model.
6. Scores the current model on the same hidden products.
7. Promotes if NDCG@10 does not fall by more than `0.005`.
8. Records the run in MLflow.
9. Updates the registry.

The NDCG tolerance is:

```python
TOLERANCE = 0.005
```

---

## Canary Deployment

```bash
python mlops.py retrain new.csv --canary
python mlops.py promote
python mlops.py abort
```

A canary model receives 10% of visitors.

The web app assigns a visitor to the stable or canary model using a cookie:

```python
CANARY_SHARE = 0.1
```

The assignment remains stable for 30 days unless the cookie is cleared.

This provides a local canary rollout, but it is not an A/B testing framework.

---

## Rollback

```bash
python mlops.py rollback
```

Rollback:

1. Removes the active canary, if present.
2. Changes `current` to the previous version.
3. Saves the registry.

The website must be restarted because it loads models at startup.

---

# Interaction Logging

The web app writes events to `logs/interactions.csv`.

Fields:

- Time
- Event
- User ID
- Product ID
- Search query
- Model version

Logged events include:

| Event | Meaning |
|---|---|
| `search` | Search submitted |
| `view` | Product page viewed |
| `search_click` | Product selected from search results |
| `recommendation_click` | Product selected from recommendations |
| `buy_click` | Amazon buy link clicked |

Logged interactions are used for monitoring, not model training.

---

# Quality Monitoring

The command:

```bash
python mlops.py monitor
```

calculates:

- Recall@10
- NDCG@10
- Test-user count
- Coverage
- Diversity
- Weekly interaction counts
- Recommendation click-through rate
- Buy-click rate
- Interest drift

## Coverage

Coverage is:

```text
Unique items recommended
/
Total available items
```

## Diversity

Diversity is based on subcategory difference:

```text
Distinct subcategories in recommended list
/
Recommended-list size
```

## ADWIN

River's ADWIN detector looks for changes in the recommendation click stream.

It reports positions where the average stream behavior appears to change.

## Interest Drift

Interest drift compares categories opened in the older half of the interaction log against categories opened in the newer half.

It requires at least 100 product views.

---

# Drift Detection

The command:

```bash
python mlops.py drift new_data.csv
```

compares the current model's data against a new data file.

## PSI Drift

Population Stability Index is calculated for:

- Main category
- Rating
- Discounted price

The threshold is:

```python
PSI_LIMIT = 0.2
```

A value above `0.2` is marked as drift.

## Statistical Tests

The project also calculates:

- Kolmogorov-Smirnov tests for rating and price
- Chi-square test for category distribution
- KL divergence for category distribution
- Evidently data-drift HTML report

The Evidently report is normally generated in `reports/drift.html`.

---

# MLflow

MLflow tracks retraining and monitoring runs.

The local SQLite database is `mlflow.db`.

Start the UI with:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

It records:

- Model version
- Data hash
- Promotion decision
- Canary flag
- Alpha
- Recall
- NDCG
- Coverage
- Diversity
- Model artifacts

---

# Prometheus and Grafana

The monitoring configuration is in `monitoring/`.

## Prometheus

`prometheus.yml` scrapes:

```text
host.docker.internal:5000
```

The Flask app exposes metrics at:

```text
/metrics
```

## Docker Compose

`docker-compose.yml` starts:

- Prometheus on port 9090
- Grafana on port 3000

Grafana credentials:

```text
Username: admin
Password: admin
```

## Grafana Dashboard

`recommender.json` shows:

- Event counts
- Current model quality
- Click-through rate by model version
- Buy-click rate by model version

---

# Airflow

The Airflow DAG is `recommender_dag.py`.

It runs weekly:

```text
Drift check
    ->
Retraining
    ->
Monitoring
```

Configure it with environment variables:

```text
RECOMMENDER_DIR
RECOMMENDER_PYTHON
RECOMMENDER_DATA
```

Example:

```bash
RECOMMENDER_DIR=/path/to/amazon_recommender
RECOMMENDER_PYTHON=/path/to/python
RECOMMENDER_DATA=amazon.csv
```

Airflow is not included in `requirements.txt` and may need a separate environment.

---

# AWS SageMaker

## Deployment Script

`deploy.py` creates a serverless SageMaker endpoint.

It:

1. Packages `amazon.csv`, `recommender.py`, and `inference.py`.
2. Uploads the package to S3.
3. Uses the scikit-learn SageMaker container.
4. Creates a model.
5. Creates a serverless endpoint configuration.
6. Creates or updates the endpoint.
7. Sends a test search request.

Commands:

```bash
python aws_sagemaker/deploy.py deploy
python aws_sagemaker/deploy.py delete
```

Endpoint name:

```text
amazon-recommender
```

Configuration:

- Serverless memory: 4096 MB
- Maximum concurrency: 1

AWS costs apply.

## SageMaker Request Handler

`inference.py` accepts JSON actions:

| Action | Required field | Optional field |
|---|---|---|
| `similar` | `product_id` | `k` |
| `user` | none; new users work too | `user_id`, `k` |
| `search` | `query` | `user_id`, `k` |
| `text` | `description` | `k` |

It rebuilds the recommender from `amazon.csv` at container startup instead of loading a trained pickle.

The Flask website does not automatically call SageMaker. The deployment is a separate endpoint.

---

# Tests

## Recommender Tests

`test_recommender.py` uses a small synthetic dataset.

It checks:

- Duplicate product merging
- Shared-review family merging
- Exclusion of the source product
- Cold-start popularity
- New-text recommendations
- Evaluation model restoration
- Search behavior
- User-based recommendations
- Valid metric ranges

Run it with:

```bash
python test_recommender.py
```

## MLOps Tests

`test_mlops.py` checks MLOps behavior in a temporary directory.

It verifies:

- PSI drift
- Retraining
- Version promotion
- Rollback
- Canary promotion and cancellation
- Statistical tests
- ADWIN behavior
- Evidently report generation
- Interaction logging
- Click-through calculation
- Monitoring

Run it with:

```bash
python test_mlops.py
```

These are assertion-based scripts, not a pytest suite.

---

# Dependencies

`requirements.txt` lists:

- NumPy
- Pandas
- SciPy
- scikit-learn
- Matplotlib
- Seaborn
- TextBlob
- Jupyter Notebook
- Flask
- MLflow
- Evidently
- River
- Prometheus client

The virtual environment is included in `venv/`, but it should normally not be committed.

AWS and Airflow dependencies are not all included in `requirements.txt`.

---

# Typical Runtime Flow

## Local Notebook

```text
Load amazon.csv
  -> Clean and merge variants
  -> Build TF-IDF
  -> Build collaborative matrix
  -> Evaluate
  -> Print recommendations
```

## Local Flask Website

```text
Load registered model or recommender.pkl
  -> Read request
  -> Select stable or canary model
  -> Generate search or recommendation response
  -> Render template
  -> Log events
  -> Expose Prometheus metrics
```

## MLOps Retraining

```text
Copy new data
  -> Build candidate model
  -> Compare with current model
  -> Promote or reject
  -> Save version
  -> Optionally expose as canary
  -> Record in MLflow
```

---

# Strengths

- Clear separation between core logic and deployment code
- Shared recommender logic across notebook, web app and SageMaker
- Hybrid content and collaborative recommendation
- Family merging reduces variant-level evaluation leakage
- Explicit cold-start behavior
- Offline evaluation
- Model versioning
- Canary deployment
- Rollback
- Data drift and interaction monitoring
- Testable synthetic unit tests
- Multiple deployment options

---

# Limitations

- Collaborative filtering is weak because reviewers rarely have overlapping histories
- Reviews are treated as binary implicit feedback
- User IDs are probably not stable real Amazon customer identities
- Data can contain repeated reviewers and variant listings
- Buy clicks are not purchases
- Search and click logs do not provide real training labels
- Evaluation metrics are small and sensitive to seed selection
- Sentiment analysis is not used for ranking
- Canary testing needs real traffic
- Prometheus and Grafana setup has not been run as part of the project
- The Flask app loads models at startup and needs restart for rollback or promotion
- SageMaker deployment may incur AWS charges
- Airflow requires a Linux, macOS or WSL environment
- The `project/` directory contains an additional copy of `amazon.csv` and is not used as a core package
- The included virtual environment increases repository size and should normally be recreated rather than stored