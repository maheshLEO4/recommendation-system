# Amazon Hybrid Product Recommendation System

A **hybrid** product recommender that combines content similarity with collaborative filtering, built on a public Amazon India listing dataset.

## Dataset

`amazon.csv`: 1,465 rows, 16 columns, 1,351 unique products, mostly Electronics, Home & Kitchen, and Computers & Accessories.

Columns: `product_id`, `product_name`, `category`, `discounted_price`, `actual_price`, `discount_percentage`, `rating`, `rating_count`, `about_product`, `user_id`, `user_name`, `review_id`, `review_title`, `review_content`, `img_link`, `product_link`.

### Limitations

- `user_id` is a list of sampled reviewers per product. There are **no per-user ratings** and no purchases, clicks or timestamps.
- Of 9,050 reviewers, only 201 have two or more distinct items.
- Colour and length variants repeat the same reviews.
- Results describe this sample only and should not be read as real-world performance.

## Workflow

```mermaid
flowchart LR
    A[amazon.csv] --> B[One row per product]
    B --> C[Merge variants that share reviews]
    C --> D[TF-IDF content similarity]
    C --> E[Reviewer-item matrix]
    D --> F[Hybrid score]
    E --> F
    F --> G[Recommendations]
    C --> H[Popularity fallback]
    H --> G
```

## Method

| Part | How it works |
|---|---|
| Content-based | TF-IDF on product name, category and description; cosine similarity. Review text is excluded to avoid test leakage. |
| Collaborative | Item-item cosine similarity on a binary reviewer-item matrix (implicit feedback). |
| User-based collaborative | Items reviewed by people whose review history overlaps with yours. Available as `method="user_based"`; not part of the hybrid score. |
| Personalized search | Products matching the query, reordered toward the reviewer's history. Not evaluated, as there are no search logs. |
| Hybrid | `score = alpha × content + (1 − alpha) × collaborative`, each scaled by its maximum. |
| Weight selection | `alpha` is picked from 0, 0.1, 0.25, 0.5, 0.75, 0.9 and 1 by NDCG@10 on validation users. |
| Personalization | Scores are summed over the items a reviewer has reviewed; those items are excluded. Most reviewers have only one. |
| New user | Ranked by Bayesian weighted rating. |
| New product | Matched to existing items by its text description. |

Each recommendation from `similar_products` and `recommend_for_user` includes a short reason.

## Evaluation

Hybrid system, leave-one-out on the 201 eligible reviewers. One item is hidden per reviewer and all hidden interactions are removed before fitting. 100 reviewers select `alpha` (0.75 was chosen) and the other 101 give these scores (seed 42):

| Method | Precision@10 | Recall@10 | NDCG@10 | MAP@10 |
|---|---|---|---|---|
| Hybrid | 0.0089 | 0.0891 | 0.0452 | 0.0324 |

- With one hidden item per reviewer, Precision@10 cannot exceed 0.1.
- Over seeds 0–9, NDCG@10 ranged from about 0.03 to 0.07.
- User-based collaborative filtering, tested the same way, scored 0 on all four metrics (seeds 0–9).
- Reviewer overlap in this data is very small, so the collaborative part adds no measurable accuracy to these scores.

## Example

Similar products for *AmazonBasics Flexible Premium HDMI Cable, 3-Foot*:

1. AmazonBasics High-Speed Braided HDMI Cable, 3 Feet
2. Tizum High Speed HDMI Cable with Ethernet
3. BlueRigger High Speed HDMI Cable with Ethernet
4. Amazon Basics HDMI Coupler
5. Rts High Speed HDMI Cable, 10 Meters

## Installation and use

Put `amazon.csv` next to the notebook, then:

```bash
pip install -r requirements.txt
python test_recommender.py
jupyter notebook AmazonRecommendationSystem.ipynb
```

```python
from recommender import Recommender

rec = Recommender("amazon.csv")
rec.similar_products("<product_id>", k=10)
rec.recommend_for_user("<user_id>", k=10)
rec.recommend_for_user("<user_id>", k=10, method="user_based")
rec.search("cable", user_id="<user_id>", k=10)
rec.recommend_for_text("wireless keyboard and mouse combo", k=10)
```

## Web application

`frontend/app.py` uses the hybrid recommender for similar products and search. Keep your `templates/` folder next to it, then run:

```bash
python frontend/app.py
```

Open `/?user=<user_id>` to see personalized recommendations and search. The MAP value passed to the product page is the MAP@10 of the whole system, not of that product.

### Demonstration without a recommender model

`demo/frontend/app.py` runs a separate website that does not load
`recommender.pkl`, MLflow models, the MLOps registry or `recommender.py`.

It uses only CSV data and direct popularity/search rules:

- The homepage shows Bayesian-weighted popular products.
- Search matches words against product name, category and description.
- Product pages show products from the same top-level category, ranked by
  Bayesian weighted rating.

Start it with:

```bash
python demo/frontend/app.py
```

## Monitoring and retraining (MLOps)

| Feature | How |
|---|---|
| Interaction logging | The website writes searches, product views and suggestion clicks to `logs/interactions.csv`. |
| Data drift | PSI on category, rating and price; above 0.2 is flagged. |
| Interest drift | PSI on categories opened, older half of the log against newer half (needs 100 views). |
| Quality monitoring | Recall@10, NDCG@10, coverage, diversity and weekly click-through rate. History is kept in `logs/quality.csv`. |
| Retraining | A new model replaces the current one only if its NDCG@10 is no more than 0.005 lower on the same hidden products. |
| Versioning and rollback | Each version's data and model are kept in `models/`. |

```bash
python mlops.py retrain amazon.csv     # first run creates v1
python mlops.py drift new_data.csv
python mlops.py monitor
python mlops.py versions
python mlops.py rollback               # then restart the website
```

Logged activity is used for monitoring only, not yet for training.

### Tools

| Tool | Use | How to run |
|---|---|---|
| KS, chi-square, KL | Extra drift measures | `python mlops.py drift new_data.csv` |
| Evidently | Drift report in `reports/drift.html` | same command |
| ADWIN (River) | Changes in the click stream | `python mlops.py monitor` |
| MLflow | Records each retrain and monitor run | `mlflow ui --backend-store-uri sqlite:///mlflow.db` |
| Canary | New model for 10% of visitors | `retrain data.csv --canary`, then `promote` or `abort` |
| Buy-click rate | Stand-in for conversion rate | link to `/buy/<product_id>` |
| Prometheus and Grafana | Live dashboard from `/metrics` | start the website, then `docker compose up` in `monitoring/` |
| Airflow | Weekly drift check, retrain and monitor | copy or point the DAGs folder to `dags/` |

To count buy clicks, add this to `product.html`:

```html
<a href="/buy/{{ product.product_id }}">Buy on Amazon</a>
```

Notes:

- Airflow is installed separately (`pip install apache-airflow`, in its own environment) and needs Linux, macOS or WSL on Windows.
- The Prometheus and Grafana setup has not been run yet. On Linux, the website must listen on an address Docker can reach.
- Buy clicks are not purchases. Canary results and click rates mean little without real visitors.

## Amazon SageMaker

`aws_sagemaker/deploy.py` serves the recommender from a serverless endpoint. In a SageMaker JupyterLab terminal, from the project folder:

```bash
pip install -U "sagemaker>=3" boto3
python aws_sagemaker/deploy.py deploy
python aws_sagemaker/deploy.py delete
```

It needs `amazon.csv`, and an execution role that can use SageMaker and S3. The website does not call the endpoint. AWS may charge for use.

## Future work

Not implemented in this project:

- **Better collaborative filtering:** needs one row per user, item, rating and timestamp, with many users having several items.
- **Interaction tracking** (clicks, views, purchases, add-to-carts, searches): needs a web app with real users.
- **Deep learning models** (recurrent or graph neural networks): need much more interaction data.
- **A/B testing:** needs live users split into groups.
- **Personalized banners, emails and pricing:** need a running store; pricing also raises ethical concerns.
