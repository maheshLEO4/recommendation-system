# app.py
import os
import pickle
import random
import re
import sys
from urllib.parse import parse_qs, urlparse

from flask import Flask, Response, g, redirect, render_template, request
import pandas as pd
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(HERE))  # recommender.py may sit one folder up

import mlops
from recommender import Recommender, evaluate


def find_file(name):
    for folder in (HERE, os.path.dirname(HERE)):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return path
    return None


app = Flask(__name__)


def format_category(text):
    """'Computers&Accessories|USBCables' -> 'Computers & Accessories > USB Cables'."""
    if not isinstance(text, str):
        return text
    text = re.sub(r'(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])', ' ', text)
    return text.replace('&', ' & ').replace(',', ', ').replace('|', ' > ')


app.jinja_env.filters['format_category'] = format_category


def process_reviews(row):
    """Extract multiple reviews from comma-separated entries"""
    try:
        # Get users
        users = [u.strip() for u in str(row['user_name']).split(',') if u.strip()]
        n_users = len(users)
        if n_users == 0:
            return []
            
        # Process review IDs
        review_ids = []
        if pd.notna(row['review_id']):
            review_ids = [r.strip() for r in str(row['review_id']).split(',')]
            
        # Process titles
        titles = []
        if pd.notna(row['review_title']):
            titles = [t.strip() for t in str(row['review_title']).split(',')]
            
        # Process contents
        contents = []
        if pd.notna(row['review_content']):
            # Split by commas but be smarter about it since reviews might contain commas
            parts = []
            part = ""
            in_quote = False
            for char in str(row['review_content']):
                if char == '"':
                    in_quote = not in_quote
                elif char == ',' and not in_quote:
                    parts.append(part.strip())
                    part = ""
                    continue
                part += char
            if part:
                parts.append(part.strip())
            contents = parts

        # Ensure all lists have same length by padding
        max_len = max(n_users, len(review_ids), len(titles), len(contents))
        users = users + ['Unknown'] * (max_len - len(users))
        review_ids = review_ids + [''] * (max_len - len(review_ids))
        titles = titles + [''] * (max_len - len(titles))
        contents = contents + [''] * (max_len - len(contents))

        # Create review objects
        return [{
            'user': users[i] if i < len(users) else 'Unknown',
            'review_id': review_ids[i] if i < len(review_ids) else '',
            'title': titles[i] if i < len(titles) else '',
            'content': contents[i] if i < len(contents) else ''
        } for i in range(max_len)]

    except Exception as e:
        print(f"Error processing reviews: {e}")
        return []


def load_data(version=None):
    """version is (model path, data path) from mlops, or None for the plain files."""
    data_path = version[1] if version else find_file("amazon.csv")
    if data_path is None:
        raise FileNotFoundError("Put amazon.csv next to app.py or one folder up.")

    # Text shown on the pages is left as written; cleaning happens inside the recommender.
    df = pd.read_csv(data_path).drop_duplicates("product_id").reset_index(drop=True)
    df['discount_percentage'] = pd.to_numeric(df['discount_percentage'].astype(str).str.replace('%', ''), errors='coerce')
    df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
    df['rating_count'] = pd.to_numeric(df['rating_count'].astype(str).str.replace(',', ''), errors='coerce').fillna(0).astype(int)
    df['about_product'] = df['about_product'].fillna('')
    df['reviews'] = df.apply(process_reviews, axis=1)

    model_path = version[0] if version else find_file("recommender.pkl")
    if model_path:
        with open(model_path, "rb") as f:
            rec = pickle.load(f)
    else:
        rec = Recommender(data_path)

    # One score for the whole system, measured on held-out reviews.
    results, _ = evaluate(rec, k=10)
    system_map = 0.0 if results is None else float(results.loc["hybrid", "MAP@10"])

    return {"df": df, "by_id": df.set_index("product_id", drop=False), "rec": rec, "map": system_map}


reg = mlops.registry()  # set by: python mlops.py retrain
stable = load_data(mlops.current_files())
stable["version"] = str(reg["current"] or "")
canary = None
if reg.get("canary"):
    canary = load_data((mlops.version_file(reg["canary"], "pkl"), mlops.version_file(reg["canary"], "csv")))
    canary["version"] = str(reg["canary"])

EVENTS = Counter("recommender_events_total", "Website events", ["event", "version"])
QUALITY = Gauge("recommender_quality", "Offline quality of the current model", ["metric"])
for name, value in {**(mlops.score(stable["rec"], mlops.held_out(stable["rec"])) or {}),
                    **mlops.coverage_and_diversity(stable["rec"])}.items():
    QUALITY.labels(name).set(value)


@app.before_request
def choose_model():
    """Canary rollout: a fixed share of visitors gets the new model."""
    g.bucket = request.cookies.get("bucket", type=float)
    if g.bucket is None:
        g.bucket = random.random()
    g.model = canary if canary and g.bucket < mlops.CANARY_SHARE else stable


@app.after_request
def remember_bucket(response):
    if canary and "bucket" not in request.cookies:
        response.set_cookie("bucket", str(g.bucket), max_age=30 * 24 * 3600, samesite="Lax")
    return response


def log(event, **fields):
    mlops.log_event(event, version=g.model["version"], **fields)
    EVENTS.labels(event, g.model["version"]).inc()


def get_recommendations(product_id, num=5):
    try:
        rec, by_id = g.model["rec"], g.model["by_id"]
        ids = rec.similar_products(product_id, k=num)["product_id"].tolist()
        recommendations = by_id.loc[ids].reset_index(drop=True)
        family = rec.family_of[product_id]
        recommendations['similarity'] = [float(rec.content[family, rec.family_of[i]]) for i in ids]
        recommendations['map'] = g.model["map"]
        return recommendations[['product_id', 'product_name', 'rating', 'img_link', 'discounted_price', 'actual_price', 'similarity', 'map']]
    except Exception as e:
        print(f"Error getting recommendations: {e}")
        return pd.DataFrame()


def log_product_view(product_id):
    """Work out from the previous page whether this view was a click on a suggestion."""
    rec = g.model["rec"]
    if product_id not in rec.family_of:
        return
    previous = urlparse(request.referrer or '')
    source = re.fullmatch(r'/product/([^/]+)', previous.path)
    event = "view"
    if source and source.group(1) in rec.family_of:
        if product_id in rec.similar_products(source.group(1), k=5)["product_id"].tolist():
            event = "recommendation_click"
    elif parse_qs(previous.query).get("query"):
        event = "search_click"
    log(event, product_id=product_id)


@app.route('/')
def home():
    query = request.args.get('query', '').strip()
    user_id = request.args.get('user', '').strip()  # optional: /?user=<user_id>
    df, rec, by_id = g.model["df"], g.model["rec"], g.model["by_id"]

    if user_id:
        featured_products = by_id.loc[rec.recommend_for_user(user_id, k=12)["product_id"]]
    else:
        featured_products = df.sample(min(12, len(df)))

    if query:
        log("search", user_id=user_id, query=query)
        search_results = by_id.loc[rec.search(query, user_id=user_id or None, k=24)["product_id"]]
    else:
        search_results = pd.DataFrame()

    return render_template('index.html',
                           search_results=search_results,
                           featured_products=featured_products,
                           query=query)


@app.route('/product/<product_id>')
def product_detail(product_id):
    try:
        df = g.model["df"]
        product = df[df['product_id'] == product_id].iloc[0]
        log_product_view(product_id)
        recommendations = get_recommendations(product_id)
        reviews = product['reviews'][:5]  # Show first 5 reviews on product page
        total_reviews = len(product['reviews'])
        return render_template('product.html',
                            product=product,
                            recommendations=recommendations,
                            reviews=reviews,
                            total_reviews=total_reviews)
    except Exception as e:
        print(f"Error rendering product page: {e}")
        return "Product not found or error loading product details", 404


@app.route('/product/<product_id>/reviews')
def product_reviews(product_id):
    try:
        df = g.model["df"]
        product = df[df['product_id'] == product_id].iloc[0]
        return render_template('reviews.html',
                            product=product,
                            reviews=product['reviews'])
    except Exception as e:
        print(f"Error rendering reviews page: {e}")
        return "Product not found or error loading reviews", 404


@app.route('/buy/<product_id>')
def buy(product_id):
    """Count a buy click, then send the visitor to the store page."""
    by_id = g.model["by_id"]
    if product_id not in by_id.index:
        return "Product not found", 404
    log("buy_click", product_id=product_id)
    return redirect(by_id.loc[product_id, "product_link"])


@app.route('/metrics')
def metrics():
    return Response(generate_latest(), content_type=CONTENT_TYPE_LATEST)


if __name__ == '__main__':
    app.run(debug=True)