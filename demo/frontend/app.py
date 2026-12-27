import os
import re

import pandas as pd
from flask import Flask, redirect, render_template, request


HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(HERE))

app = Flask(__name__)


def find_data_file():
    for folder in (HERE, PROJECT_ROOT):
        path = os.path.join(folder, "amazon.csv")
        if os.path.exists(path):
            return path
    return None


def load_data():
    data_path = find_data_file()
    if data_path is None:
        raise FileNotFoundError("Put amazon.csv next to app.py or in the project folder.")

    df = pd.read_csv(data_path).drop_duplicates("product_id").reset_index(drop=True)
    df["rating"] = pd.to_numeric(
        df["rating"].astype(str).str.replace(r"[^0-9.]", "", regex=True),
        errors="coerce",
    )
    df["rating_count"] = pd.to_numeric(
        df["rating_count"].astype(str).str.replace(r"[^0-9.]", "", regex=True),
        errors="coerce",
    ).fillna(0)
    df["discounted_price"] = pd.to_numeric(
        df["discounted_price"].astype(str).str.replace(r"[^0-9.]", "", regex=True),
        errors="coerce",
    )
    df["actual_price"] = pd.to_numeric(
        df["actual_price"].astype(str).str.replace(r"[^0-9.]", "", regex=True),
        errors="coerce",
    )
    df["about_product"] = df["about_product"].fillna("")

    mean_rating = df["rating"].mean()
    median_votes = df["rating_count"].median()
    df["popularity_score"] = (
        (df["rating_count"] * df["rating"].fillna(mean_rating)
         + median_votes * mean_rating)
        / (df["rating_count"] + median_votes).replace(0, 1)
    )
    df["main_category"] = df["category"].fillna("").astype(str).str.split("|").str[0]
    df["search_text"] = (
        df["product_name"].fillna("").astype(str)
        + " "
        + df["category"].fillna("").astype(str)
        + " "
        + df["about_product"]
    ).str.lower()

    return df


DATA = load_data()
BY_ID = DATA.set_index("product_id", drop=False)


def format_category(text):
    if not isinstance(text, str):
        return text
    text = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)
    return text.replace("&", " & ").replace(",", ", ").replace("|", " > ")


app.jinja_env.filters["format_category"] = format_category


def process_reviews(row):
    try:
        users = [user.strip() for user in str(row["user_name"]).split(",") if user.strip()]
        if not users:
            return []

        review_ids = (
            [item.strip() for item in str(row["review_id"]).split(",")]
            if pd.notna(row["review_id"])
            else []
        )
        titles = (
            [item.strip() for item in str(row["review_title"]).split(",")]
            if pd.notna(row["review_title"])
            else []
        )
        contents = (
            [item.strip() for item in str(row["review_content"]).split(",")]
            if pd.notna(row["review_content"])
            else []
        )

        size = max(len(users), len(review_ids), len(titles), len(contents))
        return [
            {
                "user": users[i] if i < len(users) else "Unknown",
                "review_id": review_ids[i] if i < len(review_ids) else "",
                "title": titles[i] if i < len(titles) else "",
                "content": contents[i] if i < len(contents) else "",
            }
            for i in range(size)
        ]
    except Exception as error:
        print(f"Error processing reviews: {error}")
        return []


DATA["reviews"] = DATA.apply(process_reviews, axis=1)
BY_ID = DATA.set_index("product_id", drop=False)


def search_products(query, k=24):
    query = query.lower().strip()
    if not query:
        return DATA.iloc[0:0]

    terms = [term for term in query.split() if term]
    match = DATA["search_text"].apply(
        lambda text: sum(term in text for term in terms)
    )
    matched = DATA.loc[match > 0].copy()
    matched["_search_score"] = match[match > 0]
    return matched.sort_values(
        ["_search_score", "popularity_score"],
        ascending=[False, False],
        kind="stable",
    ).head(k)


def popular_products(k=12):
    return DATA.sort_values(
        ["popularity_score", "rating_count", "rating"],
        ascending=[False, False, False],
        kind="stable",
    ).head(k)


def related_products(product_id, k=5):
    product = BY_ID.loc[product_id]
    candidates = DATA.loc[
        (DATA["product_id"] != product_id)
        & (DATA["main_category"] == product["main_category"])
    ].copy()
    if candidates.empty:
        candidates = DATA.loc[DATA["product_id"] != product_id].copy()
    return candidates.sort_values(
        ["popularity_score", "rating"],
        ascending=[False, False],
        kind="stable",
    ).head(k)


@app.route("/")
def home():
    query = request.args.get("query", "").strip()

    if query:
        search_results = search_products(query)
        featured_products = DATA.iloc[0:0]
    else:
        search_results = DATA.iloc[0:0]
        featured_products = popular_products()

    return render_template(
        "index.html",
        search_results=search_results,
        featured_products=featured_products,
        query=query,
    )


@app.route("/product/<product_id>")
def product_detail(product_id):
    if product_id not in BY_ID.index:
        return "Product not found", 404

    product = BY_ID.loc[product_id]
    recommendations = related_products(product_id)
    reviews = product["reviews"][:5]
    return render_template(
        "product.html",
        product=product,
        recommendations=recommendations,
        reviews=reviews,
        total_reviews=len(product["reviews"]),
    )


@app.route("/product/<product_id>/reviews")
def product_reviews(product_id):
    if product_id not in BY_ID.index:
        return "Product not found", 404

    product = BY_ID.loc[product_id]
    return render_template(
        "reviews.html",
        product=product,
        reviews=product["reviews"],
    )


@app.route("/buy/<product_id>")
def buy(product_id):
    if product_id not in BY_ID.index:
        return "Product not found", 404
    return redirect(BY_ID.loc[product_id, "product_link"])


if __name__ == "__main__":
    app.run(debug=True)
