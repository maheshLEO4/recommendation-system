"""Shared recommendation logic for the notebook and the Flask app.

Items are "product families": listings that share at least one review_id are
merged, because colour/length variants repeat the same reviews. Treating them
as separate items would leak test data into collaborative filtering.
"""
import re

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ALPHAS = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]  # weight of the content score


def split_ids(value):
    if pd.isna(value):
        return []
    return [x.strip() for x in str(value).split(",") if x.strip()]


def clean_text(text):
    text = "" if pd.isna(text) else str(text).lower()
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", text).split())


def _number(series):
    return pd.to_numeric(series.astype(str).str.replace(r"[^0-9.]", "", regex=True), errors="coerce")


def load_listings(source):
    """One row per product_id, with a clean 0..n-1 index."""
    df = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    df["rating"] = _number(df["rating"])
    df["rating_count"] = _number(df["rating_count"]).fillna(0)

    # Keep every reviewer seen across duplicate rows of the same product.
    joined = lambda s: ",".join(dict.fromkeys(x for v in s for x in split_ids(v)))
    ids = df.groupby("product_id", sort=False)[["user_id", "review_id"]].agg(joined)
    df = (df.sort_values("rating_count", ascending=False, kind="stable")
            .drop_duplicates("product_id")
            .drop(columns=["user_id", "review_id"])
            .join(ids, on="product_id")
            .reset_index(drop=True))

    # Split the hierarchy BEFORE cleaning, otherwise the '|' separators are lost.
    parts = df["category"].fillna("").str.split("|")
    df["main_category"] = parts.str[0]
    df["category_text"] = parts.str.join(" ")
    return df


def build_families(listings):
    """Label listings that are connected through shared review_ids."""
    review_index, rows, cols = {}, [], []
    for i, value in enumerate(listings["review_id"]):
        for rid in split_ids(value):
            rows.append(i)
            cols.append(review_index.setdefault(rid, len(review_index)))
    n = len(listings)
    inc = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, max(len(review_index), 1)))
    return connected_components(inc @ inc.T, directed=False)[1]


class Recommender:
    def __init__(self, source, alpha=0.75):
        self.alpha = alpha
        self.listings = load_listings(source)
        self.listings["family"] = build_families(self.listings)
        # Representative listing per family (the most rated one); row i = family i.
        self.items = (self.listings.drop_duplicates("family")
                      .sort_values("family").reset_index(drop=True))
        self.family_of = dict(zip(self.listings["product_id"], self.listings["family"]))

        # Content: product metadata only. Review text is left out so that a held-out
        # user's own review cannot influence the evaluation.
        text = (self.items["product_name"].map(clean_text) + " "
                + self.items["category_text"].map(clean_text) + " "
                + self.items["about_product"].map(clean_text))
        tfidf = TfidfVectorizer(stop_words="english", max_df=0.95).fit_transform(text)
        self.content = (tfidf @ tfidf.T).toarray()

        # user -> set of families they reviewed
        self.histories = {}
        for fam, users in zip(self.listings["family"], self.listings["user_id"]):
            for user in split_ids(users):
                self.histories.setdefault(user, set()).add(int(fam))

        self.popularity = self._weighted_rating()
        self.fit_collaborative(self.histories)

    def _weighted_rating(self):
        """Bayesian average: ratings backed by few votes are pulled to the mean."""
        r = self.items["rating"].fillna(self.items["rating"].mean())
        v = self.items["rating_count"]
        m = v.median()
        return ((v * r + m * r.mean()) / (v + m).replace(0, 1)).to_numpy(dtype=float)

    def fit_collaborative(self, histories):
        """Item-item cosine similarity on the binary user x item matrix."""
        rows, cols = [], []
        for u, fams in enumerate(histories.values()):
            rows += [u] * len(fams)
            cols += list(fams)
        matrix = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                                   shape=(max(len(histories), 1), len(self.items)))
        self.matrix = matrix
        self.user_rows = normalize(matrix, axis=1)
        columns = normalize(matrix, axis=0)
        self.collab = (columns.T @ columns).toarray()
        np.fill_diagonal(self.collab, 0)

    def scores(self, history, method="hybrid", alpha=None):
        """Score every family against a list of family indices."""
        if method == "popularity" or not history:
            return self.popularity.copy()
        history = list(history)
        if method == "user_based":
            # Users who overlap with this history vote for the items they reviewed.
            mine = np.zeros(len(self.items))
            mine[history] = 1 / np.sqrt(len(history))
            votes = self.matrix.T @ (self.user_rows @ mine)
            return votes / (votes.max() or 1)
        content = self.content[history].sum(axis=0)
        collab = self.collab[history].sum(axis=0)
        content = content / (content.max() or 1)
        collab = collab / (collab.max() or 1)
        if method == "content":
            return content
        if method == "collaborative":
            return collab
        a = self.alpha if alpha is None else alpha
        return a * content + (1 - a) * collab

    def _rank(self, history, method, k, alpha=None):
        s = self.scores(history, method, alpha)
        s[list(history)] = -np.inf
        order = np.lexsort((-self.popularity, -s))  # ties go to the better rated item
        if method in ("collaborative", "user_based") and history:
            order = order[s[order] > 0]  # no signal means no recommendation
        return [int(i) for i in order if np.isfinite(s[i])][:k]

    def _table(self, indices, history, reason_method):
        out = self.items.iloc[indices][["product_id", "product_name", "rating"]].copy()
        reasons = []
        for i in indices:
            if reason_method == "popularity" or not history:
                reasons.append("Highly rated overall")
            elif reason_method == "user_based":
                reasons.append("Reviewed by people with similar reviews")
            elif max(self.collab[h, i] for h in history) > 0:
                reasons.append("Reviewed by people who reviewed your item(s)")
            elif max(self.content[h, i] for h in history) > 0:
                reasons.append("Similar product description")
            else:
                reasons.append("Highly rated overall")
        out["reason"] = reasons
        return out.reset_index(drop=True)

    def similar_products(self, product_id, k=10, method="hybrid"):
        if product_id not in self.family_of:
            raise KeyError(f"Unknown product_id: {product_id}")
        history = [self.family_of[product_id]]
        return self._table(self._rank(history, method, k), history, method)

    def recommend_for_user(self, user_id=None, k=10, method="hybrid"):
        """Unknown or new users get the popularity ranking (cold start)."""
        history = sorted(self.histories.get(user_id, ()))
        return self._table(self._rank(history, method, k), history, method)

    def _text_match(self, text):
        """TF-IDF similarity of free text to every item."""
        corpus = [clean_text(f"{n} {c} {a}") for n, c, a in zip(
            self.items["product_name"], self.items["category_text"], self.items["about_product"])]
        vec = TfidfVectorizer(stop_words="english", max_df=0.95)
        matrix = vec.fit_transform(corpus)
        return (matrix @ vec.transform([clean_text(text)]).T).toarray().ravel()

    def recommend_for_text(self, description, k=10):
        """Cold start for a new product that has a description but no reviews."""
        sim = self._text_match(description)
        order = [int(i) for i in np.lexsort((-self.popularity, -sim))[:k]]
        out = self.items.iloc[order][["product_id", "product_name", "rating"]].copy()
        return out.reset_index(drop=True)

    def search(self, query, user_id=None, k=10, boost=0.3):
        """Personalized search: matches for the query, reordered toward the user's history.

        Only items that match the query are returned. Unknown users get plain search.
        """
        match = self._text_match(query)
        score = match / (match.max() or 1)
        history = sorted(self.histories.get(user_id, ()))
        if history:
            taste = self.content[history].sum(axis=0)
            score = score + boost * taste / (taste.max() or 1)
        order = [int(i) for i in np.lexsort((-self.popularity, -score)) if match[i] > 0][:k]
        out = self.items.iloc[order][["product_id", "product_name", "rating"]].copy()
        return out.reset_index(drop=True)


def evaluate(rec, k=10, seed=42):
    """Leave-one-out on users with 2+ product families.

    All held-out interactions are removed before the collaborative model is fitted.
    Half of the users select alpha (validation); the other half report results (test).
    Returns (results DataFrame or None, info dict).
    """
    rng = np.random.default_rng(seed)
    users = sorted(u for u, h in rec.histories.items() if len(h) >= 2)
    info = {"all_users": len(rec.histories), "eligible_users": len(users), "k": k}
    if len(users) < 2:
        return None, info
    users = [users[i] for i in rng.permutation(len(users))]

    train = dict(rec.histories)
    held = {}
    for u in users:
        fams = sorted(train[u])
        held[u] = fams[rng.integers(len(fams))]
        train[u] = set(fams) - {held[u]}
    validation, test = users[: len(users) // 2], users[len(users) // 2:]

    def measure(group, method, alpha=None):
        rows = []
        for u in group:
            ranked = rec._rank(sorted(train[u]), method, k, alpha)
            rank = ranked.index(held[u]) + 1 if held[u] in ranked else None
            hit = 0.0 if rank is None else 1.0
            rows.append((hit / k, hit, 0.0 if rank is None else 1 / np.log2(rank + 1),
                         0.0 if rank is None else 1 / rank))
        return dict(zip([f"Precision@{k}", f"Recall@{k}", f"NDCG@{k}", f"MAP@{k}"],
                        np.mean(rows, axis=0)))

    try:
        rec.fit_collaborative(train)
        rec.alpha = max(ALPHAS, key=lambda a: measure(validation, "hybrid", a)[f"NDCG@{k}"])
        results = pd.DataFrame({m: measure(test, m) for m in
                                ["popularity", "content", "collaborative", "user_based", "hybrid"]}).T
    finally:
        rec.fit_collaborative(rec.histories)  # restore the full model
    info.update(validation_users=len(validation), test_users=len(test), alpha=rec.alpha)
    return results, info
