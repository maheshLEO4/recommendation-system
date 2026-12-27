"""Checks on a small made-up dataset. Run: python test_recommender.py"""
import pandas as pd

from recommender import Recommender, evaluate, load_listings


def toy():
    def row(pid, name, cat, users, reviews, rating="4.0", count="1,000"):
        return dict(product_id=pid, product_name=name, category=cat, about_product=name,
                    user_id=users, review_id=reviews, rating=rating, rating_count=count)
    rows = [
        row("A", "braided usb cable", "Computers|Cables", "u1,u2,u3", "r1,r2,r3"),
        row("A2", "braided usb cable red", "Computers|Cables", "u1,u2,u3", "r1,r2,r3", count="900"),
        row("B", "wireless keyboard", "Computers|Input", "u1,u4", "r4,r5"),
        row("C", "wireless mouse", "Computers|Input", "u2,u4", "r6,r7", rating="|"),
        row("D", "electric kettle", "Home&Kitchen|Kettles", "u3,u5", "r8,r9"),
        row("E", "steel kettle", "Home&Kitchen|Kettles", "u5,u6", "r10,r11"),
    ]
    rows.append(dict(rows[2], user_id="u7", review_id="r12"))  # duplicate product_id
    return pd.DataFrame(rows)


listings = load_listings(toy())
assert list(listings.index) == list(range(len(listings)))
assert listings["product_id"].is_unique
assert "u7" in listings.set_index("product_id").loc["B", "user_id"]
assert set(listings["main_category"]) == {"Computers", "Home&Kitchen"}

rec = Recommender(toy())
assert rec.family_of["A"] == rec.family_of["A2"]
similar = rec.similar_products("A", k=3)
assert not {"A", "A2"} & set(similar["product_id"])
assert len(rec.recommend_for_user("nobody", k=3)) == 3
assert rec.recommend_for_text("kettle", k=2)["product_id"].isin(["D", "E"]).all()
assert not set(rec.recommend_for_user("u5")["product_id"]) & {"D", "E"}

before = rec.collab.copy()
results, info = evaluate(rec, k=2)
assert (before == rec.collab).all(), "evaluate must restore the full model"
assert info["test_users"] + info["validation_users"] == info["eligible_users"]
assert results is not None and ((results >= 0) & (results <= 1)).all().all()
plain = rec.search("wireless", k=5)
assert set(plain["product_id"]) == {"B", "C"}
assert set(rec.search("wireless", "u1", k=5)["product_id"]) == {"B", "C"}
assert rec.search("zzzz", "u1").empty
neighbours = rec.similar_products("A", k=5, method="user_based")
assert not {"A", "A2", "E"} & set(neighbours["product_id"]) and len(neighbours) == 3
print("All checks passed")
