"""Build the recommender and save it to recommender.pkl. Run: python export_model.py"""
import pickle

from recommender import Recommender

with open("recommender.pkl", "wb") as f:
    pickle.dump(Recommender("amazon.csv"), f)
print("Saved recommender.pkl")
