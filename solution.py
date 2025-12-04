import pandas as pd
import numpy as np

train = pd.read_csv("data/raw/train.csv")
test = pd.read_csv("data/raw/test.csv")
users = pd.read_csv("data/raw/users.csv")
books = pd.read_csv("data/raw/books.csv")

train = train[train["has_read"] == 1]

global_mean = train["rating"].mean()
user_mean = train.groupby("user_id")["rating"].mean().to_dict()
book_mean = train.groupby("book_id")["rating"].mean().to_dict()

def predict_rating(user_id, book_id):
    u_mean = user_mean.get(user_id, global_mean)
    b_mean = book_mean.get(book_id, global_mean)
    return 0.6 * u_mean + 0.3 * b_mean + 0.1 * global_mean

test["rating_predict"] = test.apply(
    lambda row: predict_rating(row["user_id"], row["book_id"]), axis=1
)

test["rating_predict"] = np.clip(test["rating_predict"], 0, 10)

test[["user_id", "book_id", "rating_predict"]].to_csv("submission.csv", index=False)