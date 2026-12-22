"""Learn the tone of words from the returns that followed them, instead of a dictionary."""

from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline

# Letters only: cashtags are removed first, so the model cannot simply learn tickers
TOKEN = r"(?u)\b[a-z]{3,}\b"


def fit(texts: pd.Series, target: pd.Series) -> Pipeline:
    """Ridge regression on word frequencies. Settings are fixed, none was tuned."""
    model = make_pipeline(
        TfidfVectorizer(token_pattern=TOKEN, stop_words="english", min_df=20, sublinear_tf=True),
        Ridge(alpha=10.0),
    )
    return model.fit(texts, target)


def documents(tweets: pd.DataFrame) -> pd.Series:
    """All the text about one stock for one session, joined. Needs ticker, session, text."""
    text = tweets["text"].str.replace(r"\$[A-Za-z][A-Za-z.\-]*", " ", regex=True)
    return text.groupby([tweets["session"], tweets["ticker"]]).agg(" ".join)


def strongest_words(model: Pipeline, count: int = 12) -> dict[str, list[str]]:
    words = model[0].get_feature_names_out()
    order = model[-1].coef_.argsort()
    return {"negative": list(words[order[:count]]), "positive": list(words[order[::-1][:count]])}
