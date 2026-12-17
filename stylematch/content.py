import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

import config
from stylematch.data import Catalog

ATTRIBUTES = {"type": "product_type_name", "group": "product_group_name", "colour": "colour_group_name",
              "master": "perceived_colour_master_name", "graphic": "graphical_appearance_name",
              "dept": "index_group_name", "section": "section_name", "garment": "garment_group_name"}

DEPARTMENTS = ["Ladieswear", "Menswear", "Divided", "Sport", "Baby/Children"]
STYLES = {"Casual": [("garment", "Jersey Basic"), ("garment", "Jersey Fancy"), ("garment", "Trousers Denim"),
                     ("type", "T-shirt"), ("type", "Hoodie")],
          "Office": [("type", "Blazer"), ("type", "Shirt"), ("garment", "Shirts"), ("garment", "Dressed"),
                     ("section", "Men Suits & Tailoring"), ("section", "Womens Tailoring")],
          "Sport": [("dept", "Sport"), ("section", "Ladies H&M Sport"), ("section", "Men H&M Sport"),
                    ("type", "Leggings/Tights")],
          "Elegant": [("type", "Dress"), ("type", "Blazer"), ("garment", "Dressed"), ("garment", "Dresses Ladies"),
                      ("graphic", "Lace")]}
COLOURS = ["Black", "White", "Grey", "Beige", "Blue", "Dark Blue", "Red", "Pink", "Green", "Brown", "Yellow"]


def token(prefix: str, value: str) -> str:
    return prefix + "_" + re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def questionnaire_text(q: dict) -> str:
    parts = [token("dept", q["dept"])] if q.get("dept") else []
    parts += [token(p, v) for s in q.get("styles", []) for p, v in STYLES[s]]
    parts += [token(p, c) for c in q.get("colours", []) for p in ("colour", "master")]
    parts += [token("group", g) for g in q.get("groups", [])]
    return " ".join(parts)


class ContentModel:
    def __init__(self, catalog: Catalog):
        self.catalog = catalog
        self.label = {}
        docs = []
        for _, row in catalog.articles.iterrows():
            toks = []
            for prefix, col in ATTRIBUTES.items():
                if row[col] != "other":
                    t = token(prefix, row[col])
                    self.label[t] = row[col]
                    toks += [t, t]
            docs.append(" ".join(toks) + " " + row["detail_desc"].lower())
        self.vectorizer = TfidfVectorizer(token_pattern=r"[a-z][a-z0-9_\-]+", stop_words="english",
                                          sublinear_tf=True)
        self.X = self.vectorizer.fit_transform(docs)
        self.vocab = self.vectorizer.get_feature_names_out()
        self.is_attr = np.array([v in self.label for v in self.vocab])

    def profile(self, history, questionnaire: dict):
        vec = None
        if history:
            w = np.array([config.INTERACTION_WEIGHTS[k] for _, k in history])
            rows = [self.catalog.index[a] for a, _ in history]
            vec = sparse.csr_matrix(w[None, :] / w.sum()) @ self.X[rows]
        text = questionnaire_text(questionnaire) if questionnaire else ""
        if text:
            q = self.vectorizer.transform([text]) * (0.5 if history else 1.0)
            vec = q if vec is None else vec + q
        return None if vec is None else normalize(vec)

    def scores(self, history, questionnaire: dict):
        prof = self.profile(history, questionnaire)
        if prof is None:
            return np.zeros(self.catalog.n), None
        s = (self.X @ prof.T).toarray().ravel()

        def explain(j: int) -> str:
            shared = prof.multiply(self.X[j]).toarray().ravel() * self.is_attr
            labels = [self.label[self.vocab[t]] for t in np.argsort(-shared)[:6] if shared[t] > 0]
            return "Seamana cu ce iti place: " + ", ".join(list(dict.fromkeys(labels))[:2])

        return s, explain

    def top_terms(self, history, questionnaire: dict, n: int = 8) -> dict[str, float]:
        prof = self.profile(history, questionnaire)
        if prof is None:
            return {}
        v = prof.toarray().ravel() * self.is_attr
        return {self.label[self.vocab[t]]: float(v[t]) for t in np.argsort(-v)[:n] if v[t] > 0}

    def similar(self, aid: str, n: int = 6) -> list[str]:
        i = self.catalog.index[aid]
        s = (self.X @ self.X[i].T).toarray().ravel()
        s[i] = -1
        return [self.catalog.ids[j] for j in np.argsort(-s)[:n]]
