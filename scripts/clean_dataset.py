import argparse
import io
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

SEED = 42
N_ARTICLES = 1500
N_NEW = 100
MIN_PER_STRATUM = 15
MIN_WINDOW_SALES = 10
MAX_PER_PRODUCT_CODE = 2
WINDOW_WEEKS = 12
N_CUSTOMERS = 4000
MIN_CUSTOMER_PURCHASES = 5
N_LOYAL = 200
N_SPARSE = 30
TEST_DAYS = 7

APPAREL_GROUPS = [
    "Garment Upper body", "Garment Lower body", "Garment Full body", "Shoes",
    "Accessories", "Underwear", "Swimwear", "Socks & Tights", "Nightwear", "Bags",
]
ARTICLE_COLS = [
    "article_id", "product_code", "prod_name", "product_type_name", "product_group_name",
    "graphical_appearance_name", "colour_group_name", "perceived_colour_value_name",
    "perceived_colour_master_name", "department_name", "index_name", "index_group_name",
    "section_name", "garment_group_name", "detail_desc",
]
CATEGORY_COLS = [c for c in ARTICLE_COLS if c.endswith("_name") and c != "prod_name"]


def load_articles() -> pd.DataFrame:
    df = pd.read_csv(config.RAW_DIR / "articles.csv", dtype={"article_id": str, "product_code": str})
    df["article_id"] = df["article_id"].str.zfill(10)
    df = df.drop_duplicates("article_id")[ARTICLE_COLS].copy()
    for col in CATEGORY_COLS + ["prod_name"]:
        df[col] = df[col].fillna("other").astype(str).str.strip()
        df.loc[df[col].str.lower().isin(["unknown", "undefined", "", "nan"]), col] = "other"
    df["detail_desc"] = df["detail_desc"].fillna("").astype(str).str.strip()
    for col in ["prod_name", "detail_desc"] + CATEGORY_COLS:
        df[col] = df[col].str.normalize("NFD").str.replace(r"[\u0300-\u036f]", "", regex=True)
    return df


def load_transactions(start: pd.Timestamp):
    window, price_sum, price_cnt = [], [], []
    reader = pd.read_csv(config.RAW_DIR / "transactions_train.csv", chunksize=2_000_000,
                         dtype={"customer_id": str, "article_id": str, "price": float, "sales_channel_id": "int8"})
    for chunk in reader:
        chunk["article_id"] = chunk["article_id"].str.zfill(10)
        price_sum.append(chunk.groupby("article_id")["price"].sum())
        price_cnt.append(chunk.groupby("article_id")["price"].count())
        chunk["t_dat"] = pd.to_datetime(chunk["t_dat"])
        window.append(chunk[chunk["t_dat"] >= start])
    prices = pd.concat(price_sum).groupby(level=0).sum() / pd.concat(price_cnt).groupby(level=0).sum()
    return pd.concat(window, ignore_index=True), prices


def stratum_quotas(sizes: pd.Series, total: int) -> pd.Series:
    weights = np.sqrt(sizes)
    quotas = np.floor(total * weights / weights.sum()).astype(int)
    quotas = np.minimum(np.maximum(quotas, MIN_PER_STRATUM), sizes)
    order = weights.sort_values(ascending=False).index
    changed = True
    while quotas.sum() != total and changed:
        changed = False
        for key in order:
            diff = total - quotas.sum()
            if diff > 0 and quotas[key] < sizes[key]:
                quotas[key] += 1
                changed = True
            elif diff < 0 and quotas[key] > min(MIN_PER_STRATUM, sizes[key]):
                quotas[key] -= 1
                changed = True
    return quotas


def diverse_pick(pool: pd.DataFrame, n: int) -> list[str]:
    full_pool = pool
    pool = pool[pool.groupby("product_code").cumcount() < MAX_PER_PRODUCT_CODE]
    type_order = pool.groupby("product_type_name")["sales"].sum().sort_values(ascending=False).index
    queues = []
    for t in type_order:
        g = pool[pool["product_type_name"] == t].copy()
        g["colour_rank"] = g.groupby("colour_group_name").cumcount()
        g = g.sort_values(["colour_rank", "sales"], ascending=[True, False])
        queues.append(deque(g["article_id"]))
    picked = []
    while len(picked) < n and any(queues):
        for q in queues:
            if q and len(picked) < n:
                picked.append(q.popleft())
    if len(picked) < n:
        picked += [a for a in full_pool["article_id"] if a not in set(picked)][: n - len(picked)]
    return picked


def select_articles(articles: pd.DataFrame, sales: pd.Series):
    apparel = articles[articles["product_group_name"].isin(APPAREL_GROUPS)
                       & (articles["index_group_name"] != "other")].copy()
    apparel["sales"] = apparel["article_id"].map(sales).fillna(0).astype(int)

    sold = apparel[apparel["sales"] >= MIN_WINDOW_SALES].sort_values("sales", ascending=False)
    quotas = stratum_quotas(sold.groupby(["index_group_name", "product_group_name"]).size(), N_ARTICLES - N_NEW)
    picks = {}
    for (ig, pg), q in quotas.items():
        stratum = sold[(sold["index_group_name"] == ig) & (sold["product_group_name"] == pg)]
        picks[(ig, pg)] = diverse_pick(stratum, int(q))

    chosen = [a for p in picks.values() for a in p]
    no_desc = sold[(sold["detail_desc"] == "") & ~sold["article_id"].isin(chosen)]
    missing = max(0, 3 - int(sold.set_index("article_id").loc[chosen, "detail_desc"].eq("").sum()))
    for _, row in no_desc.head(missing).iterrows():
        key = (row["index_group_name"], row["product_group_name"])
        if len(picks[key]) > MIN_PER_STRATUM:
            picks[key][-1] = row["article_id"]
        else:
            picks[key].append(row["article_id"])
    chosen = list(dict.fromkeys(a for p in picks.values() for a in p))
    if len(chosen) < N_ARTICLES - N_NEW:
        extra = sold.loc[~sold["article_id"].isin(set(chosen)), "article_id"]
        chosen += extra.head(N_ARTICLES - N_NEW - len(chosen)).tolist()

    chosen_types = set(sold.set_index("article_id").loc[chosen, "product_type_name"])
    new_pool = apparel[(apparel["sales"] == 0) & (apparel["detail_desc"] != "")
                       & apparel["product_type_name"].isin(chosen_types)].sample(frac=1.0, random_state=SEED)
    per_group = deque(new_pool.groupby("product_group_name")["article_id"].apply(deque).tolist())
    new_ids = []
    while len(new_ids) < N_NEW and per_group:
        q = per_group.popleft()
        if q:
            new_ids.append(q.popleft())
            per_group.append(q)
    return chosen, new_ids


def age_bucket(age) -> str:
    if pd.isna(age):
        return "unknown"
    for hi, label in [(24, "16-24"), (34, "25-34"), (44, "35-44"), (54, "45-54")]:
        if age <= hi:
            return label
    return "55+"


def select_customers(tx: pd.DataFrame, rng: np.random.Generator) -> list[str]:
    counts = tx.groupby("customer_id").size()
    eligible = counts[counts >= MIN_CUSTOMER_PURCHASES]
    loyal = eligible.sort_values(ascending=False).head(N_LOYAL).index.tolist()
    rest = eligible.drop(loyal).index.to_numpy()
    sampled = rng.choice(rest, size=min(len(rest), N_CUSTOMERS - N_SPARSE - len(loyal)), replace=False).tolist()
    sparse_pool = counts[counts <= 2].index.to_numpy()
    sparse = rng.choice(sparse_pool, size=min(N_SPARSE, len(sparse_pool)), replace=False).tolist()
    return loyal + sampled + sparse


def download_images(article_ids: list[str]):
    from kaggle.api.kaggle_api_extended import KaggleApi
    from PIL import Image

    api = KaggleApi()
    api.authenticate()
    tmp = config.RAW_DIR / "images"
    config.IMG_DIR.mkdir(parents=True, exist_ok=True)
    for aid in article_ids:
        out = config.IMG_DIR / f"{aid}.jpg"
        remote = f"images/{aid[:3]}/{aid}.jpg"
        if out.exists():
            continue
        try:
            api.competition_download_file("h-and-m-personalized-fashion-recommendations", remote,
                                          path=str(tmp), quiet=True)
        except Exception:
            continue
        raw = next((p for p in [tmp / remote, tmp / f"{aid}.jpg"] if p.exists()), None)
        if raw:
            img = Image.open(io.BytesIO(raw.read_bytes())).convert("RGB")
            img.thumbnail((256, 384))
            img.save(out, "JPEG", quality=82, optimize=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", action="store_true")
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    articles = load_articles()
    start = pd.Timestamp("2020-09-22") - pd.Timedelta(weeks=WINDOW_WEEKS) + pd.Timedelta(days=1)
    tx, prices = load_transactions(start)

    sold_ids, new_ids = select_articles(articles, tx.groupby("article_id").size())

    tx = tx[tx["article_id"].isin(set(sold_ids)) & (tx["price"] > 0)].drop_duplicates()
    cust_ids = select_customers(tx, rng)
    tx = tx[tx["customer_id"].isin(set(cust_ids))].copy()
    test_start = tx["t_dat"].max() - pd.Timedelta(days=TEST_DAYS - 1)
    tx["split"] = np.where(tx["t_dat"] >= test_start, "test", "train")
    tx = tx.sort_values(["t_dat", "customer_id"])[["t_dat", "customer_id", "article_id", "price", "sales_channel_id", "split"]]

    arts = articles[articles["article_id"].isin(set(sold_ids) | set(new_ids))].copy()
    arts["is_new"] = arts["article_id"].isin(set(new_ids)).astype(int)
    arts["price_mean"] = arts["article_id"].map(prices)
    type_median = arts.groupby("product_type_name")["price_mean"].transform("median")
    arts["price_mean"] = arts["price_mean"].fillna(type_median).fillna(arts["price_mean"].median()).round(5)
    arts["price_tier"] = pd.qcut(arts["price_mean"].rank(method="first"), 3, labels=["low", "mid", "high"]).astype(str)
    arts["pop_count"] = arts["article_id"].map(tx.groupby("article_id").size()).fillna(0).astype(int)
    arts = arts.sort_values(["index_group_name", "product_group_name", "product_type_name", "article_id"])

    custs = pd.read_csv(config.RAW_DIR / "customers.csv", dtype={"customer_id": str})
    custs = custs[custs["customer_id"].isin(set(cust_ids))].copy()
    custs["club_member_status"] = custs["club_member_status"].fillna("NONE")
    custs["fashion_news_frequency"] = custs["fashion_news_frequency"].fillna("NONE").replace({"None": "NONE"})
    custs["age_bucket"] = custs["age"].apply(age_bucket)
    custs = custs[["customer_id", "age", "age_bucket", "club_member_status", "fashion_news_frequency"]]

    config.DATA_DIR.mkdir(exist_ok=True)
    arts.to_csv(config.DATA_DIR / "articles.csv", index=False)
    custs.to_csv(config.DATA_DIR / "customers.csv", index=False)
    tx.assign(t_dat=tx["t_dat"].dt.date).to_csv(config.DATA_DIR / "transactions.csv", index=False)
    print(f"{len(arts)} articles, {len(custs)} customers, {len(tx)} transactions -> {config.DATA_DIR}")

    if args.images:
        download_images(arts["article_id"].tolist())


if __name__ == "__main__":
    main()
