import argparse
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
KAGGLE_COMPETITION = "h-and-m-personalized-fashion-recommendations"


def load_articles() -> pd.DataFrame:
    df = pd.read_csv(config.RAW_DIR / "articles.csv", dtype={"article_id": str, "product_code": str})
    df["article_id"] = df["article_id"].str.zfill(10)
    df = df.drop_duplicates("article_id")[ARTICLE_COLS].copy()
    for col in CATEGORY_COLS + ["prod_name"]:
        df[col] = df[col].fillna("other").astype(str).str.strip()
        df.loc[df[col].str.lower().isin(["unknown", "undefined", "", "nan"]), col] = "other"
    df["detail_desc"] = df["detail_desc"].fillna("").astype(str).str.strip()
    return df


def scan_transactions(start: pd.Timestamp):
    window, price_sum, price_cnt = [], {}, {}
    reader = pd.read_csv(
        config.RAW_DIR / "transactions_train.csv",
        dtype={"customer_id": str, "article_id": str, "price": float, "sales_channel_id": "int8"},
        chunksize=2_000_000,
    )
    for i, chunk in enumerate(reader):
        chunk["article_id"] = chunk["article_id"].str.zfill(10)
        agg = chunk.groupby("article_id")["price"].agg(["sum", "count"])
        for aid, s, c in zip(agg.index, agg["sum"], agg["count"]):
            price_sum[aid] = price_sum.get(aid, 0.0) + s
            price_cnt[aid] = price_cnt.get(aid, 0) + c
        chunk["t_dat"] = pd.to_datetime(chunk["t_dat"])
        window.append(chunk[chunk["t_dat"] >= start])
        print(f"  chunk {i + 1}: {len(chunk):,} rows scanned", flush=True)
    tx = pd.concat(window, ignore_index=True)
    prices = pd.Series({a: price_sum[a] / price_cnt[a] for a in price_sum}, name="price_mean")
    return tx, prices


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
        extra = [a for a in full_pool["article_id"] if a not in set(picked)]
        picked += extra[: n - len(picked)]
    return picked


def select_articles(articles: pd.DataFrame, sales: pd.Series, rng: np.random.Generator):
    apparel = articles[articles["product_group_name"].isin(APPAREL_GROUPS)].copy()
    apparel = apparel[apparel["index_group_name"] != "other"]
    apparel["sales"] = apparel["article_id"].map(sales).fillna(0).astype(int)

    sold = apparel[apparel["sales"] >= MIN_WINDOW_SALES].sort_values("sales", ascending=False)
    sizes = sold.groupby(["index_group_name", "product_group_name"]).size()
    quotas = stratum_quotas(sizes, N_ARTICLES - N_NEW)
    picks = {}
    for (ig, pg), q in quotas.items():
        stratum = sold[(sold["index_group_name"] == ig) & (sold["product_group_name"] == pg)]
        picks[(ig, pg)] = diverse_pick(stratum, int(q))

    desc = articles.set_index("article_id")["detail_desc"]
    chosen_all = [a for p in picks.values() for a in p]
    missing = 3 - int((desc.loc[chosen_all] == "").sum())
    if missing > 0:
        no_desc = sold[(sold["detail_desc"] == "") & ~sold["article_id"].isin(chosen_all)]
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

    chosen_types = set(articles.set_index("article_id").loc[chosen, "product_type_name"])
    new_pool = apparel[(apparel["sales"] == 0) & (apparel["detail_desc"] != "")
                       & apparel["product_type_name"].isin(chosen_types)]
    new_pool = new_pool.sample(frac=1.0, random_state=SEED)
    per_group = deque(new_pool.groupby("product_group_name")["article_id"].apply(deque).tolist())
    new_ids = []
    while len(new_ids) < N_NEW and per_group:
        q = per_group.popleft()
        if q:
            new_ids.append(q.popleft())
            per_group.append(q)
    return list(dict.fromkeys(chosen)), new_ids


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
    n_rest = min(len(rest), N_CUSTOMERS - N_SPARSE - len(loyal))
    sampled = rng.choice(rest, size=n_rest, replace=False).tolist()
    sparse_pool = counts[counts <= 2].index.to_numpy()
    sparse = rng.choice(sparse_pool, size=min(N_SPARSE, len(sparse_pool)), replace=False).tolist()
    return loyal + sampled + sparse


def md_table(df: pd.DataFrame) -> str:
    header = "| " + " | ".join([df.index.name or ""] + [str(c) for c in df.columns]) + " |"
    sep = "|" + "---|" * (len(df.columns) + 1)
    rows = ["| " + " | ".join([str(i)] + [str(v) for v in r]) + " |" for i, r in zip(df.index, df.values)]
    return "\n".join([header, sep] + rows)


def write_report(arts: pd.DataFrame, custs: pd.DataFrame, tx: pd.DataFrame, path: Path):
    n_u, n_i = tx["customer_id"].nunique(), arts.shape[0]
    pairs = tx[["customer_id", "article_id"]].drop_duplicates().shape[0]
    sparsity = 1 - pairs / (n_u * n_i)
    pop = arts.sort_values("pop_count", ascending=False)["pop_count"]
    cum = pop.cumsum() / pop.sum()
    head_n = int((cum <= 0.8).sum()) + 1
    single_buyer = tx.groupby("article_id")["customer_id"].nunique()
    per_cust = tx.groupby("customer_id").size()

    lines = [
        "# Raport de curățare – subset H&M pentru StyleMatch", "",
        "Generat de `scripts/clean_dataset.py` (seed=42) din "
        f"[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/{KAGGLE_COMPETITION}).", "",
        "## Dimensiuni", "",
        "| Element | Valoare |", "|---|---|",
        f"| Articole | {n_i} (din care noi, fără tranzacții: {int(arts['is_new'].sum())}) |",
        f"| Clienți | {len(custs)} |",
        f"| Tranzacții | {len(tx)} (train: {(tx['split'] == 'train').sum()}, test: {(tx['split'] == 'test').sum()}) |",
        f"| Interval | {tx['t_dat'].min().date()} → {tx['t_dat'].max().date()} (test: ultimele {TEST_DAYS} zile) |",
        f"| Sparsity matrice user×item | {sparsity:.4%} |",
        f"| Long tail | {head_n} articole ({head_n / n_i:.1%}) aduc 80% din vânzări |", "",
        "## Acoperire pe straturi (departament × grupă de produs)", "",
        md_table(arts.pivot_table(index="product_group_name", columns="index_group_name",
                                  values="article_id", aggfunc="count", fill_value=0)), "",
        f"Tipuri de produs distincte: **{arts['product_type_name'].nunique()}**, "
        f"culori distincte: **{arts['colour_group_name'].nunique()}**, "
        f"secțiuni distincte: **{arts['section_name'].nunique()}**.", "",
        "## Pași de curățare", "",
        "- `article_id` completat cu zerouri până la 10 caractere; duplicatele eliminate.",
        "- Valorile `Unknown`/`undefined`/lipsă din categorii au devenit `other`; `detail_desc` lipsă → șir gol.",
        "- Păstrate doar grupele de îmbrăcăminte (fără cosmetice, mobilă, papetărie etc.).",
        f"- Tranzacții: ultimele {WINDOW_WEEKS} săptămâni, duplicate exacte eliminate, prețuri ≤ 0 eliminate.",
        f"- Clienți: ≥{MIN_CUSTOMER_PURCHASES} achiziții în subset (top {N_LOYAL} cei mai fideli + eșantion aleator), "
        f"plus {N_SPARSE} clienți cu 1–2 achiziții păstrați intenționat drept caz particular.",
        "- Vârstă lipsă → `age_bucket = unknown`; `club_member_status`/`fashion_news_frequency` lipsă → `NONE`.",
        "- `price_tier` = tertilele prețului mediu (prețurile H&M sunt normalizate, nu în lei).", "",
        "## Cazuri particulare", "",
        f"- Articole fără descriere: {', '.join(arts.loc[arts['detail_desc'] == '', 'article_id'].head(5)) or '—'}",
        f"- Articole cumpărate de un singur client: {int((single_buyer == 1).sum())} "
        f"(ex. {', '.join(single_buyer[single_buyer == 1].index[:3])})",
        f"- Clienți cu o singură achiziție în train: {int((tx[tx['split'] == 'train'].groupby('customer_id').size() == 1).sum())}",
        f"- Clienți fără vârstă: {int((custs['age_bucket'] == 'unknown').sum())}",
        f"- Cel mai fidel client: `{per_cust.idxmax()}` ({per_cust.max()} achiziții)",
        f"- Articole fără nicio tranzacție (noi + long tail extrem): {int((arts['pop_count'] == 0).sum())}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_thumbnail(data: bytes, out: Path):
    import io

    from PIL import Image
    img = Image.open(io.BytesIO(data)).convert("RGB")
    img.thumbnail((256, 384))
    img.save(out, "JPEG", quality=82, optimize=True)


def images_from_zip(article_ids: list[str], zip_path: Path):
    import zipfile
    config.IMG_DIR.mkdir(parents=True, exist_ok=True)
    ok = 0
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        for aid in article_ids:
            out = config.IMG_DIR / f"{aid}.jpg"
            member = f"images/{aid[:3]}/{aid}.jpg"
            if out.exists():
                ok += 1
            elif member in names:
                save_thumbnail(zf.read(member), out)
                ok += 1
    print(f"Images: {ok}/{len(article_ids)} available in {config.IMG_DIR} (others have no image in H&M)")


def download_images(article_ids: list[str]):
    import threading
    import time
    import zipfile
    from concurrent.futures import ThreadPoolExecutor

    from kaggle.api.kaggle_api_extended import KaggleApi

    local = threading.local()

    def get_api() -> KaggleApi:
        if not hasattr(local, "api"):
            local.api = KaggleApi()
            local.api.authenticate()
        return local.api

    tmp = config.RAW_DIR / "images"
    tmp.mkdir(parents=True, exist_ok=True)
    config.IMG_DIR.mkdir(parents=True, exist_ok=True)

    def fetch(aid: str) -> bool:
        out = config.IMG_DIR / f"{aid}.jpg"
        if out.exists():
            return True
        remote = f"images/{aid[:3]}/{aid}.jpg"
        for attempt in range(5):
            try:
                get_api().competition_download_file(KAGGLE_COMPETITION, remote, path=str(tmp), quiet=True)
                break
            except Exception as e:
                if "404" in str(e):
                    return False
                time.sleep(2 ** attempt)
        else:
            return False
        candidates = [tmp / remote, tmp / f"{aid}.jpg"]
        for z in [tmp / f"{remote}.zip", tmp / f"{aid}.jpg.zip"]:
            if z.exists():
                with zipfile.ZipFile(z) as zf:
                    candidates[0].parent.mkdir(parents=True, exist_ok=True)
                    candidates[0].write_bytes(zf.read(zf.namelist()[0]))
        raw = next((c for c in candidates if c.exists()), None)
        if raw is None:
            return False
        save_thumbnail(raw.read_bytes(), out)
        return True

    with ThreadPoolExecutor(max_workers=3) as ex:
        ok = list(ex.map(fetch, article_ids))
    print(f"Images: {sum(ok)}/{len(ok)} available in {config.IMG_DIR}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", action="store_true", help="also download and resize article images")
    parser.add_argument("--images-only", action="store_true", help="only (re)download images for data/articles.csv")
    parser.add_argument("--images-zip", type=Path, help="extract images from the full Kaggle archive instead "
                        "(the per-file API returns 404 for part of the images)")
    args = parser.parse_args()

    if args.images_only or args.images_zip:
        ids = pd.read_csv(config.DATA_DIR / "articles.csv", dtype={"article_id": str})["article_id"].tolist()
        images_from_zip(ids, args.images_zip) if args.images_zip else download_images(ids)
        return

    rng = np.random.default_rng(SEED)
    print("Loading articles ...")
    articles = load_articles()
    end = pd.Timestamp("2020-09-22")
    start = end - pd.Timedelta(weeks=WINDOW_WEEKS) + pd.Timedelta(days=1)
    print(f"Scanning transactions (window {start.date()} → {end.date()}) ...")
    tx, prices = scan_transactions(start)
    sales = tx.groupby("article_id").size()

    print("Selecting articles (stratified) ...")
    sold_ids, new_ids = select_articles(articles, sales, rng)
    keep = set(sold_ids) | set(new_ids)

    tx = tx[tx["article_id"].isin(set(sold_ids))]
    tx = tx[tx["price"] > 0].drop_duplicates()
    print("Selecting customers ...")
    cust_ids = select_customers(tx, rng)
    tx = tx[tx["customer_id"].isin(set(cust_ids))].copy()
    test_start = tx["t_dat"].max() - pd.Timedelta(days=TEST_DAYS - 1)
    tx["split"] = np.where(tx["t_dat"] >= test_start, "test", "train")
    tx = tx.sort_values(["t_dat", "customer_id"])[["t_dat", "customer_id", "article_id", "price", "sales_channel_id", "split"]]

    arts = articles[articles["article_id"].isin(keep)].copy()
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
    write_report(arts, custs, tx, config.DATA_DIR / "cleaning_report.md")
    print(f"Done: {len(arts)} articles, {len(custs)} customers, {len(tx)} transactions → {config.DATA_DIR}")

    if args.images:
        download_images(arts["article_id"].tolist())


if __name__ == "__main__":
    main()
