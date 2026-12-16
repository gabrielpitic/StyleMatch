# Raport de curățare – subset H&M pentru StyleMatch

Generat de `scripts/clean_dataset.py` (seed=42) din [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations).

## Dimensiuni

| Element | Valoare |
|---|---|
| Articole | 1500 (din care noi, fără tranzacții: 100) |
| Clienți | 4000 |
| Tranzacții | 28298 (train: 26736, test: 1562) |
| Interval | 2020-07-01 → 2020-09-22 (test: ultimele 7 zile) |
| Sparsity matrice user×item | 99.5748% |
| Long tail | 438 articole (29.2%) aduc 80% din vânzări |

## Acoperire pe straturi (departament × grupă de produs)

| product_group_name | Baby/Children | Divided | Ladieswear | Menswear | Sport |
|---|---|---|---|---|---|
| Accessories | 22 | 32 | 76 | 25 | 15 |
| Bags | 1 | 12 | 1 | 6 | 0 |
| Garment Full body | 34 | 57 | 85 | 1 | 0 |
| Garment Lower body | 42 | 64 | 84 | 45 | 25 |
| Garment Upper body | 53 | 79 | 116 | 66 | 33 |
| Nightwear | 23 | 0 | 25 | 16 | 0 |
| Shoes | 18 | 16 | 49 | 17 | 0 |
| Socks & Tights | 24 | 15 | 28 | 19 | 17 |
| Swimwear | 21 | 15 | 59 | 15 | 15 |
| Underwear | 18 | 15 | 64 | 22 | 15 |

Tipuri de produs distincte: **100**, culori distincte: **47**, secțiuni distincte: **48**.

## Pași de curățare

- `article_id` completat cu zerouri până la 10 caractere; duplicatele eliminate.
- Valorile `Unknown`/`undefined`/lipsă din categorii au devenit `other`; `detail_desc` lipsă → șir gol.
- Păstrate doar grupele de îmbrăcăminte (fără cosmetice, mobilă, papetărie etc.).
- Tranzacții: ultimele 12 săptămâni, duplicate exacte eliminate, prețuri ≤ 0 eliminate.
- Clienți: ≥5 achiziții în subset (top 200 cei mai fideli + eșantion aleator), plus 30 clienți cu 1–2 achiziții păstrați intenționat drept caz particular.
- Vârstă lipsă → `age_bucket = unknown`; `club_member_status`/`fashion_news_frequency` lipsă → `NONE`.
- `price_tier` = tertilele prețului mediu (prețurile H&M sunt normalizate, nu în lei).

## Cazuri particulare

- Articole fără descriere: 0469039019, 0684824006, 0426199002
- Articole cumpărate de un singur client: 172 (ex. 0145872053, 0293433002, 0293433050)
- Clienți cu o singură achiziție în train: 33
- Clienți fără vârstă: 6
- Cel mai fidel client: `2399cf8a4ac08644be5df6bc31de4364bfbcf235f65d0f08539f277a92872310` (33 achiziții)
- Articole fără nicio tranzacție (noi + long tail extrem): 217
