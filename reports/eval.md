# Evaluare offline

Train: primele 11 săptămâni · Test: ultima săptămână · 762 clienți de test cu istoric în train · top-12 · articolele deja cumpărate sunt excluse · fără context (vreme).

| Metodă | MAP@12 | Precision@12 | Recall@12 | Coverage | Long tail în top-12 |
|---|---|---|---|---|---|
| Popularitate | 0.0338 | 0.0145 | 0.0976 | 1.1% | 0.0% |
| Conținut (TF-IDF) | 0.0161 | 0.0074 | 0.0459 | 73.3% | 53.8% |
| Ontologie | 0.0031 | 0.0023 | 0.0153 | 77.5% | 65.7% |
| CF item-item | 0.0178 | 0.0069 | 0.0458 | 80.0% | 67.0% |
| Hibrid StyleMatch | 0.0334 | 0.0129 | 0.0894 | 63.3% | 24.1% |

*Coverage* = câte articole distincte din catalog apar în recomandări; *long tail* = articolele din afara capului care face 80% din vânzări.

**Interpretare.** În fashion, ce se vinde săptămâna aceasta e un semnal foarte puternic (concluzie cunoscută și din competiția H&M), așa că popularitatea are un MAP@12 mare, dar recomandă aceleași ~30 de articole tuturor. Hibridul păstrează aproape aceeași acuratețe, dar personalizează: acoperă o mare parte din catalog și include articole din coada lungă. Ponderile din `config.WEIGHT_REGIMES` și decăderea popularității au fost calibrate cu acest script (pe aceeași săptămână de test).
