# Phase 3 Comparison Report: Isolated BM25 vs Dense FAISS (`all-MiniLM-L6-v2`)

- **Isolated BM25 Run ID:** `run_20261228_094617_c67ab9` (3,633 NFCorpus docs, 0 synthetic chunks)
- **Dense Run ID:** `run_20261228_095335_967243` (`sentence-transformers/all-MiniLM-L6-v2`, CPU, FAISS `IndexFlatIP`, sliding window)
- **Evaluation Split:** NFCorpus `dev` (324 queries; `test` split locked and untouched)

## 1. Aggregate Metric Comparison

| Metric | BM25 (Isolated) | Dense (`all-MiniLM-L6-v2`) | Delta (Dense - BM25) |
| --- | ---: | ---: | ---: |
| `precision@1` | 0.395062 | 0.429012 | +0.033950 |
| `precision@5` | 0.269753 | 0.3 | +0.030247 |
| `recall@5` | 0.080805 | 0.098568 | +0.017763 |
| `recall@10` | 0.109858 | 0.136716 | +0.026858 |
| `hit_rate@5` | 0.561728 | 0.601852 | +0.040124 |
| `hit_rate@10` | 0.623457 | 0.694444 | +0.070987 |
| `mrr` | 0.473081 | 0.513584 | +0.040503 |
| `mrr@10` | 0.467755 | 0.508038 | +0.040283 |
| `ndcg@5` | 0.293631 | 0.32437 | +0.030739 |
| `ndcg@10` | 0.267263 | 0.301844 | +0.034581 |
| `zero_hit_queries` | 25 | 0 | -25 |
| `failure_count_total` | 142 | 129 | -13 |
| `no_relevant_in_top_10` | 122 | 99 | -23 |
| `ranked_too_low_6_to_10` | 20 | 30 | +10 |
| `mean_latency_ms` | 19.0491 | 65.1653 | +46.116200 |
| `p50_latency_ms` | 7.9254 | 61.0257 | +53.100300 |
| `p95_latency_ms` | 47.7958 | 78.8466 | +31.050800 |
| `queries_per_second` | 42.58 | 12.23 | -30.350000 |
| `mean_query_encoding_ms` | N/A | 15.5536 | — |
| `mean_faiss_search_ms` | N/A | 49.6033 | — |
| `indexing_time_ms` | 797.47 | 374522.84 | +373725.37 |
| `index_disk_mb` | 11.70 | 30.74 | +19.03 |
| `process_rss_mb` | 536.44 | 1012.84 | +476.40 |

## 2. Token Length Check (`all-MiniLM-L6-v2`)
- `max_seq_length`: **256** WordPiece tokens
- Documents exceeding usable limit (254 tokens): **2864 / 3633 (78.83%)**
- Mean / P95 / Max tokens: **355.48 / 556 / 2375**
- Overflow strategy: `sliding_window` (stride `192`) → **7358** indexed vectors (no silent truncation).

## 3. Query-Level Transitions
- Recovered (BM25 fail → Dense top-5 hit): **37**
- Regressed (BM25 top-5 hit → Dense fail): **24**
- Both succeed (top-5): **158** | Both fail (top-5): **105**
- BM25 zero-hit queries recovered to top-5: **6**
- First relevant rank: Dense better **145** | Dense worse **77** | Tied **102**

## 4. Target 7 Queries Side-by-Side

| Query | BM25 1st Rank | Dense 1st Rank | BM25 nDCG@10 | Dense nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| `Dr. David Spence` (`PLAIN-1049`) | None | 1597 | 0.0000 | 0.0000 |
| `Dr. Walter Kempner` (`PLAIN-1065`) | None | 1 | 0.0000 | 0.3260 |
| `dulse` (`PLAIN-1077`) | None | 606 | 0.0000 | 0.0000 |
| `fennel` (`PLAIN-1171`) | None | 598 | 0.0000 | 0.0000 |
| `Prozac` (`PLAIN-1949`) | None | 1 | 0.0000 | 0.6848 |
| `quercitin` (`PLAIN-1971`) | None | 2 | 0.0000 | 0.2758 |
| `endocannabinoids` (`PLAIN-1108`) | None | 1 | 0.0000 | 0.7654 |

### 5a. Dense Succeeds, BM25 Fails (Top 6 swings)
- **`PLAIN-1065` — Dr. Walter Kempner** (BM25 rank `None`, Dense rank `1`, nDCG@10 `0.000` → `0.326`)
  - Expected sample: MED-1097 (g=1): Moses Maimonides: medieval physician and scholar.; MED-1655 (g=1): An archaeologic dig: a rice-fruit diet reverses ECG changes 
  - BM25 #1 (`rel=0`): `MED-1712` **Dietary restriction reduces insulin-like growth factor I levels, which modulates apoptosis, cell proliferation, and tumor progression in p53-defici...** — Dietary restriction reduces insulin-like growth factor I levels, which modulates apoptosis, cell proliferation, and tumor progression in p53-defici... Diet contributes to over one-third of cancer d...
  - Dense #1 (`rel=1`): `MED-1097` **Moses Maimonides: medieval physician and scholar.** — Moses Maimonides: medieval physician and scholar. Moses Maimonides (1135-1204), physician and philosopher, was the greatest Jewish thinker of the Middle Ages. Faced with a life of persecution, exil...
- **`PLAIN-1108` — endocannabinoids** (BM25 rank `None`, Dense rank `1`, nDCG@10 `0.000` → `0.765`)
  - Expected sample: MED-4719 (g=1): Tea catechins' affinity for human cannabinoid receptors.; MED-4720 (g=1): Opiate receptor: demonstration in nervous tissue.
  - BM25 #1 (`rel=0`): `None` **** — 
  - Dense #1 (`rel=1`): `MED-4721` **Cannabinoid receptor localization in brain.** — Cannabinoid receptor localization in brain. [3H]CP 55,940, a radiolabeled synthetic cannabinoid, which is 10-100 times more potent in vivo than delta 9-tetrahydrocannabinol, was used to characteriz...
- **`PLAIN-1235` — galactose** (BM25 rank `None`, Dense rank `1`, nDCG@10 `0.000` → `0.339`)
  - Expected sample: MED-1337 (g=1): Milk intake and risk of hip fracture in men and women: a met; MED-1338 (g=1): Milk intake and risk of mortality and fractures in women and
  - BM25 #1 (`rel=0`): `MED-2355` **Delayed Anaphylaxis to Red Meat in Patients with IgE Specific for Galactose alpha-1,3-Galactose (alpha-gal)** — Delayed Anaphylaxis to Red Meat in Patients with IgE Specific for Galactose alpha-1,3-Galactose (alpha-gal) Anaphylaxis is a severe allergic reaction that can be rapidly progressing and fatal. In i...
  - Dense #1 (`rel=1`): `MED-1341` **Skeletal health in adult patients with classic galactosemia.** — Skeletal health in adult patients with classic galactosemia. SUMMARY: This study evaluated bone health in adults with galactosemia. Associations between bone mineral density (BMD) and nutritional a...
- **`PLAIN-1515` — limonin** (BM25 rank `None`, Dense rank `1`, nDCG@10 `0.000` → `0.303`)
  - Expected sample: MED-4391 (g=1): Lifestyle related causes of cancer and chemoprevention throu; MED-4392 (g=1): Citrus limonoids: analysis, bioactivity, and biomedical pros
  - BM25 #1 (`rel=0`): `None` **** — 
  - Dense #1 (`rel=1`): `MED-4392` **Citrus limonoids: analysis, bioactivity, and biomedical prospects.** — Citrus limonoids: analysis, bioactivity, and biomedical prospects. Limonoids are a prominent group of secondary metabolites in citrus fruit. The bitter character of some compounds in this group has...
- **`PLAIN-1949` — Prozac** (BM25 rank `None`, Dense rank `1`, nDCG@10 `0.000` → `0.685`)
  - Expected sample: MED-1342 (g=1): The Efficacy of Paroxetine and Placebo in Treating Anxiety a; MED-1343 (g=1): Selective publication of antidepressant trials and its influ
  - BM25 #1 (`rel=0`): `None` **** — 
  - Dense #1 (`rel=1`): `MED-1348` **Initial Severity and Antidepressant Benefits: A Meta-Analysis of Data Submitted to the Food and Drug Administration** — Initial Severity and Antidepressant Benefits: A Meta-Analysis of Data Submitted to the Food and Drug Administration Background Meta-analyses of antidepressant medications have reported only modest ...
- **`PLAIN-2091` — sinusitis** (BM25 rank `None`, Dense rank `1`, nDCG@10 `0.000` → `1.000`)
  - Expected sample: MED-4563 (g=1): Nasal saline irrigations for the symptoms of chronic rhinosi; MED-4564 (g=1): Acute rhinosinusitis in adults.
  - BM25 #1 (`rel=0`): `MED-2812` **Molecular mechanisms of curcumin action: gene expression.** — Molecular mechanisms of curcumin action: gene expression. Curcumin derived from the tropical plant Curcuma longa has a long history of use as a dietary agent, food preservative, and in traditional ...
  - Dense #1 (`rel=1`): `MED-4564` **Acute rhinosinusitis in adults.** — Acute rhinosinusitis in adults. Rhinosinusitis is one of the most common conditions for which patients seek medical care. Subtypes of rhinosinusitis include acute, subacute, recurrent acute, and ch...

### 5b. BM25 Succeeds, Dense Fails (Top 6 regressions)
- **`PLAIN-1087` — Easter Island** (BM25 rank `1`, Dense rank `104`, nDCG@10 `0.235` → `0.000`)
  - Expected sample: MED-2513 (g=1): Insights into the beneficial effect of caloric/ dietary rest; MED-2514 (g=1): Why human lifespan is rapidly increasing: solving "longevity
  - BM25 #1 (`rel=1`): `MED-2521` **Rapamycin (AY-22,989), a new antifungal antibiotic. I. Taxonomy of the producing streptomycete and isolation of the active principle.** — Rapamycin (AY-22,989), a new antifungal antibiotic. I. Taxonomy of the producing streptomycete and isolation of the active principle. A streptomycete was isolated from an Easter Island soil sample ...
  - Dense #1 (`rel=0`): `MED-1376` **Sociodemographic and Lifestyle Statistics of Oldest Old People (>80 Years) Living in Ikaria Island: The Ikaria Study** — Sociodemographic and Lifestyle Statistics of Oldest Old People (>80 Years) Living in Ikaria Island: The Ikaria Study Background. There are places around the world where people live longer and they ...
- **`PLAIN-1620` — methylmalonic acid** (BM25 rank `1`, Dense rank `87`, nDCG@10 `0.671` → `0.000`)
  - Expected sample: MED-4511 (g=1): Metabolic vitamin B12 status on a mostly raw vegan diet with; MED-4512 (g=1): Oral cobalamin remains medicine's best kept secret.
  - BM25 #1 (`rel=1`): `MED-4513` **Diagnostic accuracy of holotranscobalamin, methylmalonic acid, serum cobalamin, and other indicators of tissue vitamin B₁₂ status in the elderly.** — Diagnostic accuracy of holotranscobalamin, methylmalonic acid, serum cobalamin, and other indicators of tissue vitamin B₁₂ status in the elderly. BACKGROUND: Vitamin B₁₂ deficiency is common among ...
  - Dense #1 (`rel=0`): `MED-3808` **Risk assessment of consumption of methylchavicol and tarragon: the genotoxic potential in vivo and in vitro.** — Risk assessment of consumption of methylchavicol and tarragon: the genotoxic potential in vivo and in vitro. Methylchavicol (or estragole), a natural flavouring substance present in tarragon, was c...
- **`PLAIN-382` — Is vanilla almond milk healthy?** (BM25 rank `2`, Dense rank `52`, nDCG@10 `0.423` → `0.000`)
  - Expected sample: MED-873 (g=2): Apoptosis and cell cycle arrest of human colorectal cancer c; MED-874 (g=2): Vanillin enhances TRAIL-induced apoptosis in cancer cells th
  - BM25 #1 (`rel=0`): `MED-2774` **Milk stimulates growth of prostate cancer cells in culture.** — Milk stimulates growth of prostate cancer cells in culture. Concern has been expressed about the fact that cows' milk contains estrogens and could stimulate the growth of hormone-sensitive tumors. ...
  - Dense #1 (`rel=0`): `MED-4298` **Effects of almond consumption on the reduction of LDL-cholesterol: a discussion of potential mechanisms and future research directions.** — Effects of almond consumption on the reduction of LDL-cholesterol: a discussion of potential mechanisms and future research directions. Diet plays a seminal role in the prevention and treatment of ...
- **`PLAIN-965` — Cornell** (BM25 rank `1`, Dense rank `31`, nDCG@10 `0.275` → `0.000`)
  - Expected sample: MED-4247 (g=1): Can lifestyle changes reverse coronary heart disease? The Li; MED-4523 (g=1): Lipophilic and hydrophilic antioxidant capacities of common 
  - BM25 #1 (`rel=1`): `MED-4615` **Diet, lifestyle, and the etiology of coronary artery disease: the Cornell China study.** — Diet, lifestyle, and the etiology of coronary artery disease: the Cornell China study. Investigators collected and analyzed mortality data for >50 diseases, including 7 different cancers, from 65 c...
  - Dense #1 (`rel=0`): `MED-761` **The counseling practices of internists.** — The counseling practices of internists. OBJECTIVES: To determine the counseling practices of a group of internists in the areas of smoking, exercise, and alcohol and seat belt use, and to determine...
- **`PLAIN-206` — Foods That May Block Cancer Formation** (BM25 rank `1`, Dense rank `30`, nDCG@10 `0.220` → `0.000`)
  - Expected sample: MED-4047 (g=1): Determination of total phenolic content and antioxidant acti; MED-4049 (g=1): Intervention of human breast cell carcinogenesis chronically
  - BM25 #1 (`rel=1`): `MED-5065` **Anthocyanin-rich grape extract blocks breast cell DNA damage.** — Anthocyanin-rich grape extract blocks breast cell DNA damage. Anthocyanins, belonging to the flavonoid family of phytochemicals, have received attention as agents that may have potential in prevent...
  - Dense #1 (`rel=0`): `MED-4095` **Mortality from Western cancers rose dramatically among African-Americans during the 20th century: are dietary animal products to blame?** — Mortality from Western cancers rose dramatically among African-Americans during the 20th century: are dietary animal products to blame? Statistics compiled by the National Cancer Institute indicate...
- **`PLAIN-1536` — lovastatin** (BM25 rank `1`, Dense rank `17`, nDCG@10 `0.220` → `0.000`)
  - Expected sample: MED-3199 (g=1): Potential risks resulting from fruit/vegetable-drug interact; MED-3200 (g=1): Prospective study of grapefruit intake and risk of breast ca
  - BM25 #1 (`rel=1`): `MED-4540` **Marked variability of monacolin levels in commercial red yeast rice products: buyer beware!** — Marked variability of monacolin levels in commercial red yeast rice products: buyer beware! BACKGROUND: Red yeast rice (RYR) is a widely available dietary supplement used by millions of patients as...
  - Dense #1 (`rel=0`): `MED-1429` **Thematic review series: the pathogenesis of atherosclerosis. An interpretive history of the cholesterol controversy, part V: the discovery of the s...** — Thematic review series: the pathogenesis of atherosclerosis. An interpretive history of the cholesterol controversy, part V: the discovery of the s... The first four reviews in this series (Steinbe...

### 5c. Both Fail (Sample 5)
- **`PLAIN-1049` — Dr. David Spence** (BM25 rank `None`, Dense rank `1597`, nDCG@10 `0.000` → `0.000`)
  - Expected sample: MED-4676 (g=1): Dietary cholesterol and egg yolks: Not for patients at risk ; MED-4892 (g=1): Egg Consumption and Risk of Type 2 Diabetes in Men and Women
  - BM25 #1 (`rel=0`): `MED-1712` **Dietary restriction reduces insulin-like growth factor I levels, which modulates apoptosis, cell proliferation, and tumor progression in p53-defici...** — Dietary restriction reduces insulin-like growth factor I levels, which modulates apoptosis, cell proliferation, and tumor progression in p53-defici... Diet contributes to over one-third of cancer d...
  - Dense #1 (`rel=0`): `MED-1097` **Moses Maimonides: medieval physician and scholar.** — Moses Maimonides: medieval physician and scholar. Moses Maimonides (1135-1204), physician and philosopher, was the greatest Jewish thinker of the Middle Ages. Faced with a life of persecution, exil...
- **`PLAIN-1077` — dulse** (BM25 rank `None`, Dense rank `606`, nDCG@10 `0.000` → `0.000`)
  - Expected sample: MED-3441 (g=1): Marine edible algae as disease preventers.; MED-3442 (g=1): A case-control study on seaweed consumption and the risk of 
  - BM25 #1 (`rel=0`): `None` **** — 
  - Dense #1 (`rel=0`): `MED-4403` **Identification of cheese mite species inoculated on Mimolette and Milbenkase cheese through cryogenic scanning electron microscopy.** — Identification of cheese mite species inoculated on Mimolette and Milbenkase cheese through cryogenic scanning electron microscopy. Samples of Mimolette (France) and Milbenkase (Germany) cheeses tr...
- **`PLAIN-1097` — Eggbeaters** (BM25 rank `None`, Dense rank `1542`, nDCG@10 `0.000` → `0.000`)
  - Expected sample: MED-4687 (g=1): Vegetarian diets and public health: biomarker and redox conn; MED-4689 (g=1): The total antioxidant content of more than 3100 foods, bever
  - BM25 #1 (`rel=0`): `None` **** — 
  - Dense #1 (`rel=0`): `MED-5124` **Egg Consumption and Cardiovascular Disease and Mortality The Physicians' Health Study** — Egg Consumption and Cardiovascular Disease and Mortality The Physicians' Health Study Background Reduction in dietary cholesterol is recommended to prevent cardiovascular disease (CVD). Although eg...
- **`PLAIN-1118` — energy** (BM25 rank `12`, Dense rank `7`, nDCG@10 `0.000` → `0.137`)
  - Expected sample: MED-2966 (g=1): Plasma antioxidant capacity changes following a meal as a me; MED-2967 (g=1): Atherogenesis: a postprandial phenomenon.
  - BM25 #1 (`rel=0`): `MED-2718` **Energy Balance and Obesity** — Energy Balance and Obesity This paper describes the interplay among energy intake, energy expenditure and body energy stores and illustrates how an understanding of energy balance can help develop ...
  - Dense #1 (`rel=0`): `MED-2718` **Energy Balance and Obesity** — Energy Balance and Obesity This paper describes the interplay among energy intake, energy expenditure and body energy stores and illustrates how an understanding of energy balance can help develop ...
- **`PLAIN-1140` — European Food Safety Authority** (BM25 rank `833`, Dense rank `271`, nDCG@10 `0.000` → `0.000`)
  - Expected sample: MED-1557 (g=1): Intake of fatty acids in general populations worldwide does ; MED-1558 (g=1): Recommended dietary reference intakes, nutritional goals and
  - BM25 #1 (`rel=0`): `MED-4418` **Toxicology and risk assessment of coumarin: focus on human data.** — Toxicology and risk assessment of coumarin: focus on human data. Coumarin is a secondary phytochemical with hepatotoxic and carcinogenic properties. For the carcinogenic effect, a genotoxic mechani...
  - Dense #1 (`rel=0`): `MED-1144` **Perceived risks of conventional and organic produce: pesticides, pathogens, and natural toxins.** — Perceived risks of conventional and organic produce: pesticides, pathogens, and natural toxins. Public risk perceptions and demand for safer food are important factors shaping agricultural producti...

### 5d. Both Succeed (Sample 4)
- **`PLAIN-1` — Why Deep Fried Foods May Cause Cancer** (BM25 rank `1`, Dense rank `1`, nDCG@10 `0.304` → `0.232`)
  - Expected sample: MED-2416 (g=2): Chronic intake of potato chips in humans increases the produ; MED-2417 (g=2): Empirically derived dietary patterns and risk of postmenopau
  - BM25 #1 (`rel=2`): `MED-2418` **Consumption of deep-fried foods and risk of prostate cancera,b** — Consumption of deep-fried foods and risk of prostate cancera,b Background Evidence suggests that high-heat cooking methods may increase the risk of prostate cancer (PCa). The addition of oil/fat, a...
  - Dense #1 (`rel=1`): `MED-4070` **Intake of fried meat and risk of cancer: a follow-up study in Finland.** — Intake of fried meat and risk of cancer: a follow-up study in Finland. It has been suggested that mutagens in fried meat may be involved in the cancer process. Therefore the relationships between i...
- **`PLAIN-101` — How to Treat Multiple Sclerosis With Diet** (BM25 rank `1`, Dense rank `1`, nDCG@10 `0.523` → `0.583`)
  - Expected sample: MED-3247 (g=2): Evidence Report: The efficacy and safety of mitoxantrone (No; MED-3248 (g=2): Retinal arterial changes correlate with cerebral small-vesse
  - BM25 #1 (`rel=1`): `MED-3252` **The molecular basis of nutritional intervention in multiple sclerosis: a narrative review.** — The molecular basis of nutritional intervention in multiple sclerosis: a narrative review. It is commonly accepted that nutrition is one of the possible environmental factors involved in the pathog...
  - Dense #1 (`rel=2`): `MED-3249` **Effect of low saturated fat diet in early and late cases of multiple sclerosis.** — Effect of low saturated fat diet in early and late cases of multiple sclerosis. 144 multiple sclerosis patients took a low-fat diet for 34 years. For each of three categories of neurological disabi...
- **`PLAIN-1017` — detoxification** (BM25 rank `5`, Dense rank `4`, nDCG@10 `0.151` → `0.232`)
  - Expected sample: MED-2098 (g=1): Steam cooking significantly improves in vitro bile acid bind; MED-2164 (g=1): How common is the most common adult movement disorder? Updat
  - BM25 #1 (`rel=0`): `MED-2608` **In vitro antimutagenicity of curcumin against environmental mutagens.** — In vitro antimutagenicity of curcumin against environmental mutagens. The effects of curcumin, the yellow pigment of the spice, turmeric (Curcuma longa) on the mutagenicity of several environmental...
  - Dense #1 (`rel=0`): `MED-1961` **Reducing exposure to dioxins and related compounds through foods in the next generation.** — Reducing exposure to dioxins and related compounds through foods in the next generation. Dioxins and related compounds are undesirable and unintended contaminants in the food supply, and dietary in...
- **`PLAIN-1027` — dietary guidelines** (BM25 rank `1`, Dense rank `1`, nDCG@10 `0.511` → `0.680`)
  - Expected sample: MED-1428 (g=1): Optimal low-density lipoprotein is 50 to 70 mg/dl: lower is ; MED-1429 (g=1): Thematic review series: the pathogenesis of atherosclerosis.
  - BM25 #1 (`rel=1`): `MED-3718` **American Cancer Society Guidelines on Nutrition and Physical Activity for cancer prevention: reducing the risk of cancer with healthy food choices ...** — American Cancer Society Guidelines on Nutrition and Physical Activity for cancer prevention: reducing the risk of cancer with healthy food choices ... The American Cancer Society (ACS) publishes Nu...
  - Dense #1 (`rel=1`): `MED-2765` **The value of current nutrition information.** — The value of current nutrition information. To prevent or delay the occurrence of chronic diseases, scientific bodies from the cardiologic and oncologic disciplines have made recommendations regard...
