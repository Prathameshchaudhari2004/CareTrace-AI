# Phase 3 Failure Investigation (Isolated NFCorpus BM25 Baseline)

Index scope: **NFCorpus only** (`3633` documents, `0` synthetic chunks).
Corpus check: token `"dr"` appears in **13 / 3633** NFCorpus abstracts.

Sample abstracts containing token `"dr"`:
- `MED-1021`: Management of diabetic retinopathy: a systematic review.
- `MED-1116`: Molecular mimicry between HLA-DR alleles associated with rheumatoid arthritis and Proteus mirabilis as the Aetiological basis for autoimmunity.
- `MED-1712`: Dietary restriction reduces insulin-like growth factor I levels, which modulates apoptosis, cell proliferation, and tumor progression in p53-defici...

## PLAIN-1049 — `Dr. David Spence`

**Observed Evidence:**
- Query word count: `3`
- Baseline tokens: `['dr', 'david', 'spence']`
- Token document frequency in NFCorpus (3,633 docs): `{'dr': 13, 'david': 1, 'spence': 0}`
- Query token occurrences inside expected relevant docs (`3` rel, `0` grade-2): `{'dr': 0, 'david': 0, 'spence': 0}`
- Out-of-vocabulary tokens (DF = 0): `['spence']`
- Substring/morphological clues in corpus vocab (automated scan): `{'spence': []}`
- Total BM25 hits with score > 0: `14`
- First relevant document rank (full corpus): `None` (`None`)

**Expected Relevant Docs (top 5 by grade):**
- `MED-4676` (grade `1`, BM25 rank `None`, matched `[]`): **Dietary cholesterol and egg yolks: Not for patients at risk of vascular disease** — Dietary cholesterol and egg yolks: Not for patients at risk of vascular disease A widespread misconception has been developing among the Canadian public and among physicians. It is increasingly believed that consumpti...
- `MED-4892` (grade `1`, BM25 rank `None`, matched `[]`): **Egg Consumption and Risk of Type 2 Diabetes in Men and Women** — Egg Consumption and Risk of Type 2 Diabetes in Men and Women OBJECTIVE—Whereas limited and inconsistent findings have been reported on the relation between dietary cholesterol or egg consumption and fasting glucose, n...
- `MED-4893` (grade `1`, BM25 rank `None`, matched `[]`): **Incident Heart Failure Is Associated with Lower Whole-Grain Intake and Greater High-Fat Dairy and Egg Intake in the Atherosclerosis Risk in Communities (ARIC) Study** — Incident Heart Failure Is Associated with Lower Whole-Grain Intake and Greater High-Fat Dairy and Egg Intake in the Atherosclerosis Risk in Communities (ARIC) Study Background Prospective studies evaluating associatio...

**Actual Top 5 Retrieved Docs (BM25):**
- Rank `1` `MED-1712` (score `12.524903`, grade `0`, matched `['dr']`): **Dietary restriction reduces insulin-like growth factor I levels, which modulates apoptosis, cell proliferation, and tumor progression in p53-defici...** — Dietary restriction reduces insulin-like growth factor I levels, which modulates apoptosis, cell proliferation, and tumor progression in p53-defici... Diet contributes to over one-third of cancer deaths in the Western...
- Rank `2` `MED-2510` (score `11.98878`, grade `0`, matched `['dr']`): **Comparative and meta-analytic insights into life extension via dietary restriction.** — Comparative and meta-analytic insights into life extension via dietary restriction. Dietary restriction (DR) extends the lifespan of a wide range of species, although the universality of this effect has never been qua...
- Rank `3` `MED-2498` (score `11.097692`, grade `0`, matched `['dr']`): **Dietary Restriction, Growth Factors and Aging: from yeast to humans** — Dietary Restriction, Growth Factors and Aging: from yeast to humans Dietary restriction (DR) and reduced growth factor signaling both elevate resistance to oxidative stress, reduce macromolecular damage, and increase ...
- Rank `4` `MED-1021` (score `11.052973`, grade `0`, matched `['dr']`): **Management of diabetic retinopathy: a systematic review.** — Management of diabetic retinopathy: a systematic review. CONTEXT: Diabetic retinopathy (DR) is the leading cause of blindness in the working-aged population in the United States. There are many new interventions for D...
- Rank `5` `MED-2324` (score `10.903126`, grade `0`, matched `['dr']`): **The role of hormesis in life extension by dietary restriction.** — The role of hormesis in life extension by dietary restriction. The level of food restriction that results in life extension and retarded aging in rodents also enhances their ability to cope with intense stressors. Mor...

## PLAIN-1065 — `Dr. Walter Kempner`

**Observed Evidence:**
- Query word count: `3`
- Baseline tokens: `['dr', 'walter', 'kempner']`
- Token document frequency in NFCorpus (3,633 docs): `{'dr': 13, 'walter': 0, 'kempner': 0}`
- Query token occurrences inside expected relevant docs (`9` rel, `0` grade-2): `{'dr': 0, 'walter': 0, 'kempner': 0}`
- Out-of-vocabulary tokens (DF = 0): `['walter', 'kempner']`
- Substring/morphological clues in corpus vocab (automated scan): `{'walter': ['walters'], 'kempner': []}`
- Total BM25 hits with score > 0: `13`
- First relevant document rank (full corpus): `None` (`None`)

**Expected Relevant Docs (top 5 by grade):**
- `MED-1097` (grade `1`, BM25 rank `None`, matched `[]`): **Moses Maimonides: medieval physician and scholar.** — Moses Maimonides: medieval physician and scholar. Moses Maimonides (1135-1204), physician and philosopher, was the greatest Jewish thinker of the Middle Ages. Faced with a life of persecution, exile, and tragedy, Maim...
- `MED-1655` (grade `1`, BM25 rank `None`, matched `[]`): **An archaeologic dig: a rice-fruit diet reverses ECG changes in hypertension.** — An archaeologic dig: a rice-fruit diet reverses ECG changes in hypertension. In 1940, a young German refugee physician scientist at Duke University in Durham, North Carolina began to treat patients with accelerated or...
- `MED-2082` (grade `1`, BM25 rank `None`, matched `[]`): **Global and regional mortality from 235 causes of death for 20 age groups in 1990 and 2010: a systematic analysis for the Global Burden of Disease S...** — Global and regional mortality from 235 causes of death for 20 age groups in 1990 and 2010: a systematic analysis for the Global Burden of Disease S... BACKGROUND: Reliable and timely information on the leading causes ...
- `MED-2109` (grade `1`, BM25 rank `None`, matched `[]`): **Extracorporeal membrane oxygenation and conventional medical therapy in neonates with persistent pulmonary hypertension of the newborn: a prospecti...** — Extracorporeal membrane oxygenation and conventional medical therapy in neonates with persistent pulmonary hypertension of the newborn: a prospecti... Thirty-nine newborn infants with severe persistent pulmonary hyper...
- `MED-2110` (grade `1`, BM25 rank `None`, matched `[]`): **Extracorporeal membrane oxygenation for newborn respiratory failure: forty-five cases.** — Extracorporeal membrane oxygenation for newborn respiratory failure: forty-five cases. Almost all types of newborn respiratory failure are reversible. However, supportive treatment (oxygen and positive airway pressure...

**Actual Top 5 Retrieved Docs (BM25):**
- Rank `1` `MED-1712` (score `12.524903`, grade `0`, matched `['dr']`): **Dietary restriction reduces insulin-like growth factor I levels, which modulates apoptosis, cell proliferation, and tumor progression in p53-defici...** — Dietary restriction reduces insulin-like growth factor I levels, which modulates apoptosis, cell proliferation, and tumor progression in p53-defici... Diet contributes to over one-third of cancer deaths in the Western...
- Rank `2` `MED-2510` (score `11.98878`, grade `0`, matched `['dr']`): **Comparative and meta-analytic insights into life extension via dietary restriction.** — Comparative and meta-analytic insights into life extension via dietary restriction. Dietary restriction (DR) extends the lifespan of a wide range of species, although the universality of this effect has never been qua...
- Rank `3` `MED-2498` (score `11.097692`, grade `0`, matched `['dr']`): **Dietary Restriction, Growth Factors and Aging: from yeast to humans** — Dietary Restriction, Growth Factors and Aging: from yeast to humans Dietary restriction (DR) and reduced growth factor signaling both elevate resistance to oxidative stress, reduce macromolecular damage, and increase ...
- Rank `4` `MED-1021` (score `11.052973`, grade `0`, matched `['dr']`): **Management of diabetic retinopathy: a systematic review.** — Management of diabetic retinopathy: a systematic review. CONTEXT: Diabetic retinopathy (DR) is the leading cause of blindness in the working-aged population in the United States. There are many new interventions for D...
- Rank `5` `MED-2324` (score `10.903126`, grade `0`, matched `['dr']`): **The role of hormesis in life extension by dietary restriction.** — The role of hormesis in life extension by dietary restriction. The level of food restriction that results in life extension and retarded aging in rodents also enhances their ability to cope with intense stressors. Mor...

## PLAIN-1077 — `dulse`

**Observed Evidence:**
- Query word count: `1`
- Baseline tokens: `['dulse']`
- Token document frequency in NFCorpus (3,633 docs): `{'dulse': 0}`
- Query token occurrences inside expected relevant docs (`10` rel, `0` grade-2): `{'dulse': 0}`
- Out-of-vocabulary tokens (DF = 0): `['dulse']`
- Substring/morphological clues in corpus vocab (automated scan): `{'dulse': []}`
- Total BM25 hits with score > 0: `0`
- First relevant document rank (full corpus): `None` (`None`)

**Expected Relevant Docs (top 5 by grade):**
- `MED-3441` (grade `1`, BM25 rank `None`, matched `[]`): **Marine edible algae as disease preventers.** — Marine edible algae as disease preventers. As modern lifestyles and new feeding habits settle in the world, noncommunicable diseases (NCDs) have evolved to be major causes of disability in developing as well as develo...
- `MED-3442` (grade `1`, BM25 rank `None`, matched `[]`): **A case-control study on seaweed consumption and the risk of breast cancer.** — A case-control study on seaweed consumption and the risk of breast cancer. Gim (Porphyra sp.) and miyeok (Undaria pinnatifida) are the seaweeds most consumed by Koreans. We investigated the association between the int...
- `MED-3443` (grade `1`, BM25 rank `None`, matched `[]`): **Could dietary seaweed reverse the metabolic syndrome?** — Could dietary seaweed reverse the metabolic syndrome? Incidence of the metabolic syndrome is increasing worldwide, with notable exceptions of some Asian countries where seaweeds are commonly consumed. 13 men (mean age...
- `MED-3444` (grade `1`, BM25 rank `None`, matched `[]`): **Iodine and thyroid cancer risk among women in a multiethnic population: the Bay Area Thyroid Cancer Study.** — Iodine and thyroid cancer risk among women in a multiethnic population: the Bay Area Thyroid Cancer Study. Research on the relationship between iodine exposure and thyroid cancer risk is limited, and the findings are ...
- `MED-3445` (grade `1`, BM25 rank `None`, matched `[]`): **An epidemiologic study of thyroid cancer in Hawaii.** — An epidemiologic study of thyroid cancer in Hawaii. A population-based case-control interview study was designed to test the hypothesis that dietary iodine or the consumption of goitrogenic vegetables increases the ri...

**Actual Top 5 Retrieved Docs (BM25):**
- *(none — 0 documents scored > 0)*

## PLAIN-1171 — `fennel`

**Observed Evidence:**
- Query word count: `1`
- Baseline tokens: `['fennel']`
- Token document frequency in NFCorpus (3,633 docs): `{'fennel': 0}`
- Query token occurrences inside expected relevant docs (`5` rel, `0` grade-2): `{'fennel': 0}`
- Out-of-vocabulary tokens (DF = 0): `['fennel']`
- Substring/morphological clues in corpus vocab (automated scan): `{'fennel': []}`
- Total BM25 hits with score > 0: `0`
- First relevant document rank (full corpus): `None` (`None`)

**Expected Relevant Docs (top 5 by grade):**
- `MED-3802` (grade `1`, BM25 rank `None`, matched `[]`): **Fresh aromatic herbs containing methylchavicol did not exhibit the pro-oxidative effects of pure methylchavicol on a human hepatoma cell line, HepG2.** — Fresh aromatic herbs containing methylchavicol did not exhibit the pro-oxidative effects of pure methylchavicol on a human hepatoma cell line, HepG2. Methylchavicol (CH(3)-CV), an important aromatic constituent of dif...
- `MED-3807` (grade `1`, BM25 rank `None`, matched `[]`): **Artemisia dracunculus L. (tarragon): a critical review of its traditional use, chemical composition, pharmacology, and safety.** — Artemisia dracunculus L. (tarragon): a critical review of its traditional use, chemical composition, pharmacology, and safety. Artemisia dracunculus L. (tarragon) has a long history of use as a spice and remedy. Two w...
- `MED-3808` (grade `1`, BM25 rank `None`, matched `[]`): **Risk assessment of consumption of methylchavicol and tarragon: the genotoxic potential in vivo and in vitro.** — Risk assessment of consumption of methylchavicol and tarragon: the genotoxic potential in vivo and in vitro. Methylchavicol (or estragole), a natural flavouring substance present in tarragon, was confirmed as a genoto...
- `MED-3809` (grade `1`, BM25 rank `None`, matched `[]`): **Toxicological and mutagenic analysis of Artemisia dracunculus (tarragon) extract.** — Toxicological and mutagenic analysis of Artemisia dracunculus (tarragon) extract. Mutagenicity and liver toxicity of the herb tarragon (Artemisia dracunculus) were evaluated using single cell gel (comet) electrophores...
- `MED-4864` (grade `1`, BM25 rank `None`, matched `[]`): **Comparative flavonoids contents of selected herbs and associations of their radical scavenging activity with antiproliferative actions in V79-4 cells.** — Comparative flavonoids contents of selected herbs and associations of their radical scavenging activity with antiproliferative actions in V79-4 cells. To elucidate the health benefit of herbal teas on the cytotoxicity...

**Actual Top 5 Retrieved Docs (BM25):**
- *(none — 0 documents scored > 0)*

## PLAIN-1949 — `Prozac`

**Observed Evidence:**
- Query word count: `1`
- Baseline tokens: `['prozac']`
- Token document frequency in NFCorpus (3,633 docs): `{'prozac': 0}`
- Query token occurrences inside expected relevant docs (`28` rel, `0` grade-2): `{'prozac': 0}`
- Out-of-vocabulary tokens (DF = 0): `['prozac']`
- Substring/morphological clues in corpus vocab (automated scan): `{'prozac': []}`
- Total BM25 hits with score > 0: `0`
- First relevant document rank (full corpus): `None` (`None`)

**Expected Relevant Docs (top 5 by grade):**
- `MED-1342` (grade `1`, BM25 rank `None`, matched `[]`): **The Efficacy of Paroxetine and Placebo in Treating Anxiety and Depression: A Meta-Analysis of Change on the Hamilton Rating Scales** — The Efficacy of Paroxetine and Placebo in Treating Anxiety and Depression: A Meta-Analysis of Change on the Hamilton Rating Scales Background Previous meta-analyses of published and unpublished trials indicate that an...
- `MED-1343` (grade `1`, BM25 rank `None`, matched `[]`): **Selective publication of antidepressant trials and its influence on apparent efficacy.** — Selective publication of antidepressant trials and its influence on apparent efficacy. BACKGROUND: Evidence-based medicine is valuable to the extent that the evidence base is complete and unbiased. Selective publicati...
- `MED-1344` (grade `1`, BM25 rank `None`, matched `[]`): **Deception as treatment: the case of depression.** — Deception as treatment: the case of depression. Is it ever right to prescribe placebos to patients in clinical practice? The General Medical Council is ambivalent about the issue; the American Medical Association asse...
- `MED-1345` (grade `1`, BM25 rank `None`, matched `[]`): **Challenging Received Wisdom: Antidepressants and the Placebo Effect** — Challenging Received Wisdom: Antidepressants and the Placebo Effect This article explores the reaction when an article challenging received wisdom is published and covered extensively by the media (1). The article in ...
- `MED-1347` (grade `1`, BM25 rank `None`, matched `[]`): **Antidepressants and the placebo response.** — Antidepressants and the placebo response. AIMS: To evaluate new generation antidepressants in relation to the placebo response. METHODS: I review meta-analyses in which response to antidepressant medication and respon...

**Actual Top 5 Retrieved Docs (BM25):**
- *(none — 0 documents scored > 0)*

## PLAIN-1971 — `quercitin`

**Observed Evidence:**
- Query word count: `1`
- Baseline tokens: `['quercitin']`
- Token document frequency in NFCorpus (3,633 docs): `{'quercitin': 0}`
- Query token occurrences inside expected relevant docs (`23` rel, `0` grade-2): `{'quercitin': 0}`
- Out-of-vocabulary tokens (DF = 0): `['quercitin']`
- Substring/morphological clues in corpus vocab (automated scan): `{'quercitin': ['quercetin', 'eliciting', 'exciting', 'inciting', 'citing']}`
- Total BM25 hits with score > 0: `0`
- First relevant document rank (full corpus): `None` (`None`)

**Expected Relevant Docs (top 5 by grade):**
- `MED-2244` (grade `1`, BM25 rank `None`, matched `[]`): **Combination treatment with curcumin and quercetin of adenomas in familial adenomatous polyposis.** — Combination treatment with curcumin and quercetin of adenomas in familial adenomatous polyposis. BACKGROUND & AIMS: Familialadenomatous polyposis (FAP) is an autosomal-dominant disorder characterized by the developmen...
- `MED-2245` (grade `1`, BM25 rank `None`, matched `[]`): **Curcumin impairs tumor suppressor p53 function in colon cancer cells.** — Curcumin impairs tumor suppressor p53 function in colon cancer cells. Curcumin (diferuloylmethane) is being considered as a potential chemopreventive agent in humans. In vitro it inhibits transcription by NF-kappaB, a...
- `MED-2246` (grade `1`, BM25 rank `None`, matched `[]`): **Pharmacodynamic and pharmacokinetic study of oral Curcuma extract in patients with colorectal cancer.** — Pharmacodynamic and pharmacokinetic study of oral Curcuma extract in patients with colorectal cancer. Curcuma spp. extracts, particularly the dietary polyphenol curcumin, prevent colon cancer in rodents. In view of th...
- `MED-2247` (grade `1`, BM25 rank `None`, matched `[]`): **Carcinogenesis in the GI tract: from morphology to genetics and back again.** — Carcinogenesis in the GI tract: from morphology to genetics and back again. The genetic alterations in colorectal cancer progression are determined by one of two separate and distinct underlying pathways of genomic in...
- `MED-3473` (grade `1`, BM25 rank `None`, matched `[]`): **Orange juice improved lipid profile and blood lactate of overweight middle-aged women subjected to aerobic training.** — Orange juice improved lipid profile and blood lactate of overweight middle-aged women subjected to aerobic training. OBJECTIVE: This study investigated how consumption of orange juice associated with aerobic training ...

**Actual Top 5 Retrieved Docs (BM25):**
- *(none — 0 documents scored > 0)*

## PLAIN-1108 — `endocannabinoids`

**Observed Evidence:**
- Query word count: `1`
- Baseline tokens: `['endocannabinoids']`
- Token document frequency in NFCorpus (3,633 docs): `{'endocannabinoids': 0}`
- Query token occurrences inside expected relevant docs (`3` rel, `0` grade-2): `{'endocannabinoids': 0}`
- Out-of-vocabulary tokens (DF = 0): `['endocannabinoids']`
- Substring/morphological clues in corpus vocab (automated scan): `{'endocannabinoids': ['endocrine', 'neuroendocrine', 'endocrinology', 'endocrinologists', 'nonendocrine', 'immunoendocrine']}`
- Total BM25 hits with score > 0: `0`
- First relevant document rank (full corpus): `None` (`None`)

**Expected Relevant Docs (top 5 by grade):**
- `MED-4719` (grade `1`, BM25 rank `None`, matched `[]`): **Tea catechins' affinity for human cannabinoid receptors.** — Tea catechins' affinity for human cannabinoid receptors. Among the many known health benefits of tea catechins count anti-inflammatory and neuroprotective activities, as well as effects on the regulation of food intak...
- `MED-4720` (grade `1`, BM25 rank `None`, matched `[]`): **Opiate receptor: demonstration in nervous tissue.** — Opiate receptor: demonstration in nervous tissue. Tritiated naloxone, a powerful opiate antagonist, specifically binds to an opiate receptor of mammalian brain and guinea pig intestine. Competition for the opiate rece...
- `MED-4721` (grade `1`, BM25 rank `None`, matched `[]`): **Cannabinoid receptor localization in brain.** — Cannabinoid receptor localization in brain. [3H]CP 55,940, a radiolabeled synthetic cannabinoid, which is 10-100 times more potent in vivo than delta 9-tetrahydrocannabinol, was used to characterize and localize a spe...

**Actual Top 5 Retrieved Docs (BM25):**
- *(none — 0 documents scored > 0)*

## PLAIN-1308 — `hair loss`

**Observed Evidence:**
- Query word count: `2`
- Baseline tokens: `['hair', 'loss']`
- Token document frequency in NFCorpus (3,633 docs): `{'hair': 19, 'loss': 181}`
- Query token occurrences inside expected relevant docs (`1` rel, `0` grade-2): `{'hair': 0, 'loss': 0}`
- Out-of-vocabulary tokens (DF = 0): `[]`
- Substring/morphological clues in corpus vocab (automated scan): `{}`
- Total BM25 hits with score > 0: `199`
- First relevant document rank (full corpus): `None` (`None`)

**Expected Relevant Docs (top 5 by grade):**
- `MED-4946` (grade `1`, BM25 rank `None`, matched `[]`): **Sub-clinical neurobehavioral abnormalities associated with low level of mercury exposure through fish consumption.** — Sub-clinical neurobehavioral abnormalities associated with low level of mercury exposure through fish consumption. In order to assess early neurotoxic effects associated with relatively low levels of mercury absorbed ...

**Actual Top 5 Retrieved Docs (BM25):**
- Rank `1` `MED-4947` (score `11.248003`, grade `0`, matched `['hair']`): **Hong Kong male subfertility links to mercury in human hair and fish.** — Hong Kong male subfertility links to mercury in human hair and fish. The focus of the present study was on the relationship between Hong Kong male subfertility and fish consumption. Mercury concentrations found in the...
- Rank `2` `MED-3021` (score `11.17414`, grade `0`, matched `['hair']`): **Hair-to-blood ratio and biological half-life of mercury: experimental study of methylmercury exposure through fish consumption in humans.** — Hair-to-blood ratio and biological half-life of mercury: experimental study of methylmercury exposure through fish consumption in humans. The hair-to-blood ratio and biological half-life of methylmercury in a one-comp...
- Rank `3` `MED-4058` (score `11.039673`, grade `0`, matched `['hair']`): **Biomonitoring of Carcinogenic Heterocyclic Aromatic Amines in Hair: A Validation Study** — Biomonitoring of Carcinogenic Heterocyclic Aromatic Amines in Hair: A Validation Study A facile method was established to measure heterocyclic aromatic amines (HAAs) accumulated in human hair and rodent fur. The sampl...
- Rank `4` `MED-2385` (score `11.027538`, grade `0`, matched `['hair']`): **Concentration of mercury in hair of diseased people in Japan.** — Concentration of mercury in hair of diseased people in Japan. The purpose of this investigation was to estimate the total hair mercury of diseased people (not including patients of mercury poisoning such as Minamata d...
- Rank `5` `MED-4733` (score `11.002737`, grade `0`, matched `['hair']`): **Mercury in human hair as an indicator of the fish consumption.** — Mercury in human hair as an indicator of the fish consumption. OBJECTIVES: Mercury and most of its compounds are extremely toxic and should be handled with care. It can be inhaled and absorbed through the skin and muc...

## PLAIN-1140 — `European Food Safety Authority`

**Observed Evidence:**
- Query word count: `4`
- Baseline tokens: `['european', 'food', 'safety', 'authority']`
- Token document frequency in NFCorpus (3,633 docs): `{'european': 84, 'food': 833, 'safety': 135, 'authority': 10}`
- Query token occurrences inside expected relevant docs (`7` rel, `0` grade-2): `{'european': 0, 'food': 1, 'safety': 0, 'authority': 0}`
- Out-of-vocabulary tokens (DF = 0): `[]`
- Substring/morphological clues in corpus vocab (automated scan): `{}`
- Total BM25 hits with score > 0: `971`
- First relevant document rank (full corpus): `833` (`MED-1557`)

**Expected Relevant Docs (top 5 by grade):**
- `MED-1557` (grade `1`, BM25 rank `833`, matched `['food']`): **Intake of fatty acids in general populations worldwide does not meet dietary recommendations to prevent coronary heart disease: a systematic review...** — Intake of fatty acids in general populations worldwide does not meet dietary recommendations to prevent coronary heart disease: a systematic review... AIM: To systematically review data from different countries on pop...
- `MED-1558` (grade `1`, BM25 rank `None`, matched `[]`): **Recommended dietary reference intakes, nutritional goals and dietary guidelines for fat and fatty acids: a systematic review.** — Recommended dietary reference intakes, nutritional goals and dietary guidelines for fat and fatty acids: a systematic review. Dietary fat and its effects on health and disease has attracted interest for research and P...
- `MED-4144` (grade `1`, BM25 rank `None`, matched `[]`): **Fresh meat and further processing characteristics of ham muscles from finishing pigs fed ractopamine hydrochloride.** — Fresh meat and further processing characteristics of ham muscles from finishing pigs fed ractopamine hydrochloride. Ractopamine hydrochloride (RAC) has consistently led to an advantage in carcass cutting yields of fin...
- `MED-4145` (grade `1`, BM25 rank `None`, matched `[]`): **Effects of dietary factors and other metabolic modifiers on quality and nutritional value of meat.** — Effects of dietary factors and other metabolic modifiers on quality and nutritional value of meat. A number of technologies that increase feed efficiency and lean tissue deposition while decreasing fat deposition have...
- `MED-4146` (grade `1`, BM25 rank `None`, matched `[]`): **Meta-analysis of the effects of ractopamine hydrochloride on carcass cutability and primal yields of finishing pigs.** — Meta-analysis of the effects of ractopamine hydrochloride on carcass cutability and primal yields of finishing pigs. The objective was to summarize previous literature, using a meta-analysis approach, on the effects o...

**Actual Top 5 Retrieved Docs (BM25):**
- Rank `1` `MED-4418` (score `20.93485`, grade `0`, matched `['authority', 'european', 'food', 'safety']`): **Toxicology and risk assessment of coumarin: focus on human data.** — Toxicology and risk assessment of coumarin: focus on human data. Coumarin is a secondary phytochemical with hepatotoxic and carcinogenic properties. For the carcinogenic effect, a genotoxic mechanism was considered po...
- Rank `2` `MED-2254` (score `18.191609`, grade `0`, matched `['authority', 'european', 'food', 'safety']`): **Dietary cadmium intake by the Belgian adult population.** — Dietary cadmium intake by the Belgian adult population. The aim of this study was to estimate the dietary cadmium (Cd) intake of the Belgian adult population, to compare this dietary Cd exposure to the tolerable weekl...
- Rank `3` `MED-4992` (score `18.077841`, grade `0`, matched `['authority', 'european', 'food', 'safety']`): **Determination of bisphenol a and bisphenol B residues in canned peeled tomatoes by reversed-phase liquid chromatography.** — Determination of bisphenol a and bisphenol B residues in canned peeled tomatoes by reversed-phase liquid chromatography. Bisphenol A (BPA) and bisphenol B (BPB) concentrations were determined in peeled canned tomatoes...
- Rank `4` `MED-4727` (score `15.910688`, grade `0`, matched `['authority', 'european', 'food', 'safety']`): **Dietary intake of organotin compounds in Finland: a market-basket study.** — Dietary intake of organotin compounds in Finland: a market-basket study. The objective of this study was to estimate the intake of organic tin compounds from foodstuffs in a Finnish market basket. The study was conduc...
- Rank `5` `MED-945` (score `14.921334`, grade `0`, matched `['authority', 'european', 'food', 'safety']`): **Review of the efficacy of green tea, isoflavones and aloe vera supplements based on randomised controlled trials.** — Review of the efficacy of green tea, isoflavones and aloe vera supplements based on randomised controlled trials. We assess the evidence for health benefits of three commonly consumed plant food supplements (PFS), gre...

## PLAIN-132 — `Can We Fight the Blues With Greens?`

**Observed Evidence:**
- Query word count: `7`
- Baseline tokens: `['can', 'we', 'fight', 'the', 'blues', 'with', 'greens']`
- Token document frequency in NFCorpus (3,633 docs): `{'can': 632, 'we': 1434, 'fight': 2, 'the': 3609, 'blues': 0, 'with': 3005, 'greens': 2}`
- Query token occurrences inside expected relevant docs (`30` rel, `7` grade-2): `{'can': 4, 'we': 7, 'fight': 0, 'the': 30, 'blues': 0, 'with': 26, 'greens': 0}`
- Out-of-vocabulary tokens (DF = 0): `['blues']`
- Substring/morphological clues in corpus vocab (automated scan): `{'blues': []}`
- Total BM25 hits with score > 0: `3627`
- First relevant document rank (full corpus): `51` (`MED-3173`)

**Expected Relevant Docs (top 5 by grade):**
- `MED-3173` (grade `2`, BM25 rank `51`, matched `['can', 'the', 'we', 'with']`): **Natural mood foods: The actions of polyphenols against psychiatric and cognitive disorders** — Natural mood foods: The actions of polyphenols against psychiatric and cognitive disorders Objectives Polyphenols, natural compounds found in plant-based foods, possess special properties that can battle oxidative str...
- `MED-3541` (grade `2`, BM25 rank `1742`, matched `['the', 'with']`): **Frequent consumption of vegetables predicts lower risk of depression in older Taiwanese - results of a prospective population-based study.** — Frequent consumption of vegetables predicts lower risk of depression in older Taiwanese - results of a prospective population-based study. OBJECTIVE: The study evaluated the association between consumption frequencies...
- `MED-3542` (grade `2`, BM25 rank `68`, matched `['can', 'the', 'with']`): **Monoamine oxidase inhibitors and the cheese effect.** — Monoamine oxidase inhibitors and the cheese effect. The behavior of inhibitors of monoamine oxidase-A (MAO-A) is considered in terms of the possibility of having an effective antidepressant that does not give rise to ...
- `MED-3543` (grade `2`, BM25 rank `922`, matched `['the', 'with']`): **Dietary inhibitors of monoamine oxidase A.** — Dietary inhibitors of monoamine oxidase A. Inhibition of monoamine oxidase is one way to treat depression and anxiety. The information now available on the pharmacokinetics of flavonoids and of the components of tobac...
- `MED-3545` (grade `2`, BM25 rank `3025`, matched `['can', 'the']`): **Restriction of meat, fish, and poultry in omnivores improves mood: A pilot randomized controlled trial** — Restriction of meat, fish, and poultry in omnivores improves mood: A pilot randomized controlled trial Background Omnivorous diets are high in arachidonic acid (AA) compared to vegetarian diets. Research shows that hi...

**Actual Top 5 Retrieved Docs (BM25):**
- Rank `1` `MED-2098` (score `21.642638`, grade `0`, matched `['greens', 'the', 'we', 'with']`): **Steam cooking significantly improves in vitro bile acid binding of collard greens, kale, mustard greens, broccoli, green bell pepper, and cabbage.** — Steam cooking significantly improves in vitro bile acid binding of collard greens, kale, mustard greens, broccoli, green bell pepper, and cabbage. Bile acid binding capacity has been related to the cholesterol-lowerin...
- Rank `2` `MED-3726` (score `15.255793`, grade `0`, matched `['fight', 'the', 'we', 'with']`): **Combinatorial strategies employing nutraceuticals for cancer development.** — Combinatorial strategies employing nutraceuticals for cancer development. Cancer is the second leading cause of death worldwide. Therefore, the fight against cancer is one of the most important areas of research in me...
- Rank `3` `MED-2900` (score `14.760549`, grade `0`, matched `['greens', 'the', 'with']`): **The Association of Consumption of Fruits/Vegetables with Decreased Risk of Glaucoma among Older African American Women in the Study of Osteoporotic Fractures** — The Association of Consumption of Fruits/Vegetables with Decreased Risk of Glaucoma among Older African American Women in the Study of Osteoporotic Fractures Purpose To explore the association between consumption of f...
- Rank `4` `MED-4777` (score `10.761288`, grade `0`, matched `['fight', 'the']`): **Green tea: nature's defense against malignancies.** — Green tea: nature's defense against malignancies. The current practice of introducing phytochemicals to support the immune system or fight against diseases is based on centuries old traditions. Nutritional support is ...
- Rank `5` `MED-2339` (score `10.500576`, grade `0`, matched `['can', 'the', 'we', 'with']`): **Anisakis simplex allergy after eating chicken meat.** — Anisakis simplex allergy after eating chicken meat. BACKGROUND: Allergic reactions to food can be produced by contaminants that induce sensitization. Among these, Anisakis simplex can cause seafood infestation, and al...
