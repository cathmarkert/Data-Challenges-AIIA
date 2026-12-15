# 🏭 AIIA Data Challenges: Learning Machine Learning on Real Factory Data

Welcome! This repository holds my work on two **data challenges** from the *Artificial Intelligence in Industrial Applications* (AIIA) course at RWTH Aachen. In both, you play the data scientist in a factory: you get messy sensor data, work out what it means, and build models that answer an engineer's question.

| | Challenge 1: Predictive Quality | Challenge 2: Fine-Blanking (KDD) |
|---|---|---|
| **Machine** | Cylindrical grinding machine | Fine-blanking press |
| **Question** | Can the spindle power predict how rough a part is? | Can we *see* a punch wearing out? Can we *predict* whether a part is good? |
| **Main skills** | Features, regression, classification | Cleaning, plots, clustering, classification, interpreting results |
| **Time needed** | About 2 hours | About 2 hours (plus an open task) |
| **Folder** | `Data Challenge 1` | `Data Challenge_KDD_FineBlanking 2` |

## 👋 About this repo (from one student to another)

I'm a student too, and while i took the AIIA Summer School at RWTH Aachen in **JUNE 2026**, i was a masters student in **Electrical Engineering** at the **São Paulo University (USP)**.

Please treat my notebooks as *one* solution, not *the* solution. Start with Challenge 1. It follows the most common recipe: *features → split → train → evaluate*. Challenge 2 adds the messy parts of real work: cleaning data, decoding it and judging whether a result is trustworthy.

## 🧰 Before you start

You should know basic Python and have seen **pandas** (tables) and **matplotlib** (plots). 

```bash
git clone https://github.com/cathmarkert/Data-Challenges-AIIA.git
cd Data-Challenges-AIIA
pip install notebook pandas numpy matplotlib seaborn scikit-learn mrmr_selection
jupyter notebook
```

Open a notebook and run it from the top with **Shift + Enter**. Keep your working folder the same as the notebook's folder, so file paths work.

## 📁 What's in the repository

```
Data Challenge 1/
├── FINAL_Data_Challenge_1_..._cleaned.ipynb   ← the notebook
├── data/                                       ← features, roughness, raw-data link
└── docs/                                       ← the task slides (PDF)

Data Challenge_KDD_FineBlanking 2/
├── KDD_FineBlanking_Exercise.ipynb             ← the notebook
├── README.md                                   ← the exercise's own instructions
├── data/                                       ← line export, material table, 2nd QC batch
└── docs/                                       ← 3 plant documents (Word) for decoding
```

---

# ⚙️ Challenge 1: Predictive Quality (grinding)

**The idea:** A grinding wheel smooths a spinning part. Checking the surface roughness (**Ra**) afterwards takes time. But the machine's spindle power is recorded anyway. If the power pattern tells us the roughness, we could skip many measurements.

**The data**

| File | What it contains |
|---|---|
| `data/Spindle_Power_Features_cleaned.csv` | 37 summary numbers (mean, maximum, variance…) for each of 168 parts |
| `data/Roughness_Data_cleaned.csv` | The measured roughness `Ra0` of each part |
| `data/Spindle_Power_Grinding_data.txt` | Download link for the raw signals: 220 recordings of 14,241 values each |

The raw signals are too big for GitHub. Download `Spindle_Power_Grinding.csv` from that link and put it next to the notebook. You only need it for the first section.

### What the notebook does, step by step

**Step 1: look at the raw signals.** Each column is one grinding run: power over time. The code plots a few runs and their maximum, minimum and spread. *Why?* A plot reveals broken sensors or strange runs in seconds, and no model can fix bad data.

**Step 2: use features instead of raw signals.** A model can't learn much from 14,241 numbers per part when you only have 168 parts. So each signal is squeezed into **features**, a few numbers that describe its shape. They were already computed for you with a library called TSFEL.

**Step 3: attach the answer to each part.** `pd.merge(...)` joins features and roughness by the part's ID. Scatter plots then show whether, say, the mean power goes up when roughness goes up.

**Step 4: predict the roughness number (regression).**
1. **Separate** inputs (`df_X`) from the answer (`df_Y`).
2. **Split** the parts: 80% to learn from, 20% kept hidden to test.
3. **Select** the 10 most useful features with `mrmr_regression`. It picks features that help and don't repeat each other.
4. **Scale** the features to similar ranges, so no feature dominates only because its numbers are bigger.
5. **Train** four kinds of model and compare them. `GridSearchCV` tries many settings and keeps the best.

| Model | The idea | R² on test data |
|---|---|---|
| Linear regression | Weighted sum of the features | 0.88 |
| Random forest | Many decision trees vote | 0.80 |
| Random forest, tuned | Same, with better settings | 0.81 |
| SVR | Fit a curve that tolerates small errors | 0.85 |
| SVR, tuned | Same, with better settings | 0.87 |

**R²** is the share of the variation in roughness that the model explains: 1 is perfect, 0 is no better than guessing the average. Notice that the *simplest* model did best. Complicated isn't automatically better.

**Step 5: predict a roughness class (classification).** Instead of a number, the model picks one of four classes ("smooth" to "rough"). The class borders matter:
- Equal-width ranges give very uneven groups: one class has a single part.
- **Quartiles** (`pd.qcut`) put about a quarter of the parts in each class, which is far fairer for a model.

Then four classifiers are compared. Test accuracy after the fix described in the heads-up below:

| Model | The idea | Test accuracy |
|---|---|---|
| Support vector classifier | Draws boundaries between classes | 0.71 |
| K-nearest neighbours | Copies the most similar parts | 0.62 |
| Decision tree | A chain of yes/no questions | 0.62 |
| Naive Bayes | Picks the most probable class | 0.71 |

With only 34 test parts, one wrong answer moves accuracy by about 3 points, so don't over-read small differences. Chance is 0.25, so all four models learned something real.

### ⚠️ Heads-up before you run it
- **File paths:** the data files now live in `data/`. Change the `read_csv` calls to `'data/Roughness_Data_cleaned.csv'` and so on, or you'll get *FileNotFoundError*.
- **A leftover cell:** the cell that builds `df_class` mixes the answer into the inputs. Delete it and use `df_X` in the "Full score" lines. Otherwise those cells fail with a *feature names* error.

---

# 🔧 Challenge 2: Knowledge Discovery on a Fine-Blanking Line

**The story:** A fine-blanking press cuts steel parts with a **punch**, which wears out and is replaced after about 1,500 strokes. You receive a raw export with cryptic column names (`sig_01`, `qc_02`…) and three plant documents. Your job: decode the data, clean it, and answer two questions.

- **Q1:** Can we *see* the punch wearing out in the signals?
- **Q2:** Can we *predict* whether a part is good from the signals?

You follow the **KDD process** (Knowledge Discovery in Databases): **Selection → Preprocessing → Transformation → Data Mining → Interpretation**. Real data projects follow this pattern, so it's worth remembering.

**The data and documents**

| File | What it is |
|---|---|
| `data/line_export.csv` | 4,601 rows, one per press stroke, with 19 coded columns |
| `data/material_properties.csv` | Strength and thickness of the 3 steel grades |
| `data/qc_second_batch.csv` | 460 more quality measurements that "arrive later" |
| `docs/01_Tooling_and_Maintenance_Log.docx` | Which signal is which, and when punches were changed |
| `docs/02_Material_Certificates.docx` | Force channels, and a warning that material affects force |
| `docs/03_Quality_Lab_Memo.docx` | Quality channels and the pass/fail rule |

### What the notebook does, step by step

**Step 0: look first.** Shape, types, first rows. Before any algorithm, learn what you have.

**Step 1: Selection, decoding the data.** You read the three documents and build a **data dictionary** (`rename_map`) that turns `sig_04` into `stripping_force_kN` and so on. Then you merge in the material table with `merge(..., how="left")`. A left merge keeps every stroke, even when no material matches.

**Step 2: Preprocessing, fixing the data.** The export contains deliberate mistakes, just like real data:

| Problem | How it was found | Fix |
|---|---|---|
| Material written as `dc04` or `DC04 ` | `value_counts()` showed extra categories | `.str.strip().str.upper()` |
| 1 duplicated stroke | `duplicated()` | `drop_duplicates()` |
| 5 impossible cutting forces (≤ 0) | A force can't be negative | Set to `NaN`, then drop those rows |
| 6 temperatures of `-99` | `-99` is a "sensor failed" code | Set to `NaN`, fill with the median |
| Quality empty for ~90% of strokes | By design: only every ~10th part is measured | Leave it; train only on measured parts |

**Step 3: Transformation, preparing for models.**
- **Stroke counter per punch.** `groupby("punch_id").cumcount() + 1` counts strokes within each punch's life. Wear resets when a punch is replaced, so the global stroke number is misleading.
- **Scaling** (`StandardScaler`) puts forces, vibration and frequency on the same scale.
- **PCA** squeezes four signals into a 2-D map you can plot.

**Step 4: Data Mining, finding patterns.**
- **4a: Plots.** Stripping force climbs as the punch wears, but cutting force mostly shows *material*, not wear. This is the trap the documents warn about.
- **4b: Clustering (K-means).** The algorithm finds 3 groups without being told anything. They turn out to match the **materials** more than the wear. A good reminder that clusters show whatever differs most in the data, not necessarily what you care about.
- **4c: Classification.** A logistic regression predicts good or bad parts from four signals.

**Step 4.5: Make it better.** The first model looks good: **93% accuracy**. But 88% of parts are good, so "always say OK" already scores **88%**. The confusion matrix shows the model catches only **7 of 17** bad parts. Three improvements are tried:

| Version | Bad parts caught (recall) | Precision | Accuracy |
|---|---|---|---|
| Baseline | 0.41 | 1.00 | 0.93 |
| A: `class_weight="balanced"` | 0.71 | 0.39 | 0.83 |
| B: more sensor channels | 0.65 | – | 0.84 |
| C: second QC batch, 919 parts | 0.72 | 0.46 | 0.86 |

There's a **trade-off**: catching more bad parts means more false alarms (lower precision). Which matters more depends on what a missed defect costs compared with a false alarm.

**Step 5: Interpretation.**
- One stroke (`4380`) has a stripping force of 145 kN, about 5 times normal. It's the **tool break** from the incident report.
- A maintenance threshold of **40 kN** is crossed by 330 strokes, from around stroke 360 to 430 of each punch's life onwards.
- Honest conclusion: the wear signal is real but noisy. The model isn't ready to make automatic decisions, so the next step is to gather more data.

**Step 6: open task.** You pick your own question. My notebook includes a z-score outlier detector, wear compared by material, and a simple linear model that predicts burr height from the stroke number (R² ≈ 0.55).

---


# 📓 My learning log

*What I did, what went wrong and what I'd tell a classmate. This part is written from my own experience.*

## What I did
- **Challenge 1:** I followed the task slides from raw signals to features, then compared three regression models and four classifiers. My own notes in the notebook show how I reasoned, for example that removing outliers and extracting features were the best next steps after seeing the raw plots, and that I picked features before scaling them.
- **Challenge 2:** I worked through the KDD steps and filled in the `# TODO` gaps. For the open task I chose three things: an outlier detector using z-scores, a comparison of wear across the three materials, and a simple linear model of burr height over the punch's life.


## What surprised me
- The **simplest model won** in Challenge 1: linear regression (R² 0.88) beat the random forest (0.80).
- In Challenge 2, the clusters matched the **material**, not the wear. The algorithm found the biggest difference in the data, not the one I cared about.
- Cutting force barely showed wear, but stripping force did. Reading the plant documents mattered as much as writing code.

## Tips for fellow students
- Read the task slides and the plant documents **before** coding. The answers to many "why" questions are in there.
- Write a sentence under each plot saying what you see. It makes the final discussion much easier.
- Start with a simple model and a baseline. Only try something fancy if the simple one is not enough.
- Don't be afraid of errors. Most of mine were typos, wrong paths or mismatched tables. Also, point them out to me if you identify them ;).


## 🤝 Questions or corrections?
If you spot a mistake or have a better idea, please open an **Issue** on GitHub or send a pull request.
