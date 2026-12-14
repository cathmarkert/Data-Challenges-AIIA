# ⚙️ Data Challenge 1: Predictive Quality

**Can we tell how rough a ground part is just by watching the machine's power?**

In cylindrical grinding, a wheel smooths a rotating workpiece. Measuring the roughness (**Ra**) afterwards takes extra time. Here we try to predict it from the **spindle power**, the power the machine draws while grinding. This is my solution to a data challenge from the RWTH AIIA Summer School.

## 📂 What's in here

| File | What it is |
|---|---|
| `FINAL_Data_Challenge_1_..._cleaned.ipynb` | The solution notebook |
| `01_Data Challenge_1_Predictive Quality.pdf` | The task slides |
| `Spindle_Power_Features_cleaned.csv` | 37 summary numbers for each of 168 workpieces |
| `Roughness_Data_cleaned.csv` | The measured roughness, `Ra0`, of each workpiece |
| `Spindle_Power_Grinding_data.txt` | Download link for the raw signals, which are too large for GitHub |

## 🔍 What happens in the code

### 1. Look at the raw signals
`pd.read_csv` loads a table with 14,241 rows and 220 columns. Each column is one grinding run: the power, recorded over time. The code plots the first five runs, then their maximum, minimum and standard deviation.

*Why?* Always look at your data first. Noisy or unusual signals can mislead a model.

### 2. Load the features
Thousands of measurements per run are too much for a small dataset. So each signal is summarised by **features** such as its mean, maximum and variance. These were already calculated with the TSFEL library.

### 3. Join features and roughness
`pd.merge(features_dataframe, res, on='Index')` matches each workpiece's features with its roughness, using its ID. Scatter plots then show how maximum, mean and standard deviation relate to `Ra0`.

### 4. Predict the roughness number (regression)
1. **Separate** the inputs (`df_X`) from the answer (`df_Y`).
2. **Split** the data: 80% to learn from, 20% to test.
3. **Select features:** `mrmr_regression` picks 10 that are informative without repeating each other too much. It only sees the training data, so the test stays fair.
4. **Scale** the features so they have comparable ranges.
5. **Train** the models. `GridSearchCV` tries combinations of settings and keeps the best one.

| Model | The idea | Test R² |
|---|---|---|
| Linear regression | Fit a weighted sum of the features | 0.88 |
| Random forest | Average many decision trees | 0.80 |
| Random forest, tuned | The same, with better settings | 0.81 |
| SVR | Fit a curve that tolerates small errors | 0.85 |
| SVR, tuned | The same, with better settings | 0.87 |

**R²** shows how much of the variation in roughness the model explains. 1 is perfect. Here, the simplest model did best.

Only linear regression and the first random forest use the scaled features. SVR is sensitive to scale, so it's worth scaling its inputs too.

### 5. Predict a roughness class (classification)
The roughness values are divided into four classes. Equal-width ranges give very uneven groups (one has a single part), so **quartiles** are used: `pd.qcut` puts about a quarter of the parts in each. Then four models are tried.


## 🚀 How to run it

```bash
git clone https://github.com/cathmarkert/Data-Challenges-AIIA.git
cd Data-Challenges-AIIA
pip install notebook pandas numpy matplotlib seaborn scikit-learn mrmr_selection
jupyter notebook
```

