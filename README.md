# The AgriTech Executive Challenge

Optimizing harvest yields, subsidy allocation, and policy strategy in Nigerian agriculture.

Third Semester capstone, AltSchool of Data Science (Tinyuka 2025), by Sangolade Fisayo Habeebat.

## The brief

I played a data science consultant for a task force made up of the Federal Ministry of Agriculture and Rural Development (FMARD) and an AgriTech venture fund. They wanted to know where to put the money, how to catch bad data before it breaks a model, how to hand out subsidies fairly, and how far a yield forecast can be trusted when pricing risk.

Every task in the notebook has the working code followed by a plain-English writeup for the decision-makers.

## Dataset

`nigeria_agricultural_dataset.csv`: 15,000 farm records across six regions, 16 columns (crop type, farm size, soil, rainfall, temperature, fertilizer, irrigation, disease, pests, subsidy status, yield, market price). Missing values are handled inside each task instead of being dropped up front.

## What's inside

| Task | What I did | Main finding |
|------|-----------|--------------|
| 1. Market intelligence and segmentation | Crop price ranking; K-Means on farm size, rainfall and yield | Cocoa and Oil Palm sell for about 3x what staple crops do per ton. The biggest farm group (8,795 farms) has low rainfall and low yield together, which is worth an irrigation pilot. |
| 2. Bad data and prediction pipeline | Isolation Forest on farm size; one scikit-learn Pipeline (impute, encode, scale, Random Forest) | 149 farms flagged for audit (largest 240 ha). Yield model: MAE 3.43 t/ha, R² about 0.24, built with no data leakage. |
| 3. Risk-aware subsidy allocation | Random Forest classifier, confusion matrix, precision vs recall | The model finds no real signal (precision and recall about 0.20, the same as the base rate). Use it as decision support only. Recall matters more than precision for food security. |
| 4. Stability and financial risk | 5-fold cross-validation, regional check, error converted to Naira | MAE is stable across folds (std 0.049), but about ₦728,600 per hectare of uncertainty is too wide to price crop insurance on yet. |

## Honest limitations

- K-Means includes yield as an input, so the rainfall and yield link is a pattern to test, not proof.
- The regional MAE table is a fit check, not a holdout test. A held-out-region test is the next step.
- The subsidy model drops rows with missing values (about 6,500 of 15,000 kept), and pest status is blank on about 4 in 10 farms.
- The Naira figure multiplies the error by the average price across all crops, so treat it as a rough size, not a price tag.

## How to Run

```bash
git clone https://github.com/<FisayoSangolade>/nigeria-agritech-yield-and-subsidy-analysis.git
cd nigeria-agritech-yield-and-subsidy-analysis
pip install -r requirements.txt
jupyter notebook AgriTech_Executive_Challenge.ipynb
```

Keep `nigeria_agricultural_dataset.csv` in the same folder as the notebook. Results may differ slightly between scikit-learn versions.

On Windows, if you see a joblib warning about physical cores, it is harmless. To silence it, add `import os; os.environ["LOKY_MAX_CPU_COUNT"] = "4"` at the top of the first cell.

## Tools

Python, pandas, NumPy, matplotlib, scikit-learn.
