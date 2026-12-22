# Space Weather & Satellite Solar Array Telemetry Analytics (May 2024)

An end-to-end, reproducible data science, machine learning, and statistical validation project analyzing Low Earth Orbit (LEO) satellite solar array telemetry alongside GOES/OMNI 5-minute space weather observations during May 2024 (including the May 10–12 G5 geomagnetic superstorm).

## Project Structure

```text
.
├── Final_Project.ipynb          # Complete executable end-to-end notebook
├── cleaned_dataset.csv          # Cleaned & temporally merged dataset (38,876 x 30)
├── final_features.csv           # Selected causal feature matrix + target (38,785 x 21)
├── presentation_summary.md      # Executive presentation & Technical Decision Log
├── README.md                    # Project overview and setup instructions
├── requirements.txt             # Python dependencies
├── data/raw/                    # Original raw CSV and Excel datasets
├── src/
│   ├── pipeline.py              # Reusable data cleaning, FE, modeling & stats module
│   └── build_notebook.py        # Programmatic notebook builder
├── trained_models/              # Serialized models (.joblib)
└── figures/                     # Saved publication-quality diagnostic plots
```

## Key Results

| Model | Device | Train Time (s) | Inference Time (s) | Test MAE (W) | Test RMSE (W) | Test $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Best)** | CPU | 21.17 | 0.0432 | **0.1293** | **0.2269** | **0.98960** |
| **XGBoost (`hist`)** | CPU | 14.74 | 0.0211 | 0.1302 | 0.2343 | 0.98891 |
| **Random Forest** | CPU | 61.05 | 0.1781 | 0.1659 | 0.3798 | 0.97085 |
| **Linear Regression (Baseline)** | CPU | 0.03 | 0.0064 | 0.2451 | 0.5027 | 0.94893 |

- **Statistical Validation**: LightGBM reduces test MAE by **0.1159 W (47.27%)** over Linear Regression (95% Bootstrap CI: `[0.1058, 0.1260] W`, Paired Wilcoxon $p = 3.19 \times 10^{-305}$, Cohen's $d = 0.282$).
- **Bonus Investigation (Space Weather vs. Solar Power)**: **No statistically or practically meaningful relationship** was found between May 2024 space weather activity and sunlit solar power generation (Quiet mean: `4.4270 W` vs. Intense Storm mean: `4.4275 W`; $\Delta = +0.00056\text{ W}$ / $+0.013\%$, Mann-Whitney $U$ $p = 0.9665$, Cohen's $d = 0.0018$).

## How to Reproduce

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace Final_Project.ipynb
```

GPU acceleration is automatically detected via `detect_device()` in `src/pipeline.py` and used for XGBoost/LightGBM when a CUDA GPU is available; otherwise the pipeline falls back cleanly to multi-core CPU.
