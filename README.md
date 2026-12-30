<div align="center">

# 🏎️ F1 Abu Dhabi Grand Prix 2026 Predictor

**A Learning-to-Rank (`XGBRanker`) machine learning pipeline predicting the full 22-car finishing order for the 2026 Formula 1 season finale at Yas Marina Circuit.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Learning--to--Rank-EB4034?style=for-the-badge)
![FastF1](https://img.shields.io/badge/Data-FastF1_API-E10600?style=for-the-badge&logo=f1&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Feature_Engineering-150458?style=for-the-badge&logo=pandas&logoColor=white)

<br />

![2026 Abu Dhabi GP Predicted Podium](predicted_podium.jpg)

[Predictions](#-2026-abu-dhabi-gp-predictions) •
[Architecture](#-pipeline-architecture) •
[Model & Diagnostics](#-model-design--diagnostics) •
[Quick Start](#-quick-start) •
[Roadmap](#-roadmap)

</div>

---

## 🎯 Why Learning-to-Rank?

Standard regression treats each driver's finishing position independently, which can predict multiple drivers finishing P1 or ignore relative field strength. This project reframes F1 race prediction as a **listwise Learning-to-Rank** problem:

* Every historical race is grouped as a single query (`qid = Race_ID`).
* Target relevance is inverted (`23 - ClassifiedPosition`, so P1 = `22` and P22 = `1`).
* `XGBRanker` optimizes **`rank:ndcg`**, prioritizing accurate ordering at the top of the grid (podium and points-paying positions) over midfield noise.

---

## 🏆 2026 Abu Dhabi GP Predictions

> [!NOTE]
> **Pre-Qualifying Baseline:** `GridPosition` currently uses each driver's 5-race rolling qualifying average. Once Q3 concludes on **December 5, 2026**, swap in the official starting grid to generate final race-day predictions.

### Predicted Top 10

| Pos | Driver | Team | Avg Grid (L5) | Rolling Form (L5) | Rank Score |
| :-: | :--- | :--- | :-: | :-: | :-: |
| 🥇 **1** | **Kimi Antonelli** | Mercedes | 3.4 | 3.2 | `0.0434` |
| 🥈 **2** | **Lando Norris** | McLaren | 4.6 | 3.4 | `0.0396` |
| 🥉 **3** | **Max Verstappen** | Red Bull Racing | 6.0 | 1.6 | `-0.1327` |
| **4** | Charles Leclerc | Ferrari | 6.6 | 5.2 | `-0.1587` |
| **5** | Lewis Hamilton | Ferrari | 8.0 | 5.6 | `-0.1643` |
| **6** | George Russell | Mercedes | 7.2 | 7.2 | `-0.1643` |
| **7** | Isack Hadjar | Red Bull Racing | 8.2 | 8.6 | `-0.1643` |
| **8** | Liam Lawson | Racing Bulls | 9.8 | 8.8 | `-0.2140` |
| **9** | Oscar Piastri | McLaren | 10.4 | 6.8 | `-0.2140` |
| **10** | Pierre Gasly | Alpine | 9.8 | 11.4 | `-0.2310` |

<details>
<summary><b>📊 Expand Full 22-Car Predicted Grid (P11 – P22)</b></summary>

<br />

| Pos | Driver | Team | Avg Grid (L5) | Rolling Form (L5) | Rank Score |
| :-: | :--- | :--- | :-: | :-: | :-: |
| **11** | Franco Colapinto | Alpine | 13.6 | 15.6 | `-0.2310` |
| **12** | Carlos Sainz | Williams | 15.2 | 14.2 | `-0.2310` |
| **13** | Gabriel Bortoleto | Audi | 16.0 | 14.2 | `-0.2310` |
| **14** | Nico Hulkenberg | Audi | 9.4 | 10.8 | `-0.2310` |
| **15** | Oliver Bearman | Haas F1 Team | 13.2 | 17.2 | `-0.2310` |
| **16** | Rafael Camara | Haas F1 Team | 13.0 | 18.0 | `-0.2310` |
| **17** | Lance Stroll | Aston Martin | 19.8 | 19.6 | `-0.2310` |
| **18** | Valtteri Bottas | Cadillac | 18.8 | 20.6 | `-0.2310` |
| **19** | Fernando Alonso | Aston Martin | 15.0 | 17.0 | `-0.2310` |
| **20** | Arvid Lindblad | Racing Bulls | 10.8 | 16.4 | `-0.2310` |
| **21** | Sergio Perez | Cadillac | 18.6 | 18.4 | `-0.2310` |
| **22** | Alexander Albon | Williams | 14.4 | 16.6 | `-0.2310` |

</details>

---

## 🔄 Pipeline Architecture

```mermaid
flowchart LR
    A[FastF1 API] --> B[2014–2025 Abu Dhabi History]
    A --> C[2026 Completed Season Rounds]
    B --> D[Chronological Merge & Cleaning]
    C --> D
    D --> E["Feature Engineering<br/>(Grid, Shifted 5-Race Form, One-Hot Encoding)"]
    E --> F["Temporal Split<br/>(Validate on Last 2 Rounds of 2026)"]
    F --> G["XGBRanker (rank:ndcg)<br/>Grouped by qid = Race_ID"]
    G --> H[2026 Abu Dhabi 22-Car Ranking]

```


## 🧠 Model Design & Diagnostics

### Feature Engineering (83 Features)
* **`GridPosition`:** Starting grid slot (DNFs / missing values imputed to `22`).
* **`Rolling_Avg_Pos`:** Driver's 5-race rolling average finish, strictly computed with `.shift(1)` inside `groupby('DriverId')` to eliminate target leakage.
* **`Is_Abu_Dhabi`:** Binary circuit flag distinguishing Yas Marina historical runs from other 2026 rounds.
* **Categorical Encodings:** One-hot encoded `TeamName` and `DriverId` covering historical constructors and the expanded 22-car 2026 grid (including Audi and Cadillac).

### Training Configuration & Validation
| Parameter / Metric | Value | Notes |
| :--- | :--- | :--- |
| **Objective** | `rank:ndcg` | Optimizes top-heavy ranking accuracy |
| **Trees / Depth** | `n_estimators=100`, `max_depth=2` | Shallow trees to curb overfitting on small race counts |
| **Learning Rate** | `0.003` | Conservative step size |
| **Validation Split** | Last 2 completed 2026 rounds | Strict chronological holdout (no random shuffling) |
| **Validation `NDCG@32`** | **`0.8978`** | Peaked at `0.9113` on iteration 0 |

### Candid Model Analysis
* **Grid Dominance:** `GridPosition` accounts for **~79%** of feature importance, with `Rolling_Avg_Pos` contributing **~6%**—reflecting how strongly qualifying dictates track position at Yas Marina.
* **Midfield Tie Scores:** Drivers from P10–P22 currently share a `-0.2310` score because shallow trees (`max_depth=2`) with low learning rate split primarily on top-10 grid thresholds. Adding continuous pace features (qualifying gap to pole, long-run FP2 pace, tire degradation) is the main lever to separate the midfield.

---

## 📁 Repository Structure

```text
F1_Abu_Dhabi_predictor_2026/
├──predicted_podium.jpg             # Podium forecast banner
├── Historical_race_data_extraction.py   # Pulls 2014–2025 Abu Dhabi GP results via FastF1
├── Current_2026_race_data_extraction.py # Pulls all completed 2026 season race results
├── Qualifying_data.py                   # Script stub for Dec 5 qualifying ingestion
├── Abu_Dhabi.ipynb                      # Preprocessing, XGBRanker training & inference
├── .gitignore                           # Excludes .venv, f1_cache, and local CSVs
└── README.md

```
## 🏁 2026 Abu Dhabi Grand Prix: Prediction vs. Reality

![Predicted vs. Actual Podium](assets/correct_podium.png)

### Model Highlights (Top 10)
- **Top-10 Points Accuracy:** **9 / 10** actual points scorers predicted inside the Top 10 (only missing Oliver Bearman in P10).
- **Podium Accuracy:** **2 / 3** podium finishers called (Max Verstappen and Andrea Kimi Antonelli).
- **Top-10 MAE:** **2.70 positions** (beat the Top-10 qualifying baseline of **3.40**).
- **Broke Away from Qualifying:** Correctly predicted pole-sitter Isack Hadjar would fade from P1 to **P7** (finished **P8**), and kept Arvid Lindblad (qualified P9, Lap-1 DNF) outside the Top 10.

### Predicted vs. Actual Classification (Top 10)

| Driver | Team | Grid | Predicted | Actual | Error |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Kimi Antonelli** | Mercedes | P2 | P1 | **P3** | -2 |
| **Lando Norris** | McLaren | P7 | P2 | **P5*** | -3 |
| **Max Verstappen** | Red Bull Racing | P4 | P3 | **P1** | +2 |
| **Charles Leclerc** | Ferrari | P8 | P4 | **P7** | -3 |
| **Lewis Hamilton** | Ferrari | P6 | P5 | **P6** | -1 |
| **George Russell** | Mercedes | P3 | P6 | **P4** | +2 |
| **Isack Hadjar** | Red Bull Racing | P1 | P7 | **P8** | -1 |
| **Liam Lawson** | Racing Bulls | P10 | P8 | **P13*** | -5 |
| **Oscar Piastri** | McLaren | P5 | P9 | **P2** | +7 |
| **Pierre Gasly** | Alpine | P11 | P10 | **P9** | +1 |

*\*Lando Norris and Liam Lawson both received post-race 5-second time penalties. Norris crossed the line P4 before dropping to P5. Oliver Bearman (Haas, qualified P14) claimed the final points position in **P10**.*

### Actual Race Podium (Official Results)
1. 🥇 **Max Verstappen** — Red Bull Racing (`1:27:36.635`, Started P4)
2. 🥈 **Oscar Piastri** — McLaren (`+1.672s`, Started P5)
3. 🥉 **Kimi Antonelli** — Mercedes (`+2.315s`, Started P2)

### Key Takeaways & Iteration Notes
- **Why the v1.1 Update Mattered:** An earlier baseline run leaned too heavily on single-lap qualifying position and buried Max Verstappen at P5. Rebalancing the features to properly weight historical Yas Marina dominance (5 prior wins) and late-season form pushed Verstappen onto the predicted podium (P3) and pulled Hadjar down to P7—aligning much closer to Sunday's reality.
- **Biggest Outlier:** **Oscar Piastri** (Predicted P9 → Actual P2, `7` positions error). McLaren gambled on a bold one-stop strategy (Soft → Medium), while Verstappen ran a two-stop (Soft → Medium → Soft) to overtake him on Lap 57.
- **Next Steps for v2:** Incorporate race-stint tire degradation and live strategy-sensitivity features so strong top-5 qualifiers aren't under-ranked.
