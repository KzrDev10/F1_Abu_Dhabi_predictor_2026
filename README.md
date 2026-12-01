<div align="center">

# 🏎️ F1 Abu Dhabi Grand Prix 2026 Predictor

**A Learning-to-Rank (`XGBRanker`) machine learning pipeline predicting the full 22-car finishing order for the 2026 Formula 1 season finale at Yas Marina Circuit.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Learning--to--Rank-EB4034?style=for-the-badge)
![FastF1](https://img.shields.io/badge/Data-FastF1_API-E10600?style=for-the-badge&logo=f1&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Feature_Engineering-150458?style=for-the-badge&logo=pandas&logoColor=white)

<br />

![2026 Abu Dhabi GP Predicted Podium](assets/Predicted_podium.jpg)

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
