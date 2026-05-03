# F1 Podium Finish Prediction Project 🏎️

### Project Overview
This project aims to build a machine learning system to predict whether a Formula 1 driver will finish on the **Podium (Top 3)** based on historical race data, qualifying results, and technical performance metrics using **FastF1** and **PyCaret**.

### Project Framing

#### 1. Goal
*   **Current Solutions:** Manual expert analysis or simple statistical betting odds.
*   **ML Task:** Binary Classification (IsPodium: 1 or 0).

#### 2. ART appling to the data
**Available:** Data pulled and cached locally to handle API limits.
**Representative:** Covers multiple seasons, tracks, and weather conditions.
**Trust:** Sourced directly from official F1 systems.

#### 2. Success & Failure Criteria
**Success:**
* The model successfully predicts a "Podium" finish.
* Achieving a performance level that take the trust of investors. 

**Failure:**
* The model predictions are inconsistent or no better than a Dummy classifier.
* The model  fails convincing investors to rely on it for real-world actions.

#### 3. Model Explainability (SHAP)
We use SHAP values to understand the "Race DNA" and what drives the model's decisions:
*   **TeamName_Red Bull Racing:** 
*   **TeamPitSpeed:** Average time of the team changing Tyers.
*   **MaxSpeed:** 
#### 4. Data Quantity & Quality
*   **Dataset:** Extracted data from 2020-2024 seasons using FastF1 API.
*   **Dataset** has 12 Features and 1196 Observations.

#### 5. Feature Engineering
*   **IsPodium:** Creating a new column called `IsPodium` using `ClassifiedPosition` column.