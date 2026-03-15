# 🎮 Steam Video Game Recommendation System

A scalable, end-to-end Machine Learning pipeline for generating personalized video game recommendations using **Spark MLlib** and **Collaborative Filtering**.

---

## 🚀 Overview

This project builds a recommendation engine capable of processing millions of user interactions from the Steam platform. It uses the **Alternating Least Squares (ALS)** algorithm to learn user preferences (latent factors) and predicts the likelihood of a user enjoying a game they haven't played yet.

### Key Features:
*   **Scalable Ingestion**: Handles 2GB+ raw CSV data by converting it to high-performance **Parquet** format.
*   **Deep Personalization**: Uses Matrix Factorization to capture complex user-game relationships.
*   **MLOps Lifecycle**: 
    *   **Tracking**: Full experiment tracking with **MLflow**.
    *   **Data Versioning**: Data lineage managed via **DVC**.
    *   **Serving**: Real-time inference through a **FastAPI** REST endpoint.
*   **Infrastructure**: Cross-platform support (Windows/wsl) with optimized Spark configurations.

---

## 🏗️ Architecture

```mermaid
graph TD
    A[Raw Data: CSV/JSON] -->|Ingestion| B[Golden Dataset: Parquet]
    B -->|Training| C[ALS Model: Spark MLlib]
    C -->|Tracking| D[MLflow Dashboard]
    C -->|Serialization| E[Model Weights: Parquet]
    E -->|Inference| F[FastAPI Server]
    F -->|Request| G[User Recommendations]
```

---

## 🛠️ Setup & Installation

### Prerequisites:
*   **OS**: WSL2 (Ubuntu 22.04+) recommended for stability.
*   **Spark**: Apache Spark 3.x/4.x.
*   **Java**: OpenJDK 17+.

### Installation:
1.  **Clone the Repo**:
    ```bash
    git clone <repo-url>
    cd Lab_Activity_6
    ```
2.  **Setup Virtual Environment (WSL)**:
    ```bash
    python3 -m venv .wsl_venv
    source .wsl_venv/bin/activate
    pip install pyspark mlflow pandas fastapi uvicorn
    ```

---

## 🏃 Usage

### 1. Data Ingestion
Converts the raw 2GB `recommendations.csv` into a clean, partitioned Parquet format.
```bash
python src/ingestion.py
```

### 2. Model Training
Trains the ALS algorithm on the full dataset (Rank 20) and logs to MLflow.
```bash
python src/train.py
```

### 3. Model Evaluation
Calculates the **RMSE (Root-Mean-Square Error)** of the model on unseen data.
```bash
python evaluation.py
```

### 4. Real-Time Serving
Launch the FastAPI server to serve recommendations on port 8000.
```bash
python serving/main.py
```
**Endpoint Example:**
`GET http://localhost:8000/api/v1/recommend/{user_id}`

---

## 📊 Performance & Experiments

| Experiment | Dataset Size | Rank | RMSE | Status |
| :--- | :--- | :--- | :--- | :--- |
| Sample Run | 100k Rows | 10 | 0.1027 | ✅ Success |
| Full Training | 2GB Dataset | 20 | 0.3593 | ✅ Success |

*You can view the full history by running `mlflow ui` and visiting `http://localhost:5000`.*

---

## 📂 Project Structure
*   `src/`: Core logic (Ingestion, Training, Inference).
*   `serving/`: FastAPI application.
*   `data/`: Raw and processed datasets (DVC managed).
*   `models/`: Serialized model weights.
*   `infra/`: Terraform files for cloud deployment (future).
