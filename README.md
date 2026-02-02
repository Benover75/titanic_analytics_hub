# 🚢 Titanic Precision Analytics Hub

A modern, high-performance web dashboard for Titanic survival prediction and historical data analysis. Built with **Python**, **Gradio**, and **Scikit-Learn**.

![Dashboard Status](https://img.shields.io/badge/Status-Complete-success)
![Python Version](https://img.shields.io/badge/Python-3.8%2B-blue)
![Framework](https://img.shields.io/badge/Framework-Gradio-ff4b4b)

## 🌟 Key Features

*   **🔮 Multi-Model Prediction**: Choose between Random Forest, Logistic Regression, and Gradient Boosting models.
*   **🧠 Advanced Feature Engineering**: Leverages Titles (Mr/Mrs/Master) and Family Size for higher precision.
*   **📊 Interactive Data Exploration**: Real-time filtering and visualization of passenger demographics using Plotly.
*   **📈 Model Benchmarking**: Side-by-side performance comparison of different machine learning algorithms.
*   **🤖 Architecture Visualization**: Interactive Decision Tree explorer to understand model logic.
*   **💾 Data Portability**: Export fully processed and engineered datasets to CSV directly from the UI.
*   **🎨 Premium UI**: Modern "Soft" theme with Inter typography and responsive tabbed layout.

## 🚀 Getting Started

### Prerequisites

*   Python 3.8 or higher
*   Pip (Python package manager)

### Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/Benover75/titanic_analytics_hub.git
    cd titanic_analytics_hub
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Train the models** (optional):
    ```bash
    python src/model.py
    ```

### Usage

Run the dashboard and open the local URL provided in your browser:
```bash
python src/dashboard.py
```

## 📂 Project Structure

*   `src/dashboard.py`: Main Gradio web application.
*   `src/model.py`: Script for training and saving ML models.
*   `src/preprocess.py`: Data cleaning and advanced feature engineering.
*   `src/predict.py`: Unified interface for multi-model inference.
*   `data/`: Directory for input datasets.

## 🛠️ Tech Stack

*   **UI/UX**: [Gradio](https://gradio.app/)
*   **Inference**: [Scikit-Learn](https://scikit-learn.org/)
*   **Visualization**: [Plotly](https://plotly.com/) & [Matplotlib](https://matplotlib.org/)
*   **Data Ops**: [Pandas](https://pandas.pydata.org/) & [Joblib](https://joblib.readthedocs.io/)

---
*Created with ❤️ for the Titanic Data Science community.*
