# BJT Q-Point Optimizer: Machine Learning Component Selection

## 📌 Project Overview
This project applies machine learning to automate the component selection process for Bipolar Junction Transistor (BJT) circuits. Specifically, it predicts the optimal Collector Resistor ($R_C$) and Base Resistor ($R_B$) values required to establish a stable Quiescent Point (Q-Point) in a fixed-bias configuration.

## ⚙️ The Engineering Challenge
Predicting both $R_C$ and $R_B$ simultaneously with a single model yields low accuracy due to the diverging scales and mathematical dependencies of the two resistors based on Kirchhoff's Voltage Law (KVL). 

**The Solution:** A dual-model architecture. By isolating the regression tasks and training two separate Random Forest models, the system achieves **99% accuracy**.

## 🛠️ Project Structure
* `data_generator.py`: Generates synthetic circuit datasets using standard KVL formulas.
* `model_training.py`: Trains the initial separated Random Forest models on a 5,000-row dataset.
* `model_optimization.py`: Scales the dataset to 50,000 rows and performs hyperparameter tuning (e.g., `n_estimators`) to ensure robust predictions.
* `BJT_QPoint_RandomForest.ipynb`: The main presentation notebook detailing the data generation, the model architecture pivot, and the final accuracy results.

## 🚀 How to Run Locally
1. Clone this repository.
2. Ensure you have Python installed along with `pandas` and `scikit-learn`.
3. The dataset `bjt_circuit_data.csv` is included, so no absolute paths are required.
4. Open and run `BJT_QPoint_RandomForest.ipynb` in your preferred Jupyter environment (like VS Code) to view the full analysis.