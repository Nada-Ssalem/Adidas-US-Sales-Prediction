# 👟 Adidas US Sales Prediction Project

This project focuses on analyzing **Adidas US Sales** data and building a Machine Learning Regression model to predict total sales (`total_sales`). The prediction is based on key operational features such as geographical region, product type, selling method, and price per unit.

---

## 📊 Dataset Overview
The dataset contains structured sales records for Adidas products across the United States. The primary features used for training the model include:
* `region`: The geographical sales region.
* `product`: The category of the product (e.g., footwear, apparel).
* `price_per_unit`: The unit price for each product.
* `sales_method`: The distribution channel used (Online, In-Store, Outlet).
* **Target Variable:** `total_sales` (The total revenue generated from a transaction).

---

## 🛠️ Project Workflow

### 1. Exploratory Data Analysis & Cleaning
* Checked the overall structure, missing values, and duplicate records.
* Dropped unnecessary identifier columns (such as `sales_id` and `retailer_id`) to prevent model confusion.
* Handled and filtered out extreme **Outliers** to guarantee data consistency and model stability.

### 2. Data Preprocessing
* Applied **One-Hot Encoding** using `pd.get_dummies()` to seamlessly transform categorical variables (`region`, `product`, `sales_method`) into numerical representations.
* Properly split the processed dataset into training and testing sets (**80% Train**, **20% Test**) using `train_test_split` to ensure unbiased validation.

### 3. Model Training & Optimization
* Initially experimented with Linear Regression as a baseline.
* Implemented a **Random Forest Regressor** to handle the non-linear, complex relationships within the retail dataset using optimized hyperparameters:
  * `n_estimators=100`
  * `max_depth=10`
  * `random_state=42`

---

## 📈 Final Evaluation Results

After fine-tuning the pipeline and training the optimized Random Forest model, it achieved exceptional performance:

| Evaluation Metric | Score / Value | Interpretation |
| :--- | :---: | :--- |
| **R² Score** | **99.68%** | The model explains 99.68% of the variance in total sales, providing near-perfect predictions. |
| **Mean Absolute Error (MAE)** | **303.98** | On average, the model's predictions deviate by only ~304 units from the actual sales value. |

---

## 🚀 How to Run the Project

1. Install the required standard data science libraries:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn