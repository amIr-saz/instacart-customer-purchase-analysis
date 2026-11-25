# instacart-customer-purchase-analysis
Customer Purchase Pattern Analysis and Recommendation System using PCA, SVD, and Linear Algebra.



# Instacart Customer Purchase Analysis

A data analysis project focused on discovering customer purchasing patterns, building product recommendation systems, and identifying potential sales opportunities using Linear Algebra techniques.

## Project Overview

This project analyzes historical customer purchase data from the **Instacart Market Basket Analysis** dataset.

The main objective is to use mathematical concepts and matrix decomposition techniques to understand customer behavior and discover meaningful relationships between products.

## Objectives

- Analyze customer purchasing patterns.
- Identify relationships between frequently purchased products.
- Reduce data dimensionality using PCA.
- Apply Singular Value Decomposition (SVD).
- Build a product recommendation system.
- Identify potential customers for different product departments.
- Evaluate recommendation performance using Precision@5.

## Dataset

**Instacart Market Basket Analysis**

Dataset source:
https://www.kaggle.com/competitions/instacart-market-basket-analysis/data

Main datasets:
- `orders.csv`
- `order_products__prior.csv`
- `order_products__train.csv`
- `products.csv`
- `departments.csv`
- `aisles.csv`

## Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- Linear Algebra
- Principal Component Analysis (PCA)
- Singular Value Decomposition (SVD)

## Project Workflow

1. Data Collection and Preprocessing
2. Customer-Product Matrix Construction
3. Covariance Matrix Analysis
4. Principal Component Analysis (PCA)
5. Singular Value Decomposition (SVD)
6. Product Recommendation System
7. Customer Similarity Analysis
8. Sales Opportunity Identification
9. Model Evaluation and Performance Comparison
10. Final Analysis and Business Recommendations

## Project Structure

```text
instacart-customer-purchase-analysis/
│
├── data/
│   └── README.md
│
├── notebooks/
│
├── src/
│
├── outputs/
│   ├── figures/
│   └── results/
│
├── reports/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Evaluation

The recommendation system will be evaluated using Precision@5 and compared against a popularity-based baseline.

Additional evaluation includes:
- SVD reconstruction error
- PCA explained variance
- Customer similarity analysis
- Sales opportunity evaluation

## Important Notes

- Training and evaluation data must remain separate.
- Future orders must not be used during training or recommendation generation.
- PCA and SVD calculations will be implemented using NumPy.
- Ready-made recommendation systems and PCA implementations will not replace the required mathematical calculations.

## Status

🚧 In Progress

---

**Course:** Linear Algebra  
**Project:** Practical Project 02
