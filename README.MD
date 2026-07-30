# Large-Scale Customer Segmentation with PySpark

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PySpark](https://img.shields.io/badge/PySpark-MLlib-E25A1C?logo=apachespark&logoColor=white)](https://spark.apache.org/docs/latest/ml-guide.html)
[![Jupyter](https://img.shields.io/badge/Notebook-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)](customer-segmentation-pyspark.ipynb)

A large-scale multiclass machine-learning project that uses PySpark MLlib to classify two million customer records into **Low Value**, **Medium Value** and **High Value** segments. The notebook compares linear, tree-based, bagging and boosting approaches and evaluates their performance with accuracy, weighted F1 scores and confusion matrices.

> **Important:** This is a tabular classification project, not text classification. The dataset source and label-generation procedure are not documented in the notebook and should be added before the results are treated as independently reproducible.

## Project objective

Customer segmentation helps organisations group customers by behavioural and commercial characteristics. This project investigates how accurately several distributed machine-learning models can predict an existing customer-value segment from demographic and behavioural features.

### Input features

| Feature | Type | Description |
|---|---|---|
| `age` | Integer | Customer age |
| `annual_income` | Integer | Annual income |
| `spending_score` | Integer | Customer spending score |
| `years_as_customer` | Integer | Length of customer relationship |
| `number_of_purchases` | Integer | Number of purchases |

### Target

`customer_segment` contains three classes:

- Low Value
- Medium Value
- High Value

## Dataset profile

The saved notebook run contains **2,000,000 records** and no missing values.

| Segment | Records | Share |
|---|---:|---:|
| Low Value | 1,008,881 | 50.44% |
| Medium Value | 505,248 | 25.26% |
| High Value | 485,871 | 24.29% |
| **Total** | **2,000,000** | **100%** |

### Numerical ranges

| Feature | Minimum | Maximum | Mean |
|---|---:|---:|---:|
| Age | 18 | 69 | 43.48 |
| Annual income | 20,000 | 149,999 | 85,001.72 |
| Spending score | 1 | 99 | 50.05 |
| Years as customer | 1 | 19 | 9.99 |
| Number of purchases | 1 | 49 | 25.02 |

The data is split reproducibly into:

- **Training:** 1,400,225 records (70%)
- **Testing:** 599,775 records (30%)

## Machine-learning workflow

```mermaid
flowchart LR
    A["Customer records"] --> B["Schema and null checks"]
    B --> C["StringIndexer"]
    C --> D["VectorAssembler"]
    D --> E["70/30 split"]
    E --> F["Five classifiers"]
    F --> G["Accuracy, F1 and confusion matrices"]
```

The notebook:

1. Loads the CSV into a Spark DataFrame.
2. Examines the schema, target classes, descriptive statistics and null values.
3. Converts the string target into a numeric label using `StringIndexer`.
4. Combines five numerical predictors using `VectorAssembler`.
5. Creates a reproducible 70/30 training and test split.
6. Trains five multiclass classification approaches.
7. Compares accuracy, weighted F1 and confusion matrices.

## Models

### Decision Tree

Provides an interpretable rule-based baseline by recursively splitting the numerical feature space.

### Logistic Regression with One-vs-Rest

Trains one binary Logistic Regression classifier per segment and selects the class with the strongest score.

### Multinomial Logistic Regression

Models all three classes directly using a multinomial objective.

### Random Forest

Uses bagging to combine 100 decision trees, improving stability over a single tree.

### Gradient-Boosted Trees with One-vs-Rest

Applies binary gradient-boosted classifiers through a One-vs-Rest strategy to support the three target classes.

## Saved-run results

| Model | Accuracy | Weighted F1 |
|---|---:|---:|
| Logistic Regression — One-vs-Rest | **1.0000** | **1.0000** |
| Multinomial Logistic Regression | **1.0000** | **1.0000** |
| Decision Tree | 0.9900 | 0.9900 |
| Random Forest — Bagging | 0.9799 | 0.9796 |
| Gradient-Boosted Trees — One-vs-Rest | 0.9799 | 0.9796 |

Both Logistic Regression approaches produced perfect predictions on the saved test split. The Decision Tree misclassified 6,006 Medium Value customers as High Value, while its other test predictions were correct. Random Forest and Gradient-Boosted Trees made errors primarily on the Medium Value class.

## Result-validation warning

Perfect test performance is unusual for genuine customer-behaviour data. The result may be valid if the target segments were generated deterministically from the same five features, but it could also indicate an overly simple synthetic task or target leakage.

Before treating the results as evidence of real-world generalisation, the project should establish:

- The dataset’s original source and licence
- Whether the two million records are real, simulated or synthetically generated
- The exact business rules used to assign `customer_segment`
- Whether any input feature directly determines the target
- Whether duplicate or near-duplicate customers occur across the random split
- Performance under cross-validation and temporal or grouped holdout testing

The table above therefore reports the notebook’s recorded experimental results, not validated production performance.

## Technology

- Python
- Apache Spark
- PySpark SQL and MLlib
- Pandas
- Scikit-learn
- Matplotlib and Seaborn
- Google Colab

## Repository contents

```text
.
├── README.md
└── customer-segmentation-pyspark.ipynb
```

## Running the notebook

1. Open the notebook in Google Colab.
2. Upload the customer-segmentation CSV.
3. Update the CSV path in the data-loading cell:

```python
df = spark.read.csv(
    "/content/customer_segmentation_dataset.csv",
    inferSchema=True,
    header=True
)
```

4. Run the cells in order.
5. Allow additional memory and execution time for the two-million-row dataset.

The final notebook cell contains an environment-specific HTML-export path. Update or remove it before running the notebook under a different filename.

## Limitations

- Dataset provenance and licensing are not documented.
- Segment-generation rules are unknown.
- The majority class represents approximately half of the data.
- Models are evaluated on one random split.
- Weighted F1 can conceal weaker minority-class performance.
- There is no hyperparameter search or cross-validation.
- Logistic Regression is trained without an explicit feature-scaling stage.
- Model coefficients and tree feature importances are not analysed.
- The notebook does not evaluate deployment latency, memory use or model monitoring.

## Recommended improvements

1. Document and cite the dataset source and licence.
2. Explain how the three customer segments were constructed.
3. Detect duplicate and near-duplicate records before splitting.
4. Move indexing and feature preparation into fitted Spark pipelines.
5. Add a StandardScaler stage for linear models.
6. Report macro F1 and per-class precision and recall.
7. Add stratified or cross-validated model selection.
8. Analyse Logistic Regression coefficients and tree feature importances.
9. Compare against a majority-class baseline.
10. Test the model on an independently generated or real customer dataset.

## Responsible use

Customer-value labels can influence marketing access, service levels, discounts and commercial decisions. A deployed system should be tested for disparate effects across demographic groups, accompanied by human oversight and restricted from making consequential decisions without appropriate governance.
