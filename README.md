# Heart Disease Prediction with KNN

Classifies patients as healthy or with heart disease from 13 medical features, using the k-nearest neighbors algorithm and scikit-learn.

## Method

1. Clean the data: 303 rows, 1 duplicate removed.
2. Split: 80% training (241 patients), 20% test (61 patients), keeping the class proportions.
3. Standardize the features. KNN relies on distances, so a feature with large values, such as cholesterol, would otherwise dominate.
4. Choose k with 5-fold cross-validation, on the training set only.
5. Evaluate once on the test set.

The scaler is part of the pipeline, so it never sees validation or test data. This avoids data leakage.

## Results

| | Value |
|---|---|
| Baseline (always the majority class) | 54.1% |
| Selected k | 35 |
| Cross-validation accuracy | 83.4% |
| Test accuracy | 80.3% |
| Recall on patients with disease | 61% |

![Choice of k](results/choix_k.png)
![Confusion matrix](results/matrice_confusion.png)

The recall is the main weakness: the model misses 11 of the 28 patients with disease in the test set. In a medical setting this matters more than overall accuracy. The test set is also small, so these figures can vary noticeably with another split.

## About the labels

In this version of the dataset, `target = 1` appears to mean *healthy*. Patients in class 1 are younger, reach a higher heart rate and have less exercise-induced angina (14% against 55%). The code uses this reading.

## How to run it

```bash
pip install -r requirements.txt
python heart_knn.py
```

This is a learning project, not a medical tool.

## Data

`data/heart.csv`, derived from the UCI Heart Disease dataset (Cleveland).

## Author

Lina Mbarek, Computer Science student at ISIMG, [LinkedIn](https://www.linkedin.com/in/lina-mbarek-824173386)
