# AI SCI 210 Final Project - Diabetes Prediction

I used 21 CDC health indicators to predict whether a person has diabetes or prediabetes, and to see whether chronic conditions or lifestyle indicators carry more of that signal. The [data](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators) is the CDC Diabetes Health Indicators dataset from the UC Irvine Machine Learning Repository (BRFSS 2014).

[Video](https://drive.google.com/file/d/1-dboCKTdm4ZE9ra2yE4tSO3m-6CilL1Z/view?usp=sharing)

## The Question

Can these indicators predict diabetes or prediabetes better than a baseline that only knows the class rate, and do chronic conditions or lifestyle indicators contribute more?

## Data Exploration and Preprocessing

The loaded table has **253,680** people and **21** features, with no missing values. The UCI abstract describes three classes and 35 features. The file I actually used is binary: `Diabetes_binary` is 0 for no diabetes and 1 for prediabetes or diabetes.

The classes are unbalanced:

| Class | Count | Share |
| --- | ---: | ---: |
| No diabetes (0) | 218,334 | 86.1% |
| Prediabetes or diabetes (1) | 35,346 | 13.9% |

I split the data 70% train / 15% validation / 15% test, stratified on the label, with `random_state=0`. Features were standardized with a `StandardScaler` fit on the training split only.

Most features are yes/no survey answers. A few are ordered scales: BMI, general health (1–5), days of poor mental or physical health in the past month, age group (1–13), education (1–6), and income (1–8).

## Initial Modeling

I compared four classifiers to a `DummyClassifier` that always predicts the training class rate (`strategy="prior"`). Metrics are log loss (lower is better), ROC AUC, and average precision. Average precision for the baseline equals the positive rate, about 0.139.

Validation scores before tuning:

| Model | Log loss | AUC | Average precision |
| --- | ---: | ---: | ---: |
| Baseline | 0.404 | 0.500 | 0.139 |
| Logistic regression | 0.321 | 0.819 | 0.400 |
| Decision tree (default) | 7.233 | 0.598 | 0.191 |
| Random forest (default) | 0.434 | 0.797 | 0.367 |
| Neural network `(16, 4)` | 0.314 | 0.827 | 0.426 |

Logistic regression and the small neural network already beat the baseline on every metric. The default tree did not: an unlimited tree memorized the training set and produced badly calibrated probabilities, which is why its log loss is so high. The default forest ranked cases better than chance (AUC 0.797) but its probabilities were worse than the class-rate baseline (log loss 0.434 vs 0.404). The validation ROC is in `plots/Initial ROC Curve.png`.

## Model Tuning

I tuned on the validation split and left logistic regression at `LogisticRegression(max_iter=500, random_state=0)`. For the other three models I kept the setting that won on log loss. When the scores disagreed, I still preferred log loss, because the default tree showed that a higher AUC can come with unusable probabilities.

**Decision tree.** Switching the split criterion to `log_loss` barely helped until I capped depth. `max_depth=5` brought log loss down from 7.23 to 0.329. Depth 10 scored a slightly higher AUC (0.805 vs 0.800) and average precision (0.390 vs 0.370), but its log loss was worse (0.427), so I kept depth 5: `DecisionTreeClassifier(criterion="log_loss", max_depth=5, random_state=0)`.

**Random forest.** Limiting depth helped all three metrics. Depth 15 was best on every one of them; depth 20 started to slip. Chosen model: `RandomForestClassifier(criterion="log_loss", max_depth=15, random_state=0)` (validation log loss 0.315, AUC 0.825, average precision 0.426).

**Neural network.** Width, depth, and `alpha` all landed in a narrow band. The best of the six was the original `(16, 4)` network with a little more regularization: `MLPClassifier(hidden_layer_sizes=(16, 4), max_iter=500, alpha=0.01, early_stopping=True, random_state=0)` (validation log loss 0.314, AUC 0.828, average precision 0.431).

## Results

I refit the chosen models on the training split and scored them once on the held-out test split.

| Model | Log loss | AUC | Average precision |
| --- | ---: | ---: | ---: |
| Baseline | 0.404 | 0.500 | 0.139 |
| Logistic regression | 0.319 | 0.823 | 0.410 |
| Decision tree | 0.325 | 0.807 | 0.384 |
| Random forest | 0.313 | 0.828 | 0.434 |
| Neural network | **0.311** | **0.831** | **0.437** |

The neural network is the best model on all three test metrics. The forest is close behind, and the depth-limited tree is no longer the outlier it was before tuning. Every tuned model beats the baseline by a wide margin on ranking (AUC about 0.81–0.83 versus 0.50) and on average precision (about 0.38–0.44 versus 0.14).

Average precision is still well below 1. The positive class is only 13.9% of the data, so a strong ranking does not mean most people flagged as high risk actually have diabetes. Plots of the test ROC and the three metrics are in `plots/Test ROC Curve.png`, `plots/test_log_loss.png`, `plots/test_auc.png`, and `plots/test_avg_prec.png`.

## Feature Strength

I measured each feature with permutation importance on the test set: shuffle that column 10 times and record how much log loss rises (`scoring="neg_log_loss"`, `random_state=0`). A larger mean is a stronger predictor. The full table is `results/feature_importance.csv`.

The same five features lead every model. Order shifts slightly, but the set does not.

| Rank | Logistic regression | Decision tree | Random forest | Neural network |
| --- | --- | --- | --- | --- |
| 1 | GenHlth (0.037) | GenHlth (0.045) | GenHlth (0.027) | GenHlth (0.035) |
| 2 | BMI (0.019) | HighBP (0.023) | BMI (0.020) | BMI (0.022) |
| 3 | HighBP (0.014) | BMI (0.018) | Age (0.014) | Age (0.019) |
| 4 | Age (0.013) | Age (0.012) | HighBP (0.013) | HighBP (0.011) |
| 5 | HighChol (0.009) | HighChol (0.006) | HighChol (0.008) | HighChol (0.008) |

The depth-5 tree uses only those five. Every other feature has importance 0 for that model. On the neural network, the next features are much smaller: cholesterol check (0.004), income (0.002), heavy alcohol use (0.002), heart disease or attack (0.002), and sex (0.002).

I grouped the indicators this way:

- **Chronic conditions:** high blood pressure, high cholesterol, stroke, heart disease or heart attack, difficulty walking.
- **Overall health:** general, mental, and physical health.
- **Lifestyle:** BMI, smoking, physical activity, fruit, vegetables, heavy alcohol use.
- **Demographics and access:** age, sex, education, income, cholesterol check, healthcare coverage, skipping care because of cost.

General health is the strongest single feature, and it is a broad self-rating rather than one behavior. Of the other four leaders, age cannot be changed. High blood pressure, high cholesterol, and BMI can be managed, at least in part. The lifestyle questions that look most like daily habits — smoking, physical activity, fruit, and vegetables — sit near zero once the top features are known. Heavy drinking is the only one of those habits with a small, consistent signal.

So the model does beat the baseline, and the signal is concentrated in overall health plus a few clinical and body-size indicators. It is not spread across the lifestyle checklist. The features a person could most realistically change, among those the model actually uses, are BMI, blood pressure, and cholesterol.
