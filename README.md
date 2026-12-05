# Machine Learning Algorithms, Explained From Zero

A beginner friendly series of in depth articles on machine learning. It starts with **an Introduction to Machine Learning** (Day 0), then covers the classic supervised learning algorithms: **Linear Regression, Regularization, Logistic Regression, Decision Trees, Ensemble Learning, Random Forests, AdaBoost, Gradient Boosting, XGBoost, K-Nearest Neighbors, Naive Bayes and Support Vector Machines.**

Each algorithm article starts with a small story and a handful of data points you can check by hand. It then builds every piece of maths from scratch, writes the model in plain Python, and finally runs the full workflow on a real public dataset. **No maths or machine learning background is assumed.** Every symbol is explained the first time it appears, and every number in the text comes from code that was actually run.

---

## Who this is for

- New learners who want to understand *why* an algorithm works, not just how to call `.fit()`.
- Anyone preparing for data science or machine learning interviews. Most articles end with a "Questions you'll actually be asked" section.
- Teachers looking for worked examples with real output they can reuse in class.

You only need school level maths and a little Python.

---

## The topics

### 0. Introduction to Machine Learning

Start here if you are new. This article explains what machine learning is with simple stories and pictures, before any algorithm. It compares **writing rules by hand with learning rules from data** (a bank deciding loans, a spam filter), gives the **golden rule** for when ML is not the right tool, and explains why ML is everywhere right now. It then covers the **three types of learning** (supervised, unsupervised and reinforcement), the **ML workflow** from problem to prediction, how **AI, ML and deep learning** fit inside each other, **batch vs online learning**, **instance-based vs model-based** learning, and the main **challenges** (too little data, data that doesn't represent the real world, poor quality data, irrelevant features, overfitting and underfitting). It ends with a complete small example that predicts house prices, a one page list of important terms, and six questions to check yourself. On 20,000 made-up past loans, a model learns rules that a hand-written rule book misses: it approves a reliable freelancer that the fixed rules reject.

### 1. Linear Regression, Part 1: Building the Line From Zero

Linear regression predicts a **number** (a price, a salary, a temperature) by drawing the best straight line through the data. Part 1 follows Arjun, a pricing analyst at a used car marketplace, as he tries to price cars from their age. Using just 12 cars and one feature, it builds the cost function (Mean Squared Error) one problem at a time, then shows two ways to find the best line: **gradient descent** (walking downhill step by step) and the **Normal Equation** (jumping straight to the answer). Two full rounds of training are worked out by hand, and then you write your own linear regression in about a dozen lines of Python.

### 2. Linear Regression, Part 2: Making It Work on Real Data

Part 2 takes the same engine and makes it ready for real work. It adds **more features** (multiple linear regression) and explains why they must be scaled. It walks through the proper workflow: train/test split, avoiding data leakage, and testing on data the model has never seen. It explains the **metrics** (MSE, RMSE, MAE, R² and adjusted R²) in rupees rather than formulas, checks the **five assumptions** behind the method, and ends with **polynomial regression** for curved patterns. The full workflow runs on the California Housing dataset (20,640 rows). For Arjun's cars, adding engine size to age lifts R² from 0.47 to 0.84.

### 3. Regularization: Ridge, Lasso and Elastic Net

Regularization fixes two problems that look different but have the same cause: **weights that make no sense** (mileage getting a positive weight on car price) and **overfitting** (a model that aces training and fails on new data). The fix is one small change to the cost function: make the model pay for every unit of weight it uses. The article builds **Ridge** (L2), **Lasso** (L1) and **Elastic Net** (both) from Day 1's own cost function, explains bias and variance from zero, and codes Ridge and Lasso from scratch. On a real dataset of 392 cars, a 164 column polynomial model with no penalty misses by 4.36 km/l on new cars. All three penalties bring that down to about 1.21 km/l, and Lasso does it while switching off 141 of the 164 columns.

### 4. Logistic Regression Explained

Logistic regression answers **yes or no questions** (diabetic or not, spam or not, fraud or not) by predicting a probability. The article shows why a straight line fails at this, then introduces each piece in the order it is needed: the **sigmoid** that squashes any number into 0 to 1, **odds and log odds** that explain why the sigmoid is the right choice, **maximum likelihood** that defines a good model, **log loss** that turns that goal into a number, and **gradient descent** that finds the best weights. It finishes with decision boundaries and thresholds. Everything is first done by hand on five students, then on 768 real patients from the Pima Indians Diabetes dataset. Moving the threshold from 0.5 to 0.3 raises the share of diabetic patients caught from 50% to 80%.

### 5. Decision Trees Explained

A decision tree predicts the way a loan officer thinks: by asking **yes or no questions**, one at a time. The article shows why one straight line fails on rule shaped data ("credit above 680 AND debt below 36%"), then builds every piece from zero: **Gini impurity and entropy** to measure how mixed a group is, scoring every possible question, and growing the tree by repeating the same search. A complete tree is grown by hand on 12 loan applicants, and the same tree is written in about 30 lines of Python. It then covers **overfitting and pruning**, why trees are unstable, and **regression trees** for numbers. On 400 noisy loan applicants, an unlimited tree scores 78.3% on new cases, while a pruned tree with just three leaves scores 92.5%.

### 6. Ensemble Learning Explained

If one tree is unreliable, what happens when many models vote? The article names the two kinds of error, **bias and variance**, and shows why a crowd of models can beat any one of them, and when it can't (correlated mistakes). It then builds each family of ensembles in turn: **voting** between different algorithms, the **bootstrap** and **bagging**, **random forests**, **boosting** (worked by hand on eight houses) and **stacking**. A single unlimited tree on the noisy loan data scores 78.3%, while a bag of 200 such trees scores 90.8% without any pruning. The article ends with a race of every method on the Titanic passengers.

### 7. Random Forests Explained

A random forest is bagging with one change: at every split, each tree may only choose from a small random set of the features. The article grows a three tree forest **by hand** on 12 loan applicants, writes a complete forest with out of bag scoring in about 60 lines of NumPy that matches scikit-learn, and then goes through the settings that matter: **number of trees, max_features and leaf size**. It shows how **feature importance** can mislead (a column of random numbers ranks third), and uses permutation importance and partial dependence plots instead. On the noisy loan applicants, the forest scores 93.3% against 78.3% for a single tree, and on California Housing it cuts the error from 61.9k to about 49k.

### 8. Boosting and AdaBoost Explained

Averaging can't fix a mistake that every tree makes. **Boosting** trains simple models one after another, each focusing on what the previous ones got wrong. The article builds **AdaBoost** from zero: weak learners and stumps, weighted error, the vote weight α, and reweighting the rows. Three full rounds are worked by hand on ten loan applicants, where three one question stumps rebuild a "credit AND debt" rule that no single stump can express. It explains why the formulas work (the exponential loss), writes AdaBoost in about 40 lines of NumPy, and shows its weak spots: **noisy labels** and probabilities that are pushed close to 0.5. On 569 tumours, 300 boosted stumps reach 96.9%, where 300 averaged stumps stay at about 92%.

### 9. Gradient Boosting Explained

Gradient boosting trains each new tree to predict how far off the current predictions are (the **residuals**), and adds a small part of its answer. The article runs three rounds by hand on eight houses, shows where the word **"gradient"** comes from, and boosts ten loan applicants by hand on the **log odds** scale for classification. It writes the algorithm from scratch, then covers the **learning rate, number of trees and early stopping**, tree depth and subsampling, and the fast histogram versions. On California Housing it reaches a test error of 47.8k (45.6k with the histogram version), and on the Titanic it gives the most reliable probabilities of any model so far.

### 10. XGBoost Explained

XGBoost is gradient boosting with a few careful changes. The article explains each change and tests whether it really helps: using **slope and curvature** together (G and H), **penalties** on leaves (λ and γ) built into the objective, and the **gain formula** that scores every split. One split is scored by hand on ten loan applicants, and the core of XGBoost is written in about 50 lines that match the library. It then covers early stopping, tuning the penalties, **missing values** handled without filling them in, why the histogram method is about 20 times faster, and explaining a model with **SHAP values**. On the Titanic, the tuned model reaches 83.0% in cross validation.

### 11. K-Nearest Neighbors Explained

KNN learns nothing during training. It stores the data, and when a new case arrives, it finds the k most similar past cases and copies their answer. The article covers **Euclidean and Manhattan distance**, finds neighbours by hand for one new loan applicant, and shows why **scaling** is essential: on the same ten applicants, scaling changes the answer from approve to reject. It then covers **choosing k**, distance weighted votes, KNN for regression, and the **curse of dimensionality**, where adding 300 columns of noise drops accuracy on the tumours from 96.7% to 88.9%. Using only location, KNN predicts California house values with an error of 51.4k.

### 12. Naive Bayes Explained

Naive Bayes classifies by counting. The article starts from **Bayes' rule**, explains the **naive assumption** (features are independent within each class), and works a full example by hand on 14 tennis days. It fixes zero counts with **Laplace smoothing**, handles numbers with one **bell curve per class**, and writes the model from scratch using logs to avoid underflow. It shows exactly where the naive assumption causes problems: correlated features make the probabilities overconfident. A real **spam filter** trained on 5,572 text messages (SMS Spam Collection) reaches 98.7% accuracy and trains in about 3 milliseconds, with every word's effect on the decision visible.

### 13. Support Vector Machines Explained

When many lines separate two groups perfectly, which one should you trust? An SVM picks the line with the **widest possible street** between the groups. The article builds the geometry from scratch (dot products, lengths, distances), defines the **margin**, writes the optimisation problem, and opens up **Lagrange multipliers and the dual form** one step at a time. It then covers the **soft margin** and **hinge loss** for overlapping data, and the **kernel trick** for curved boundaries. On 569 real tumour biopsies (Wisconsin Breast Cancer dataset), a tuned RBF SVM reaches 98.2% test accuracy, catching 40 of 42 malignant cases with zero false alarms. The article closes with a side by side comparison with logistic regression.

---

## The articles

Read them in this order, starting with Day 0. Each article builds on the one before it and links back to it when it reuses an idea.

| Day | Topic | What it covers | Dataset | Code | Article |
|---|---|---|---|---|---|
| 0 | **Introduction to Machine Learning** | What ML is, rules vs learning from data, when not to use ML, the 3 types of learning, the ML workflow, AI vs ML vs deep learning, batch vs online, instance vs model based, the main challenges | Made-up loans (20,000 rows), 8 houses for a price example | [.py](introduction_to_ml_code.py) | [Read the article](https://shikharkumar13.github.io/Supervised-Learning-Algorithms/0.%20Introduction_to_Machine_Learning.html) |
| 1 | **Linear Regression, Part 1** | The straight line model, cost function, gradient descent, Normal Equation, training by hand, building it from scratch in Python | 12 used cars | [.py](linear_regression_part_1_code.py) | [Read the article](https://shikharkumar13.github.io/Supervised-Learning-Algorithms/1.%20Linear_Regression_Part_1.html) |
| 2 | **Linear Regression, Part 2** | Multiple features and scaling, train/test workflow, MSE, RMSE, MAE, R², adjusted R², the five assumptions, polynomial regression | California Housing (20,640 rows) | [.py](linear_regression_part_2_code.py) | [Read the article](https://shikharkumar13.github.io/Supervised-Learning-Algorithms/2.%20Linear_Regression_Part_2.html) |
| 3 | **Regularization** | Bias and variance, Ridge, Lasso and Elastic Net from scratch, fixing overfitting, tuning alpha with cross validation, how to choose | Auto MPG (392 cars) | [.py](regularization_code.py) | [Read the article](https://shikharkumar13.github.io/Supervised-Learning-Algorithms/3.%20Regularization_Ridge_Lasso.html) |
| 4 | **Logistic Regression** | Sigmoid, odds and log odds, maximum likelihood, log loss, gradient descent, decision boundary, thresholds, precision and recall | Pima Indians Diabetes (768 patients) | [.py](logistic_regression_code.py) | [Read the article](https://shikharkumar13.github.io/Supervised-Learning-Algorithms/4.%20Logistic_Regression.html) |
| 5 | **Decision Trees** | Gini impurity and entropy, choosing the best split, growing a tree by hand, decision boundaries, overfitting, pruning, regression trees | Titanic (891 passengers), California Housing, noisy loan applicants | [.py](decision_trees_code.py) | [Read the article](https://shikharkumar13.github.io/Supervised-Learning-Algorithms/Decision_Trees_Algorithm.html) |
| 6 | **Ensemble Learning** | Bias and variance, why combining models works, voting, the bootstrap, bagging, random forests, boosting, stacking and blending | Wisconsin Breast Cancer (569 tumours), Titanic | [.py](ensemble_learning_code.py) | [Read the article](https://shikharkumar13.github.io/Supervised-Learning-Algorithms/Ensemble_Learning_Explained.html) |
| 7 | **Random Forests** | A forest grown by hand, a forest from scratch, number of trees, max_features, leaf size, feature importance and its traps, partial dependence | Titanic, California Housing, Wisconsin Breast Cancer | [.py](random_forest_code.py) | [Read the article](https://shikharkumar13.github.io/Supervised-Learning-Algorithms/Random_Forest_Explained.html) |
| 8 | **Boosting and AdaBoost** | Weak learners and stumps, weighted error, vote weights, reweighting the rows, exponential loss, AdaBoost from scratch, noisy labels | Wisconsin Breast Cancer, Titanic | [.py](boosting_adaboost_code.py) | [Read the article](https://shikharkumar13.github.io/Supervised-Learning-Algorithms/Boosting_Adaboost_Algorithm.html) |
| 9 | **Gradient Boosting** | Residuals, learning rate, why it's called gradient boosting, log odds for classification, early stopping, depth and subsampling, histogram boosting | California Housing, Titanic | [.py](gradient_boosting_code.py) | [Read the article](https://shikharkumar13.github.io/Supervised-Learning-Algorithms/Gradient_Boosting_Algorithm.html) |
| 10 | **XGBoost** | Slope and curvature, penalties λ and γ, the gain formula by hand, XGBoost from scratch, early stopping, missing values, speed, SHAP values | Titanic, California Housing | [.py](xgboost_code.py) | [Read the article](https://shikharkumar13.github.io/Supervised-Learning-Algorithms/XGBoost_Explained.html) |
| 11 | **K-Nearest Neighbors** | Euclidean and Manhattan distance, why scaling matters, choosing k, distance weights, KNN regression, the curse of dimensionality, KD-trees | Wisconsin Breast Cancer, California Housing, Titanic | [.py](knn_code.py) | [Read the article](https://shikharkumar13.github.io/Supervised-Learning-Algorithms/KNN_explained.html) |
| 12 | **Naive Bayes** | Bayes' rule, the naive assumption, Laplace smoothing, Gaussian Naive Bayes, working in logs, overconfident probabilities, a spam filter | SMS Spam Collection (5,572 messages), Wisconsin Breast Cancer, Titanic | [.py](naive_bayes_code.py) | [Read the article](https://shikharkumar13.github.io/Supervised-Learning-Algorithms/Naive_Bayes_Algorithm.html) |
| 13 | **Support Vector Machines** | Margin and support vectors, the optimisation problem, Lagrange multipliers and the dual, soft margin, hinge loss, the kernel trick, tuning C and gamma | Wisconsin Breast Cancer (569 biopsies) | [.py](support_vector_machines_code.py) | [Read the article](https://shikharkumar13.github.io/Supervised-Learning-Algorithms/13.%20Support_Vector_Machines_Explained.html) |

---

## What makes these articles different

- **Every number is worked by hand first.** Before any library is used, the article does the calculation on a few data points you can check with a calculator.
- **Every piece of maths is built from zero.** Formulas are introduced one part at a time, each with a story, a picture or a number.
- **Real output, not made up output.** Every code block shows the exact output it produced.
- **Real datasets.** California Housing, Auto MPG, Pima Indians Diabetes, Wisconsin Breast Cancer, the Titanic passengers and the SMS Spam Collection, all public and widely used for practice.
- **Connected from one article to the next.** From Decision Trees onwards, the same examples come back again and again (the loan applicants, the tumours, the Titanic passengers, California Housing), so you can compare every model on the same data.
- **Honest about limits.** Each article has a section on when the method breaks, common beginner mistakes, and what the method cannot fix.
- **Light to read.** The articles show only the code that builds and tests the models. The code that draws the charts lives in the companion `.py` file, so the reading stays focused.

---

## The companion code files

Each article has one companion Python file that contains **every code block from the article, in order, including the code that draws each chart.** Each chart in the article names the block in the file that produced it.

| File | Article | Needs |
|---|---|---|
| `introduction_to_ml_code.py` | Introduction to Machine Learning | numpy, pandas, matplotlib, scikit-learn |
| `linear_regression_part_1_code.py` | Linear Regression, Part 1 | numpy, matplotlib, scikit-learn |
| `linear_regression_part_2_code.py` | Linear Regression, Part 2 | numpy, pandas, matplotlib, scikit-learn, scipy, statsmodels |
| `regularization_code.py` | Regularization | numpy, pandas, matplotlib, seaborn, scikit-learn |
| `logistic_regression_code.py` | Logistic Regression | numpy, pandas, matplotlib, scikit-learn |
| `decision_trees_code.py` | Decision Trees | numpy, pandas, matplotlib, scikit-learn |
| `ensemble_learning_code.py` | Ensemble Learning | numpy, pandas, matplotlib, scikit-learn |
| `random_forest_code.py` | Random Forests | numpy, pandas, matplotlib, scikit-learn |
| `boosting_adaboost_code.py` | Boosting and AdaBoost | numpy, pandas, matplotlib, scikit-learn |
| `gradient_boosting_code.py` | Gradient Boosting | numpy, pandas, matplotlib, scikit-learn |
| `xgboost_code.py` | XGBoost | numpy, pandas, matplotlib, scikit-learn, xgboost |
| `knn_code.py` | K-Nearest Neighbors | numpy, pandas, matplotlib, scikit-learn |
| `naive_bayes_code.py` | Naive Bayes | numpy, pandas, matplotlib, scikit-learn |
| `support_vector_machines_code.py` | Support Vector Machines | numpy, pandas, matplotlib, scikit-learn |

## Running the code

```bash
git clone <this-repo>
cd <this-repo>
pip install numpy pandas matplotlib seaborn scikit-learn scipy statsmodels xgboost
python introduction_to_ml_code.py
```

You can also run the files **cell by cell**: the `# %%` markers work in VS Code, PyCharm and Jupyter.

A few things to know:

- **Internet is needed the first time** for several datasets: California Housing (downloaded by scikit-learn, or read from a public URL in the tree articles), Auto MPG (downloaded by seaborn), and Pima Indians Diabetes, the Titanic passengers and the SMS Spam Collection (read from public URLs). The Wisconsin Breast Cancer and Iris datasets ship with scikit-learn, so they need no download. The Introduction to Machine Learning file makes its own small datasets, so it needs no download either.
- **Some files take a few minutes** because they run grid searches or repeated cross validation: regularization, random forests, AdaBoost, gradient boosting and XGBoost. The regularization file may print `ConvergenceWarning` messages; these are expected and do not change the results.
- **Timings will differ.** A few blocks in the tree articles print how long training took. Those numbers depend on your computer, so yours will not match the article exactly.
- Small differences in the last decimal place are possible across library versions.

## Repository layout

```
.
├── introduction_to_machine_learning.html
├── introduction_to_ml_code.py
├── linear_regression_part_1.html
├── linear_regression_part_1_code.py
├── linear_regression_part_2.html
├── linear_regression_part_2_code.py
├── regularization_ridge_lasso_elasticnet.html
├── regularization_code.py
├── logistic_regression_explained.html
├── logistic_regression_code.py
├── decision_trees_explained.html
├── decision_trees_code.py
├── ensemble_learning_explained.html
├── ensemble_learning_code.py
├── random_forest_explained.html
├── random_forest_code.py
├── boosting_adaboost_explained.html
├── boosting_adaboost_code.py
├── gradient_boosting_explained.html
├── gradient_boosting_code.py
├── xgboost_explained.html
├── xgboost_code.py
├── knn_explained.html
├── knn_code.py
├── naive_bayes_explained.html
├── naive_bayes_code.py
├── support_vector_machines_explained.html
├── support_vector_machines_code.py
└── README.md
```

## License

MIT.
