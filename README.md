# Machine Learning Algorithms, Explained From Zero

A beginner friendly series of in depth articles on the classic supervised learning algorithms: **Linear Regression, Regularization, Logistic Regression and Support Vector Machines.**

Each article starts with a small story and a handful of data points you can check by hand. It then builds every piece of maths from scratch, writes the model in plain Python, and finally runs the full workflow on a real public dataset. **No maths or machine learning background is assumed.** Every symbol is explained the first time it appears, and every number in the text comes from code that was actually run.

---

## Who this is for

- New learners who want to understand *why* an algorithm works, not just how to call `.fit()`.
- Anyone preparing for data science or machine learning interviews. Most articles end with a "Questions you'll actually be asked" section.
- Teachers looking for worked examples with real output they can reuse in class.

You only need school level maths and a little Python.

---

## The topics

### 1. Linear Regression, Part 1: Building the Line From Zero

Linear regression predicts a **number** (a price, a salary, a temperature) by drawing the best straight line through the data. Part 1 follows Arjun, a pricing analyst at a used car marketplace, as he tries to price cars from their age. Using just 12 cars and one feature, it builds the cost function (Mean Squared Error) one problem at a time, then shows two ways to find the best line: **gradient descent** (walking downhill step by step) and the **Normal Equation** (jumping straight to the answer). Two full rounds of training are worked out by hand, and then you write your own linear regression in about a dozen lines of Python.

### 2. Linear Regression, Part 2: Making It Work on Real Data

Part 2 takes the same engine and makes it ready for real work. It adds **more features** (multiple linear regression) and explains why they must be scaled. It walks through the proper workflow: train/test split, avoiding data leakage, and testing on data the model has never seen. It explains the **metrics** (MSE, RMSE, MAE, R² and adjusted R²) in rupees rather than formulas, checks the **five assumptions** behind the method, and ends with **polynomial regression** for curved patterns. The full workflow runs on the California Housing dataset (20,640 rows). For Arjun's cars, adding engine size to age lifts R² from 0.47 to 0.84.

### 3. Regularization: Ridge, Lasso and Elastic Net

Regularization fixes two problems that look different but have the same cause: **weights that make no sense** (mileage getting a positive weight on car price) and **overfitting** (a model that aces training and fails on new data). The fix is one small change to the cost function: make the model pay for every unit of weight it uses. The article builds **Ridge** (L2), **Lasso** (L1) and **Elastic Net** (both) from Article 1's own cost function, explains bias and variance from zero, and codes Ridge and Lasso from scratch. On a real dataset of 392 cars, a 164 column polynomial model with no penalty misses by 4.36 km/l on new cars. All three penalties bring that down to about 1.21 km/l, and Lasso does it while switching off 141 of the 164 columns.

### 4. Logistic Regression Explained

Logistic regression answers **yes or no questions** (diabetic or not, spam or not, fraud or not) by predicting a probability. The article shows why a straight line fails at this, then introduces each piece in the order it is needed: the **sigmoid** that squashes any number into 0 to 1, **odds and log odds** that explain why the sigmoid is the right choice, **maximum likelihood** that defines a good model, **log loss** that turns that goal into a number, and **gradient descent** that finds the best weights. It finishes with decision boundaries and thresholds. Everything is first done by hand on five students, then on 768 real patients from the Pima Indians Diabetes dataset. Moving the threshold from 0.5 to 0.3 raises the share of diabetic patients caught from 50% to 80%.

### 5. Support Vector Machines Explained

When many lines separate two groups perfectly, which one should you trust? An SVM picks the line with the **widest possible street** between the groups. The article builds the geometry from scratch (dot products, lengths, distances), defines the **margin**, writes the optimisation problem, and opens up **Lagrange multipliers and the dual form** one step at a time. It then covers the **soft margin** and **hinge loss** for overlapping data, and the **kernel trick** for curved boundaries. On 569 real tumour biopsies (Wisconsin Breast Cancer dataset), a tuned RBF SVM reaches 98.2% test accuracy, catching 40 of 42 malignant cases with zero false alarms. The article closes with a side by side comparison with logistic regression.

---

## The articles

Read them in this order. Each article builds on the one before it and links back to it when it reuses an idea.

| # | Topic | What it covers | Dataset | Code | Article |
|---|---|---|---|---|---|
| 1 | **Linear Regression, Part 1** | The straight line model, cost function, gradient descent, Normal Equation, training by hand, building it from scratch in Python | 12 used cars | [.py](linear_regression_part_1_code.py) | [Read the article](https://shikharkumar13.github.io/Supervised-Learning-Algorithms/1.%20Linear_Regression_Part_1.html) |
| 2 | **Linear Regression, Part 2** | Multiple features and scaling, train/test workflow, MSE, RMSE, MAE, R², adjusted R², the five assumptions, polynomial regression | California Housing (20,640 rows) | [.py](linear_regression_part_2_code.py) | [Read the article](https://shikharkumar13.github.io/Supervised-Learning-Algorithms/2.%20Linear_Regression_Part_2.html) |
| 3 | **Regularization** | Bias and variance, Ridge, Lasso and Elastic Net from scratch, fixing overfitting, tuning alpha with cross validation, how to choose | Auto MPG (392 cars) | [.py](regularization_code.py) | [Read the article](https://shikharkumar13.github.io/Supervised-Learning-Algorithms/3.%20Regularization_Ridge_Lasso.html) |
| 4 | **Logistic Regression** | Sigmoid, odds and log odds, maximum likelihood, log loss, gradient descent, decision boundary, thresholds, precision and recall | Pima Indians Diabetes (768 patients) | [.py](logistic_regression_code.py) | [Read the article](https://shikharkumar13.github.io/Supervised-Learning-Algorithms/4.%20Logistic_Regression.html) |
| 5 | **Support Vector Machines** | Margin and support vectors, the optimisation problem, Lagrange multipliers and the dual, soft margin, hinge loss, the kernel trick, tuning C and gamma | Wisconsin Breast Cancer (569 biopsies) | [.py](support_vector_machines_code.py) | [Read the article](https://shikharkumar13.github.io/Supervised-Learning-Algorithms/5.%20Support_Vector_Machines_Explained.html) |

> **To add the links:** replace each `ADD_URL_HERE` with the article's URL. If you host the HTML files in this repo, enable [GitHub Pages](https://pages.github.com/) (Settings, Pages, deploy from branch root) and the links will look like `https://<username>.github.io/<repo-name>/linear_regression_part_1.html`. GitHub does not render raw HTML from the file view, so Pages is what lets readers open them in the browser.

---

## What makes these articles different

- **Every number is worked by hand first.** Before any library is used, the article does the calculation on a few data points you can check with a calculator.
- **Every piece of maths is built from zero.** Formulas are introduced one part at a time, each with a story, a picture or a number.
- **Real output, not made up output.** Every code block shows the exact output it produced.
- **Real datasets.** California Housing, Auto MPG, Pima Indians Diabetes and Wisconsin Breast Cancer, all public and widely used for practice.
- **Honest about limits.** Each article has a section on when the method breaks, common beginner mistakes, and what the method cannot fix.
- **Light to read.** The articles show only the code that builds and tests the models. The code that draws the charts lives in the companion `.py` file, so the reading stays focused.

---

## The companion code files

Each article has one companion Python file that contains **every code block from the article, in order, including the code that draws each chart.** Each chart in the article names the block in the file that produced it.

| File | Article | Needs |
|---|---|---|
| `linear_regression_part_1_code.py` | Linear Regression, Part 1 | numpy, matplotlib, scikit-learn |
| `linear_regression_part_2_code.py` | Linear Regression, Part 2 | numpy, pandas, matplotlib, scikit-learn, scipy, statsmodels |
| `regularization_code.py` | Regularization | numpy, pandas, matplotlib, seaborn, scikit-learn |
| `logistic_regression_code.py` | Logistic Regression | numpy, pandas, matplotlib, scikit-learn |
| `support_vector_machines_code.py` | Support Vector Machines | numpy, pandas, matplotlib, scikit-learn |

## Running the code

```bash
git clone <this-repo>
cd <this-repo>
pip install numpy pandas matplotlib seaborn scikit-learn scipy statsmodels
python linear_regression_part_1_code.py
```

You can also run the files **cell by cell**: the `# %%` markers work in VS Code, PyCharm and Jupyter.

A few things to know:

- **Internet is needed the first time** for three datasets: California Housing (downloaded by scikit-learn, then cached), Auto MPG (downloaded by seaborn) and Pima Indians Diabetes (read from a public URL). The Wisconsin Breast Cancer dataset ships with scikit-learn, so it needs no download.
- **The regularization file takes a few minutes** because it runs grid searches with cross validation. It may print `ConvergenceWarning` messages; these are expected and do not change the results.
- Small differences in the last decimal place are possible across library versions.

## Repository layout

```
.
├── linear_regression_part_1.html
├── linear_regression_part_1_code.py
├── linear_regression_part_2.html
├── linear_regression_part_2_code.py
├── regularization_ridge_lasso_elasticnet.html
├── regularization_code.py
├── logistic_regression_explained.html
├── logistic_regression_code.py
├── support_vector_machines_explained.html
├── support_vector_machines_code.py
└── README.md
```

## License

MIT.
