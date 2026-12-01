# Student Marks Predictor

A machine learning project that predicts a student's **math score** from their reading score, writing score and background details. It compares two regression models, Linear Regression and Random Forest, and reports which one predicts better.

## Results

| Model | R² Score | MAE (marks) |
|---|---|---|
| **Linear Regression** | **0.88** | **4.21** |
| Random Forest Regressor | 0.85 | 4.74 |

- **R² (0.88):** the model explains about 88% of the variation in math scores.
- **MAE (4.21):** on average, predictions are off by about 4 marks.
- Linear Regression performed best on this dataset.

## Dataset

Students Performance in Exam (Kaggle), file `StudentsPerformance.csv`.

| Type | Columns |
|---|---|
| Inputs (features) | gender, race/ethnicity, parental level of education, lunch, test preparation course, reading score, writing score |
| Output (target) | math score |

## How It Works

1. **Load the data** with Pandas.
2. **Encode text columns.** Models only understand numbers, so categories like `gender` and `lunch` are turned into 0/1 columns using one-hot encoding (`pd.get_dummies`).
3. **Separate inputs and target.** `X` holds all columns except `math score`, and `y` holds `math score`.
4. **Split the data.** 80% is used for training and 20% is kept aside for testing (`random_state=42` makes the split repeatable).
5. **Train two models** on the training data:
   - *Linear Regression* learns a weighted formula that adds up the inputs to estimate the math score.
   - *Random Forest* builds many decision trees and averages their predictions.
6. **Predict and evaluate.** Each model predicts scores for the unseen test data. The predictions are compared with the real scores using R² and MAE.

## Tech Stack

Python, Pandas, scikit-learn, Google Colab

## How to Run

1. Clone this repository or download the files.
2. Install the libraries:
   ```bash
   pip install pandas scikit-learn
   ```
3. Keep `StudentsPerformance.csv` in the same folder as the notebook, or update the path in `read_csv`.
4. Run the notebook, or run this code:

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

df = pd.read_csv("StudentsPerformance.csv")
df = pd.get_dummies(df, drop_first=True)

X = df.drop("math score", axis=1)
y = df["math score"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

for model in [LinearRegression(), RandomForestRegressor(random_state=42)]:
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(type(model).__name__,
          "R2:", round(r2_score(y_test, pred), 2),
          "MAE:", round(mean_absolute_error(y_test, pred), 2))
```

## What I Learned

- How to prepare data for machine learning, including encoding categories and train/test splitting
- How regression models predict a number
- How to judge a model with R² and MAE
- That a simple model can beat a complex one on a small dataset

## Future Improvements

- Try more models, such as Ridge Regression or Gradient Boosting
- Use cross-validation for more reliable scores
- Add charts of actual vs predicted scores
- Build a small web app where a user enters scores and gets a prediction

## Author

**Suchi Upadhyay**
B.Sc. Data Science & AI, JSPM University, Pune
[GitHub](https://github.com/Suchiwebdevx) | [LinkedIn](https://www.linkedin.com/in/suchi-upadhayay-6278b3422)
