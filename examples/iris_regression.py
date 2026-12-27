"""Predict Iris petal measurements in two units from sepal length."""

from statistics import linear_regression

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

from COIM import ConstrainOperator
from COIM.constraints import MulScalar


def fit_and_predict(x_train, y_train, x_test):
    """Fit one least-squares line per target and report training residual RMSE."""
    predictions = pd.DataFrame(index=x_test.index)
    errors = {}
    for name, values in y_train.items():
        slope, intercept = linear_regression(x_train, values)
        predictions[name] = slope * x_test + intercept
        residuals = values - (slope * x_train + intercept)
        errors[name] = np.sqrt((residuals**2).mean())
    return predictions, pd.DataFrame([errors])


def main():
    iris = load_iris(as_frame=True).data
    x = iris["sepal length (cm)"]
    targets = pd.DataFrame(index=x.index)
    operator = ConstrainOperator()

    # The original measurements are in cm. Simulate a report requiring both units.
    for dimension in ("length", "width"):
        cm, mm = f"{dimension}_cm", f"{dimension}_mm"
        targets[cm] = iris[f"petal {dimension} (cm)"]
        targets[mm] = 10 * targets[cm]
        operator.add_rule(MulScalar(cm, mm, constant=10, labels=[dimension]))

    # Hold out every fifth row so that all three species appear in both sets.
    test = iris.index % 5 == 0
    train = targets.loc[~test]
    encoded = operator.encode_dataframe(train)
    baseline, baseline_errors = fit_and_predict(x[~test], train, x[test])
    predictions, errors = fit_and_predict(x[~test], encoded, x[test])
    decoded, decoded_errors = operator.decode_dataframe(predictions, errors)

    # Both the predictions and the residual scales should match the four-fit model.
    np.testing.assert_allclose(decoded[targets.columns], baseline)
    np.testing.assert_allclose(decoded_errors[targets.columns], baseline_errors)
    print(f"Regression fits: {train.shape[1]} direct, {encoded.shape[1]} with COIM")
    print("Held-out mean absolute error:")
    actual = targets.loc[test]
    for name in targets:
        direct = (baseline[name] - actual[name]).abs().mean()
        constrained = (decoded[name] - actual[name]).abs().mean()
        print(f"{name}: {direct:.4f} direct, {constrained:.4f} with COIM")


if __name__ == "__main__":
    main()
