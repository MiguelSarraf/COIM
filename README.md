# COIM

Constrain Operator for Inferential Models is a simple tool for pre and pos processing of data to eliminate redunduncy in datasets caused by dependency rules between the variables/columns.

# Status

![PyPI - Version](https://img.shields.io/pypi/v/COIM)
![PyPI - License](https://img.shields.io/pypi/l/COIM)
![PyPI - Status](https://img.shields.io/pypi/status/COIM)
![GitHub commits since tagged version](https://img.shields.io/github/commits-since/MiguelSarraf/COIM/v0.0.3)
![GitHub milestone details](https://img.shields.io/github/milestones/progress-percent/MiguelSarraf/COIM/2)
![PyPI - Downloads](https://img.shields.io/pypi/dm/COIM)
![GitHub repo size](https://img.shields.io/github/repo-size/MiguelSarraf/COIM)
![Static Badge](https://img.shields.io/badge/pytest-100%25-green)

## Usage

### Worked example: predicting Iris petal measurements

Run [the complete example](examples/iris_regression.py) from the project root
in a Python 3.10+ virtual environment:

```sh
python -m pip install -e . scikit-learn
python examples/iris_regression.py
```

The example uses the [Iris dataset bundled with scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html).
The original measurements are in centimetres. Suppose a report needs petal
length and width in both centimetres and millimetres. We derive the two
millimetre columns and register a `MulScalar` rule for each conversion.

The operator applies rules in the order you pass them to `add_rule`.
Use `labels` to name the encoded columns and `precision` to set the tolerance
for validating each rule (default `1e-10`). Call `encode_dataframe` before
fitting and `decode_dataframe` on the predictions and their errors.

We reserve every fifth flower for testing (30 of 150 rows). On the other
120 rows, we fit a line per target using sepal length as the predictor and
Python's `statistics.linear_regression`. The baseline fits all four targets.
COIM encodes the training targets into two columns, then decodes predictions
and training residual root mean square errors back into both units.

| Held-out mean absolute error | Direct | COIM |
| --- | ---: | ---: |
| Petal length (cm) | 0.8218 | 0.8218 |
| Petal width (cm) | 0.4228 | 0.4228 |

The two unit conversions halve the number of fits while preserving the
predictions. Ordinary least squares already scales linearly with the target,
so we expect equal accuracy here. COIM also checks the conversion rules
before fitting and keeps the reported units consistent when decoding.
The training residual errors describe fit quality, not prediction intervals.

## Available constrains

1. "add_scalar":
	- $a+K=b$
	- base_variable = a
	- target_variable = b
	- constant = K
1. "mul_scalar":
	- $a*K=b$
	- base_variable = a
	- target_variable = b
	- constant = K
1. "const_sum":
	- $\sum W_i\cdot a_i=K$
	- variables = $[a_1, a_2, \cdots, a_n]$
	- reference_variable = $a_j$
	- constant_sum = K
	- weights = $[W_1, W_2, \cdots, W_n]$ or $W$ if $W_1=W_2= \cdots= W_n$ or fixed value $W$ if weights do not differ between columns
1. "custom_func":
	- to be used when none of the above is applicable and you have to develop your own functions to operate the dataframe
	- variables : list of the variables to be used
	- _validate\_function_: Function to assert if the received dataframe follows the given constrain.
	- _format\_function_: Write a string that describes the constrain equation.
	- _encode\_dataframe_: Create the new custom columns in the dataframe.
	- _decode\_dataframe_: Restore the original columns in the dataframe and calculate the propagated errors.


## Future additions

In the foreseeable future, some new constrains will be implemented, those are:

1. Variable sum
1. Constant and variable products
1. Conditionals

## Theoretical foundation

All of the worked out mathematics for the developed constrains can be found at the [calculations pdf](calculations.pdf)