import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    RobustScaler,
    FunctionTransformer,
    OrdinalEncoder,
    OneHotEncoder,
    MinMaxScaler,
    PolynomialFeatures,
)
from category_encoders import BinaryEncoder


def build_preprocessor():
    num_log_cols   = ["Kilometers_Driven", "Engine", "Power"]
    num_other_cols = ["Mileage", "Seats", "Car_Age"]
    ordinal_cols   = ["Owner_Type"]
    onehot_cols    = ["Location", "Fuel_Type", "Transmission", "Brand"]
    binary_cols    = ["Model"]

    num_log_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log",     FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler",  RobustScaler()),
        ("poly",    PolynomialFeatures(degree=2, include_bias=False)),
    ])

    num_other_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  RobustScaler()),
        ("poly",    PolynomialFeatures(degree=2, include_bias=False)),
    ])

    owner_order = ["Fourth & Above", "Third", "Second", "First"]
    ordinal_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=[owner_order],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
        ("scaler",  MinMaxScaler()),
    ])

    onehot_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            sparse_output=False,
            handle_unknown="ignore",
            drop="if_binary",
        )),
    ])

    binary_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", BinaryEncoder()),
    ])

    preprocessor = ColumnTransformer([
        ("num_log",   num_log_pipe,   num_log_cols),
        ("num_other", num_other_pipe, num_other_cols),
        ("ordinal",   ordinal_pipe,   ordinal_cols),
        ("onehot",    onehot_pipe,    onehot_cols),
        ("binary",    binary_pipe,    binary_cols),
    ])

    return preprocessor