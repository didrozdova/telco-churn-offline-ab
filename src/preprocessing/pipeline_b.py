from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from src.features.woe import WOEEncoder

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

ohe_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore", drop="if_binary"))
])

def build_preprocessor_b(num_cols, woe_cols, ohe_cols):
    
    woe_pipe = Pipeline([("encoder", WOEEncoder(cols=woe_cols, default_woe="default"))])

    return ColumnTransformer([
        ("num", numeric_pipe, num_cols),
        ("woe", woe_pipe, woe_cols),
        ('ohe', ohe_pipe, ohe_cols)
    ])