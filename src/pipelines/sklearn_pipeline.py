from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from src.features.pipeline_preprocessing import build_preprocessor


def build_titanic_pipeline(num_features: list, cat_features: list) -> Pipeline:
    preprocessor = build_preprocessor(num_features, cat_features)

    model = LogisticRegression(max_iter=1000)

    pipeline = Pipeline(steps=[
        ("preprocessing", preprocessor),
        ("classifier", model)
    ])

    return pipeline