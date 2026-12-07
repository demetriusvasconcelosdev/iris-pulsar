import numpy as np
import pandas as pd
from .domain import validate


def analyze(df, *, out, plt):
    validate(df)
    out.mkdir(exist_ok=True, parents=True)
    df.describe(include="all").to_csv(out / "summary.csv")

    from sklearn.preprocessing import StandardScaler

    features = df.drop(
        columns=["cell_type", "target_class", "price", "species"], errors="ignore"
    )
    features = pd.get_dummies(features).astype(float)
    z = StandardScaler().fit_transform(features.fillna(features.median()))
    from sklearn.mixture import GaussianMixture
    from sklearn.datasets import load_iris
    from sklearn.ensemble import IsolationForest

    iris = load_iris().data
    prob = GaussianMixture(3, random_state=42).fit(iris).predict_proba(iris)
    pd.DataFrame(prob).to_csv(out / "iris_membership.csv", index=False)
    df["outlier"] = (
        IsolationForest(contamination=0.04, random_state=42).fit_predict(z) == -1
    )
    plt.scatter(*z[:, :2].T, c=df.outlier)
    df.to_csv(out / "results.csv", index=False)
    plt.savefig(out / "chart.png", bbox_inches="tight")

    plt.close("all")
