import numpy as np
import pandas as pd


def load(paths):
    rng = np.random.default_rng(42)

    df = pd.DataFrame(rng.normal(size=(400, 8)))
    df.iloc[:16] += 4
    if paths:
        df = pd.read_csv(paths[0])

    return (df,)
