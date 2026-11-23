from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
out = Path("output")
out.mkdir(exist_ok=True)
df = pd.DataFrame(rng.normal(size=(400, 8)))
df.iloc[:16] += 4
if len(sys.argv) > 1:
    df = pd.read_csv(sys.argv[1])
df.describe(include="all").to_csv(out / "summary.csv")
