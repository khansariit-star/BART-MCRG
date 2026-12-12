
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results"

OUT.mkdir(exist_ok=True)

datasets = {
    "Standard_ParaDetox_671":
        ("paradetox_671.csv", 671, 4),

    "Combined_Filtered_ParaDetox_650":
        ("paradetox_filtered_650.csv", 650, 4),

    "ToxiGen_402":
        ("toxigen_402.csv", 402, 3)
}

tables = []

for dataset, (filename, n, m) in datasets.items():

    df = pd.read_csv(
        DATA / filename,
        keep_default_na=False
    )

    metrics = ["STA", "SIM", "FL", "Joint"]

    for metric in metrics:
        df[metric] = pd.to_numeric(
            df[metric], errors="raise"
        )

    assert len(df) == n * m
    assert df.source_id.nunique() == n
    assert df.method.nunique() == m

    assert not df.duplicated(
        ["source_id", "method"]
    ).any()

    assert (
        df.groupby("source_id").method.nunique()
        == m
    ).all()

    assert (
        df.groupby("method").size() == n
    ).all()

    assert np.isfinite(
        df[metrics].to_numpy()
    ).all()

    assert df.STA.isin([0, 1]).all()
    assert df.FL.isin([0, 1]).all()

    joint = df.STA * df.SIM * df.FL

    np.testing.assert_allclose(
        joint,
        df.Joint,
        rtol=0,
        atol=1e-6
    )

    df["Joint"] = joint

    summary = df.groupby("method").agg(
        N=("source_id", "size"),
        STA=("STA", "mean"),
        SIM=("SIM", "mean"),
        FL=("FL", "mean"),
        Joint=("Joint", "mean")
    ).reset_index()

    summary.insert(0, "dataset", dataset)

    tables.append(summary)

result = pd.concat(
    tables, ignore_index=True
)

result.to_csv(
    OUT / "reproduced_publication_results.csv",
    index=False
)

result.round(4).to_csv(
    OUT / "reproduced_publication_table_4dp.csv",
    index=False
)

print(result.to_string(index=False))
print("RESULTS REPRODUCED SUCCESSFULLY")
