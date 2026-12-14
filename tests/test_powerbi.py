"""powerbi.VENDOR: a vendor is usually slow only with enough labelled items, most of them slow."""

import duckdb
import pandas as pd

from p2p.analysis.powerbi import VENDOR


def test_usually_slow_needs_enough_labels_and_a_slow_majority() -> None:
    fact = pd.DataFrame(
        {
            "vendor": ["a"] * 4 + ["b"] * 4 + ["c"] * 2,
            "is_slow": [True, True, True, None, True, False, False, False, True, True],
            "spend_area": ["P", "P", "S", "P", "S", "S", "S", "P", "P", "P"],
        }
    )
    with duckdb.connect() as con:
        con.register("fact", fact)
        out = con.sql(VENDOR, params=[3, 0.5]).df().set_index("vendor").sort_index()
    assert out["n_items"].tolist() == [4, 4, 2]
    assert out["n_labelled"].tolist() == [3, 4, 2]
    assert out["slow_share"].tolist() == [1.0, 0.25, 1.0]
    # c is always slow but has only 2 labelled items (< 3)
    assert out["usually_slow"].tolist() == [True, False, False]
    assert out.loc["a", "main_spend_area"] == "P"
