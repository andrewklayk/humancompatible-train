import itertools
from pathlib import Path
from functools import lru_cache


ACS_ROOT = Path(__file__).resolve().parent / "data"

def _cross_group_dummies(df):
    """One-hot columns for the *cross product* of several one-hot attribute
    groups (e.g. ``MAR_1, MAR_2, ...`` x ``SEX_1, SEX_2`` -> ``MAR_1&SEX_1``,
    ``MAR_1&SEX_2``, ...): group columns by their ``_``-prefix, then AND every
    combination of one column per group (``.min`` over 0/1 columns is AND)."""
    import pandas as pd

    prefixes: dict[str, list[str]] = {}
    for col in df.columns:
        prefixes.setdefault(col.split("_")[0], []).append(col)

    combos = itertools.product(*prefixes.values())
    return pd.DataFrame(
        {"&".join(cols): df[list(cols)].min(axis=1) for cols in combos},
        index=df.index,
    )


@lru_cache(maxsize=1)  # parsing the ACS CSV dominates a multi-shape run
def _load_income(states, sens_attrs, root_dir=ACS_ROOT):
    """ACSIncome features, crossed-one-hot sensitive groups, binary labels.
    """
    import pandas as pd
    from folktables import ACSDataSource, ACSIncome, BasicProblem, generate_categories

    source = ACSDataSource(
        survey_year="2018", horizon="1-Year", survey="person", root_dir=str(root_dir)
    )
    acs = source.get_data(states=list(states), download=False)
    definition = source.get_definitions(download=False)

    problem = BasicProblem(
        features=ACSIncome.features,
        target=ACSIncome.target,
        target_transform=ACSIncome.target_transform,
        group=list(sens_attrs),
        group_transform=lambda x: pd.get_dummies(x, columns=list(sens_attrs)),
        preprocess=ACSIncome._preprocess,
        postprocess=ACSIncome._postprocess,
    )
    categories = generate_categories(
        features=problem.features, definition_df=definition
    )
    features_df, labels_df, sens_df = problem.df_to_pandas(
        acs, categories=categories, dummies=True
    )

    # if "MAR" in sens_attrs:
    #     # Merge the three small marital statuses (separated / widowed / divorced)
    #     # into one: on a single state the tails are a few thousand rows and a
    #     # per-group rate estimated from them is noise.
    #     sens_df["MAR_2"] = sens_df["MAR_2"] + sens_df["MAR_4"] + sens_df["MAR_5"]
    #     sens_df = sens_df.drop(columns=["MAR_4", "MAR_5"])

    if len(sens_attrs) > 1:
        sens_df = _cross_group_dummies(sens_df)

    drop = [c for c in features_df.columns if c.startswith(tuple(sens_attrs))]
    features = features_df.drop(columns=drop).to_numpy(dtype="float32")
    groups = sens_df.to_numpy(dtype="float32")
    labels = labels_df.to_numpy(dtype="float32")
    return features, groups, labels


def _split_preprocess(features, groups, labels, split_seed=0):
    """Split into train / val / test, then standardize features and groups."""
    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    # Split into train / val / test (60/20/20) with stratification on group membership.
    X_train, X_temp, y_train, y_temp, g_train, g_temp = train_test_split(
        features, labels, groups, test_size=0.4, random_state=split_seed, stratify=groups.argmax(axis=1)
    )
    X_val, X_test, y_val, y_test, g_val, g_test = train_test_split(
        X_temp,
        y_temp,
        g_temp,
        test_size=0.5,
        random_state=split_seed,
        stratify=g_temp.argmax(axis=1),
    )

    # Standardize features and groups to zero mean and unit variance.
    scaler_X = StandardScaler().fit(X_train)
    return (
        scaler_X.transform(X_train),
        g_train,
        y_train,
        scaler_X.transform(X_val),
        g_val,
        y_val,
        scaler_X.transform(X_test),
        g_test,
        y_test,
    )


def load_income(states, sens_attrs, val_split=True, split_seed=0, root_dir=ACS_ROOT):
    """Load the ACSIncome dataset with one-hot sensitive groups.

    :param states: List of state abbreviations to include (e.g. ``["CA", "TX"]``).
    :param sens_attrs: List of sensitive attributes to include (e.g. ``["SEX", "MAR"]``).
    :param val_split: Whether to split into train / val / test (60/20/20) or just return all data.
    :param split_seed: Random seed for splitting.
    :param root_dir: Root directory for the folktables data cache.
    :return: returns a tuple of 9 arrays:
        ``(X_train, g_train, y_train, X_val, g_val, y_val, X_test, g_test, y_test)``
    """
    features, groups, labels = _load_income(tuple(states), tuple(sens_attrs), root_dir)
    return _split_preprocess(features, groups, labels, split_seed)