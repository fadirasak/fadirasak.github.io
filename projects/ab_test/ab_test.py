# /// script
# requires-python = ">=3.13,<3.15"
# dependencies = [
#     "duckdb>=2.0.1",
#     "marimo==0.25.2",
#     "numpy>=2.6.0",
#     "polars>=2.2.0",
#     "pyarrow>=27.0.0",
#     "sqlglot>=30.41.0",
#     "marimo-studio[deno]==0.4.2"
# ]
#
# [tool.marimo-studio]
# default = "dashboard"
#
# [tool.marimo-studio.cells]
# cell-2 = {ref = "cell:v1:c81573c6cda4b70ad9f4502bce122dd64418bf571968b16770b51fd129e67dc2:40ec8d59a9845adfdb3e992760c7613bf9d131a3ecf0171dffc93396c3988cf4:0"}
# cell-3 = {ref = "cell:v1:bad41d5a50d38fd0080e04ab6f10e31d6e3b6c064c4243e15d520747ba13cd7d:6decebed97812fc0aba27facb680cfb8b920a56f03d4cbc23c5a47850d6cd727:0"}
# cell-10 = {ref = "cell:v1:21d92e9d6d72c9179e5386b2015fa058ce861dcb7e8af6154a9f6c56936f8391:56f518702edfff2c02e19977809b034157060452770cbe903831692a9025532e:0"}
# cell-11 = {ref = "cell:v1:813ce3b88946a589cef786bd10e9faf35f5d090405c1a865cc1bf035bc55b2b5:6ebd6191465021f467dc3ed1433218454ea0d1f3a8b8d5a559a1dd956695aa90:0"}
# cell-13 = {ref = "cell:v1:d1cbb5b349bee257d77dc62a7c6d5e74b7870b56d8b596fc451172421ee4e646:7f80181331fc0c825c06a90a08a140f75184da7ce75e10c0b4bf5dd286904681:0"}
# cell-15 = {ref = "cell:v1:13e368fab0538b6a9e25afab1e9416e8b7a8dc45b3f728e36006a1dac72d8d98:d94f9de97cec4b5313605e26577e7a641b8964305d41653ed127dd3d59df868a:0"}
# cell-17 = {ref = "cell:v1:c98fe6ad8f88d362e46518b5d6fec0fb598b80b80a34e6932d638d0ba9826381:5bc974f9e43090bbbfec41f0a98adfbe883a19816121850be806333b550294cd:0"}
# cell-19 = {ref = "cell:v1:dbff496a6323fa9349cd7e44c1a2a5998e993740784d099671fa72e17da0e418:6b797cf65c914705ab56b636947532c470423ad748c64de9acee0386e8fe1fa4:0"}
# cell-21 = {ref = "cell:v1:ad3cd3ed592bfe2013b64440a451fbc294c83a7c0b8cb96e297bd722815f6620:b619007dd6ceb153ccba1f3d2f81c963cb4dae5ee615c9546fb0a79e24fbc35e:0"}
# cell-23 = {ref = "cell:v1:e034ada3a0f514d8ed0cfd66ffdf3acd619c5bc6e6862db65df0b0fba12cf08e:a2479e6cdd813f8c9a24dba618ca07ddfa7b2d4b4c5fe7992401f92282450c48:0"}
# cell-25 = {ref = "cell:v1:da4d4a927c473c4647ba5f552f146fb977f873940aee3cb01b8d618854014038:50f0d24e11163076eff0d1aa593ed87d6fc1b764f21b0af19d4509e424d56298:0"}
# cell-27 = {ref = "cell:v1:3971b67c06244564105e0fcb167adf19a5353855ce2100e0908b0eb317db8af5:888ff5a43172e4b1298e2fefb07432610f03bc5f104362e980c1598c5909c851:0"}
# cell-29 = {ref = "cell:v1:73fd622d81f37a39aae7e68afe4f5f46397e5d63764efbcd97b1fa4e1bbe2703:7c229fe6ccbfefec36df7f651bac43f6c95fb15b769aa0f1ae4361cdc092884c:0"}
# cell-31 = {ref = "cell:v1:1b8bc6fb315dcdb23bbe157d4911f872ddb5330ef3ea4a4ea5f673ebeef2fb72:c75d61500d44f50882ecc6530deda16fc89c72a80c2acd29abfd414e0d2be30e:0"}
# cell-33 = {ref = "cell:v1:9f4a3c0ac41be6273a2f9f88e5deb5e39a8caeb9a9a13922b4f394082064b133:3d63bf738a8edd8d9434c95444b2f74649b12f77b03e4aa50b5b3f4395c449d0:0"}
# cell-35 = {ref = "cell:v1:9320742facecb9640360f4530603cbab218469dfedf932eb786ec65c612f2685:7985b3eecfd43602b428a8b1cdeb62bc1c4dce5b7bdb169cc27590d89e3fb2d1:0"}
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="columns")

with app.setup:
    import marimo as mo
    import polars as pl
    from urllib.request import urlopen
    import numpy as np


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    #Data Modelling
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Libraries
    """)
    return


@app.cell
def load_customers():
    url = "https://hillstorm1.s3.us-east-2.amazonaws.com/hillstorm_no_indices.csv.gz"
    customers = pl.read_csv(urlopen(url).read())
    return (customers,)


@app.cell
def dim_history_segment(customers):
    dim_history_segment = (
        customers.select("history_segment")
        .unique()
        .sort(by="history_segment")
        .select(
            pl.row_index().alias("key_history_segment") + 1,
            pl.col(["history_segment"]),
        )
    )
    return (dim_history_segment,)


@app.cell
def dim_zip_code(customers):
    dim_zip_code = (
        customers.select("zip_code")
        .unique()
        .sort(by="zip_code")
        .select(pl.row_index().alias("key_zip_code") + 1, pl.col(["zip_code"]))
    )
    return (dim_zip_code,)


@app.cell
def dim_channel(customers):
    dim_channel = (
        customers.select("channel")
        .unique()
        .sort(by="channel")
        .select(pl.row_index().alias("key_channel") + 1, pl.col(["channel"]))
    )
    return (dim_channel,)


@app.cell
def dim_segment(customers):
    dim_segment = (
        customers.select("segment")
        .unique()
        .sort(by="segment")
        .select(pl.row_index().alias("key_segment") + 1, pl.col(["segment"]))
    )
    return (dim_segment,)


@app.cell
def gold_customers(
    customers,
    dim_channel,
    dim_history_segment,
    dim_segment,
    dim_zip_code,
):
    gold_customers = (
        customers.join(
            other=dim_history_segment, how="inner", on="history_segment"
        )
        .join(other=dim_zip_code, how="inner", on="zip_code")
        .join(other=dim_channel, how="inner", on="channel")
        .join(other=dim_segment, how="inner", on="segment")
        .drop(["history_segment", "zip_code", "channel", "segment"])
    )
    return (gold_customers,)


@app.cell
def audience():
    audience_options = [
        "Everyone",
        "New customers",
        "Existing customers",
        "Bought men's only",
        "Bought women's only",
        "Bought both",
        "Phone",
        "Web",
        "Multichannel",
    ]

    audience = mo.ui.dropdown(
        options=audience_options,
        value="Everyone",
        label="Audience",
    )
    audience
    return (audience,)


@app.cell
def audience_customers(audience, dim_channel, dim_segment, gold_customers):
    # Which customers each audience keeps. `None` means keep everybody.
    audience_filters = {
        "Everyone": None,
        "New customers": pl.col("newbie") == 1,
        "Existing customers": pl.col("newbie") == 0,
        "Bought men's only": (pl.col("mens") == 1) & (pl.col("womens") == 0),
        "Bought women's only": (pl.col("womens") == 1) & (pl.col("mens") == 0),
        "Bought both": (pl.col("mens") == 1) & (pl.col("womens") == 1),
        "Phone": pl.col("channel") == "Phone",
        "Web": pl.col("channel") == "Web",
        "Multichannel": pl.col("channel") == "Multichannel",
    }

    # The segment and channel names live in the dimension tables, so the audience
    # filter joins them back on before filtering.
    _labelled = gold_customers.join(dim_segment, on="key_segment").join(
        dim_channel, on="key_channel"
    )
    _predicate = audience_filters[audience.value]
    audience_customers = (
        _labelled if _predicate is None else _labelled.filter(_predicate)
    )
    audience_customers
    return (audience_customers,)


@app.cell
def audience_results(audience_customers, z95):
    # Per group: how many customers, and each of the three metrics with a 95%
    # range. The purchase and visit ranges are Wald intervals on a proportion, the
    # same formula `purchase_rate_intervals` uses; the spend range is the standard
    # error of a mean.
    audience_results = (
        audience_customers.group_by("segment")
        .agg(
            pl.len().alias("customers"),
            pl.col("conversion").mean().alias("purchase_rate"),
            pl.col("visit").mean().alias("visit_rate"),
            pl.col("spend").mean().alias("mean_spend"),
            pl.col("spend").std().alias("sd_spend"),
        )
        .with_columns(
            (
                pl.col("purchase_rate")
                * (1 - pl.col("purchase_rate"))
                / pl.col("customers")
            )
            .sqrt()
            .alias("purchase_error"),
            (
                pl.col("visit_rate")
                * (1 - pl.col("visit_rate"))
                / pl.col("customers")
            )
            .sqrt()
            .alias("visit_error"),
            (pl.col("sd_spend") / pl.col("customers").sqrt()).alias(
                "spend_error"
            ),
        )
        .select(
            pl.col("segment"),
            pl.col("customers").cast(pl.Int32),
            (pl.col("purchase_rate") * 1000).alias("buyers_per_1000"),
            (
                (pl.col("purchase_rate") - z95 * pl.col("purchase_error"))
                * 1000
            ).alias("buyers_low"),
            (
                (pl.col("purchase_rate") + z95 * pl.col("purchase_error"))
                * 1000
            ).alias("buyers_high"),
            (pl.col("visit_rate") * 1000).alias("visitors_per_1000"),
            (
                (pl.col("visit_rate") - z95 * pl.col("visit_error")) * 1000
            ).alias("visitors_low"),
            (
                (pl.col("visit_rate") + z95 * pl.col("visit_error")) * 1000
            ).alias("visitors_high"),
            pl.col("mean_spend").alias("spend_per_customer"),
            (pl.col("mean_spend") - z95 * pl.col("spend_error")).alias(
                "spend_low"
            ),
            (pl.col("mean_spend") + z95 * pl.col("spend_error")).alias(
                "spend_high"
            ),
        )
        .sort("buyers_per_1000", descending=True)
    )
    audience_results
    return (audience_results,)


@app.cell
def audience_tests(audience_customers, cutoff_three):
    # The same three comparisons and three metrics as the test cells above, run on
    # whichever audience is selected. Visits and purchases use the pooled
    # two-proportion z-test; spend uses the two-sample test on mean dollars per
    # customer. The verdict is the Bonferroni cut-off for three comparisons.
    audience_comparisons = [
        ("Men's email vs no email", "Mens E-Mail", "No E-Mail"),
        ("Women's email vs no email", "Womens E-Mail", "No E-Mail"),
        ("Men's email vs women's email", "Mens E-Mail", "Womens E-Mail"),
    ]
    audience_metrics = {
        "visits": "visit",
        "purchases": "conversion",
        "spend": "spend",
    }

    def audience_group_stats(
        frame: pl.DataFrame,
    ) -> dict[str, dict[str, float]]:
        """Customers, mean and sample standard deviation per segment, per metric."""
        _aggregates = [pl.len().alias("customers")]
        for _metric, _column in audience_metrics.items():
            _aggregates.append(pl.col(_column).mean().alias(f"mean_{_metric}"))
            _aggregates.append(pl.col(_column).std().alias(f"sd_{_metric}"))
        return {
            row["segment"]: row
            for row in frame.group_by("segment").agg(_aggregates).to_dicts()
        }

    def audience_score(
        metric: str, treatment: dict[str, float], control: dict[str, float]
    ) -> tuple[float, float]:
        """Return the difference in the metric and its test score."""
        _n_treatment = treatment["customers"]
        _n_control = control["customers"]
        _difference = treatment[f"mean_{metric}"] - control[f"mean_{metric}"]
        if metric == "spend":
            _standard_error = (
                treatment[f"sd_{metric}"] ** 2 / _n_treatment
                + control[f"sd_{metric}"] ** 2 / _n_control
            ) ** 0.5
        else:
            _pooled = (
                _n_treatment * treatment[f"mean_{metric}"]
                + _n_control * control[f"mean_{metric}"]
            ) / (_n_treatment + _n_control)
            _standard_error = (
                _pooled * (1 - _pooled) * (1 / _n_treatment + 1 / _n_control)
            ) ** 0.5
        return _difference, _difference / _standard_error

    _stats = audience_group_stats(audience_customers)
    _rows = []
    for _label, _treatment, _control in audience_comparisons:
        for _metric in audience_metrics:
            _difference, _score = audience_score(
                _metric, _stats[_treatment], _stats[_control]
            )
            _rows.append(
                {
                    "comparison": _label,
                    "treatment": _treatment,
                    "control": _control,
                    "metric": _metric,
                    "difference": _difference,
                    "score": _score,
                    "cutoff": cutoff_three,
                    "proven": bool(abs(_score) > cutoff_three),
                }
            )
    audience_tests = pl.DataFrame(_rows)
    audience_tests
    return (audience_tests,)


@app.cell
def audience_summary(
    audience,
    audience_customers,
    audience_results,
    audience_tests,
    cutoff_three,
):
    # The headline numbers and the one-line answer, written here rather than in the
    # dashboard so that no claim on the page can outlive the filter that produced
    # it.
    audience_phrases = {
        "Everyone": "all customers",
        "New customers": "new customers",
        "Existing customers": "existing customers",
        "Bought men's only": "customers who had bought men's products only",
        "Bought women's only": "customers who had bought women's products only",
        "Bought both": "customers who had bought both men's and women's products",
        "Phone": "customers who buy by phone",
        "Web": "customers who buy on the web",
        "Multichannel": "customers who buy through both phone and web",
    }

    _rows = {
        (row["comparison"], row["metric"]): row
        for row in audience_tests.to_dicts()
    }
    _results = {row["segment"]: row for row in audience_results.to_dicts()}
    _mens = _results["Mens E-Mail"]
    _none = _results["No E-Mail"]
    _purchases = _rows[("Men's email vs no email", "purchases")]
    _spend = _rows[("Men's email vs no email", "spend")]

    _verdict = (
        "a difference too large to put down to chance at this cut-off"
        if _purchases["proven"]
        else "a gap that does not clear this cut-off, so it stays unproven"
    )

    audience_summary = {
        "audience": audience.value,
        "phrase": audience_phrases[audience.value],
        "is_everyone": audience.value == "Everyone",
        "customers": int(audience_customers.height),
        "note": None
        if audience.value == "Everyone"
        else (
            "Exploring smaller groups is for ideas, not proof. "
            "The planned test used everyone."
        ),
        "answer": (
            f"Among {audience_phrases[audience.value]} "
            f"({audience_customers.height:,} in the test), "
            f"{_mens['buyers_per_1000']:.1f} in every 1,000 who got the men's email "
            f"bought something against {_none['buyers_per_1000']:.1f} who got no "
            f"email \u2014 {_verdict}."
        ),
        "extra_buyers_per_1000": float(_purchases["difference"] * 1000),
        "times_more_purchases": float(
            _mens["buyers_per_1000"] / _none["buyers_per_1000"]
        ),
        "extra_spend_per_customer": float(_spend["difference"]),
        "purchases_proven": bool(_purchases["proven"]),
        "spend_proven": bool(_spend["proven"]),
        "proven_count": int(
            sum(row["proven"] for row in audience_tests.to_dicts())
        ),
        "test_count": int(audience_tests.height),
        "cutoff": float(cutoff_three),
    }
    audience_summary
    return


@app.cell
def peeking_lab(
    checked_10_times,
    checked_once,
    cutoffs,
    fake_test,
    with_fix,
    z_scores,
):
    # A random draw of real simulated tests for the dashboard's peeking lab. The
    # draw is a plain random sample of the 2,000 tests, taken with a fixed seed so
    # the page is reproducible, and never filtered for an interesting shape.
    peeking_sample_size = 300
    _draw = np.random.default_rng(20261229).choice(
        z_scores.shape[0], size=peeking_sample_size, replace=False
    )
    peeking_lab = {
        "plain_cutoff": 1.96,
        "strict_cutoffs": [float(value) for value in cutoffs],
        "looks_per_test": int(z_scores.shape[1]),
        "customers_per_look": int(len(fake_test) / z_scores.shape[1]),
        "drawn_from": int(z_scores.shape[0]),
        "sample_size": peeking_sample_size,
        "tests": [
            [round(float(value), 4) for value in z_scores[index]]
            for index in _draw
        ],
        "false_win_rate_plain": float(checked_10_times),
        "false_win_rate_strict": float(with_fix),
        "false_win_rate_once": float(checked_once),
    }
    {key: value for key, value in peeking_lab.items() if key != "tests"}
    return


@app.cell
def notebook_graph():
    # The cell map is read back out of this notebook's own source, so the boxes and
    # arrows on the dashboard are whatever the notebook actually is. Re-run this
    # cell after adding or renaming a cell; marimo cannot see a file read as a
    # dependency.
    import ast
    import textwrap

    notebook_groups = [
        ("Load", ("load_customers",)),
        (
            "Data model",
            (
                "dim_history_segment",
                "dim_zip_code",
                "dim_channel",
                "dim_segment",
                "gold_customers",
                "segment_counts",
                "data_model",
                "table_details",
            ),
        ),
        (
            "Tests",
            (
                "chi_square_test",
                "results_after",
                "results_before",
                "purchases_mens",
                "purchases_womens",
                "purchases_mens_vs_womens",
                "spend_mens",
                "spend_womens",
                "spend_mens_vs_womens",
                "visits_mens",
                "visits_womens",
                "visits_mens_vs_womens",
                "critical_values",
                "purchase_rate_intervals",
                "spend_lift_interval",
                "split_fairness",
                "comparison_table",
            ),
        ),
        (
            "Peeking",
            (
                "fake_test",
                "peeking_fake",
                "peeking_simulation",
                "real_test",
                "peeking_real",
                "peeking_summary",
                "peeking_lab",
            ),
        ),
        ("CUPED", ("cuped_correlation", "cuped", "cuped_summary")),
        (
            "App",
            (
                "audience",
                "audience_customers",
                "audience_results",
                "audience_tests",
                "audience_summary",
                "notebook_graph",
                "notebook_code",
                "notebook_preview",
                "notebook_outputs",
            ),
        ),
    ]

    def notebook_group_of(name: str) -> str:
        """The section a cell belongs to, or 'Other' for an unlisted one."""
        for group, members in notebook_groups:
            if name in members:
                return group
        return "Other"

    def read_notebook_cells(path: str) -> list[dict]:
        """Every named cell in a saved marimo notebook, with its code and edges.

        marimo writes each cell as a function whose parameters are the names the
        cell reads and whose return tuple is the names it defines, so the saved
        file already carries the dependency graph.
        """
        _source = open(path, encoding="utf-8").read()
        _lines = _source.splitlines()
        _parsed = []
        for _node in ast.parse(_source).body:
            if not isinstance(_node, ast.FunctionDef):
                continue
            _body = list(_node.body)
            _returns = []
            if _body and isinstance(_body[-1], ast.Return):
                _value = _body.pop().value
                if isinstance(_value, ast.Tuple):
                    _returns = [
                        _item.id
                        for _item in _value.elts
                        if isinstance(_item, ast.Name)
                    ]
                elif isinstance(_value, ast.Name):
                    _returns = [_value.id]
            if not _body:
                continue
            _defines = list(_returns)
            for _statement in _body:
                _names = []
                if isinstance(_statement, ast.Assign):
                    for _target in _statement.targets:
                        _names.extend(
                            _item.id
                            for _item in ast.walk(_target)
                            if isinstance(_item, ast.Name)
                        )
                elif isinstance(_statement, (ast.AnnAssign, ast.AugAssign)):
                    if isinstance(_statement.target, ast.Name):
                        _names.append(_statement.target.id)
                elif isinstance(_statement, (ast.FunctionDef, ast.ClassDef)):
                    _names.append(_statement.name)
                elif isinstance(_statement, (ast.Import, ast.ImportFrom)):
                    _names.extend(
                        (_alias.asname or _alias.name).split(".")[0]
                        for _alias in _statement.names
                    )
                _defines.extend(
                    _name
                    for _name in _names
                    if not _name.startswith("_") and _name not in _defines
                )
            _returns = _defines
            _code = textwrap.dedent(
                "\n".join(_lines[_body[0].lineno - 1 : _body[-1].end_lineno])
            ).strip()
            _parsed.append(
                {
                    "name": _node.name,
                    "refs": [_argument.arg for _argument in _node.args.args],
                    "defs": _returns,
                    "code": _code,
                    "lines": _code.count("\n") + 1,
                }
            )
        return [cell for cell in _parsed if cell["name"] != "_"]

    _cells = read_notebook_cells(__file__)
    _owner = {}
    for _cell in _cells:
        for _name in [_cell["name"], *_cell["defs"]]:
            _owner.setdefault(_name, _cell["name"])

    _edges = []
    for _cell in _cells:
        _sources = sorted(
            {
                _owner[_reference]
                for _reference in _cell["refs"]
                if _reference in _owner and _owner[_reference] != _cell["name"]
            }
        )
        for _source in _sources:
            _edges.append({"source": _source, "target": _cell["name"]})

    # Which cells re-run when the audience dropdown changes.
    _children = {}
    for _edge in _edges:
        _children.setdefault(_edge["source"], []).append(_edge["target"])
    _reactive = set()
    _queue = ["audience"]
    while _queue:
        _current = _queue.pop()
        for _child in _children.get(_current, []):
            if _child not in _reactive:
                _reactive.add(_child)
                _queue.append(_child)

    notebook_graph = {
        "groups": [group for group, _ in notebook_groups],
        "nodes": [
            {
                "name": cell["name"],
                "group": notebook_group_of(cell["name"]),
                "defines": cell["defs"],
                "reads": [
                    reference
                    for reference in cell["refs"]
                    if reference in _owner
                ],
                "lines": cell["lines"],
                "reactive": cell["name"] in _reactive
                or cell["name"] == "audience",
            }
            for cell in _cells
        ],
        "edges": _edges,
    }
    {
        "cells": len(notebook_graph["nodes"]),
        "edges": len(notebook_graph["edges"]),
        "reactive": sorted(
            node["name"]
            for node in notebook_graph["nodes"]
            if node["reactive"]
        ),
    }
    return (read_notebook_cells,)


@app.cell
def notebook_code(read_notebook_cells):
    # The real text of each cell, for the side panel in the dashboard.
    notebook_code = {
        cell["name"]: cell["code"] for cell in read_notebook_cells(__file__)
    }
    sum(len(code) for code in notebook_code.values())
    return


@app.function
def notebook_preview(frame: pl.DataFrame, rows: int = 6) -> dict:
    """The first rows of a dataframe as plain JSON, plus its shape.

    The dashboard's side panel shows this next to a cell's code, so a reader
    can see what the cell produced and not only what it says.
    """
    _head = frame.head(rows)
    return {
        "columns": list(_head.columns),
        "dtypes": [str(dtype) for dtype in _head.dtypes],
        "rows": [
            [
                None
                if value is None
                else (
                    round(value, 4)
                    if isinstance(value, float)
                    else str(value)
                )
                for value in row
            ]
            for row in _head.rows()
        ],
        "shape": [frame.height, frame.width],
    }


@app.cell
def notebook_outputs(
    audience_customers,
    audience_results,
    audience_tests,
    chi_square_test,
    comparison_table,
    cuped,
    cuped_correlation,
    customers,
    dim_channel,
    dim_history_segment,
    dim_segment,
    dim_zip_code,
    fake_test,
    gold_customers,
    peeking_fake,
    peeking_real,
    purchase_rate_intervals,
    purchases_mens,
    purchases_mens_vs_womens,
    purchases_womens,
    real_test,
    results_after,
    results_before,
    segment_counts,
    spend_lift_interval,
    spend_mens,
    spend_mens_vs_womens,
    spend_womens,
    visits_mens,
    visits_mens_vs_womens,
    visits_womens,
):
    # A few rows of each cell's result, so the dashboard's side panel can show what
    # a cell actually produced next to its code.
    notebook_outputs = {
        name: notebook_preview(frame)
        for name, frame in {
            "load_customers": customers,
            "dim_history_segment": dim_history_segment,
            "dim_zip_code": dim_zip_code,
            "dim_channel": dim_channel,
            "dim_segment": dim_segment,
            "gold_customers": gold_customers,
            "segment_counts": segment_counts,
            "chi_square_test": chi_square_test,
            "results_after": results_after,
            "results_before": results_before,
            "purchases_mens": purchases_mens,
            "purchases_womens": purchases_womens,
            "purchases_mens_vs_womens": purchases_mens_vs_womens,
            "spend_mens": spend_mens,
            "spend_womens": spend_womens,
            "spend_mens_vs_womens": spend_mens_vs_womens,
            "visits_mens": visits_mens,
            "visits_womens": visits_womens,
            "visits_mens_vs_womens": visits_mens_vs_womens,
            "fake_test": fake_test,
            "peeking_fake": peeking_fake,
            "real_test": real_test,
            "peeking_real": peeking_real,
            "cuped_correlation": cuped_correlation,
            "cuped": cuped,
            "purchase_rate_intervals": purchase_rate_intervals,
            "spend_lift_interval": spend_lift_interval,
            "comparison_table": comparison_table,
            "audience_customers": audience_customers,
            "audience_results": audience_results,
            "audience_tests": audience_tests,
        }.items()
    }
    sorted(notebook_outputs)
    return


@app.cell
def table_details(
    dim_channel,
    dim_history_segment,
    dim_segment,
    dim_zip_code,
    gold_customers,
):
    # Columns and a few example rows for every table in the star schema, for the
    # data-model panel.
    table_details = {
        name: notebook_preview(frame, rows=4)
        for name, frame in {
            "gold_customers": gold_customers,
            "dim_segment": dim_segment,
            "dim_channel": dim_channel,
            "dim_zip_code": dim_zip_code,
            "dim_history_segment": dim_history_segment,
        }.items()
    }
    {name: detail["shape"] for name, detail in table_details.items()}
    return


@app.cell(column=1, hide_code=True)
def _():
    mo.md(r"""
    # Analysis
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Customers per segment
    """)
    return


@app.cell
def segment_counts(dim_segment, gold_customers):
    segment_counts = mo.sql(
        f"""
        SELECT
            segment,
            count(*) as count
        FROM
            gold_customers
            join dim_segment on gold_customers.key_segment = dim_segment.key_segment
        group by
            segment
        """
    )
    return (segment_counts,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Chi - Squared Test and it's p-value
    """)
    return


@app.cell
def chi_square_test(segment_counts):
    chi_square_test = mo.sql(
        f"""
        with
            one as (
                select
                    *,
                    (sum(count) over () / 3) as expected,
                from
                    segment_counts
            ),
            chi as (
                select
                    *,
                    sum((count - expected) ** 2 / expected) over () as chi_square
                from
                    one
            )
        select
            *,
            exp((- chi_square) / 2) as pvalue
        from
            chi
        """
    )
    return (chi_square_test,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Avg Metrics after email
    """)
    return


@app.cell
def results_after(dim_segment, gold_customers):
    results_after = mo.sql(
        f"""
        SELECT
            segment,
            avg(conversion) avg_conversion,
            avg(visit) avg_visit,
            avg(spend) avg_spend
        FROM
            gold_customers
            left join dim_segment on gold_customers.key_segment = dim_segment.key_segment
        group by
            segment
        """
    )
    return (results_after,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Avg Metrics before email
    """)
    return


@app.cell
def results_before(dim_segment, gold_customers):
    results_before = mo.sql(
        f"""
        SELECT
            segment,
            avg(history) avg_historical_spend,
            avg(recency) avg_recent_purchase,
            avg(newbie) avg_new_customers
        FROM
            gold_customers
            left join dim_segment on gold_customers.key_segment = dim_segment.key_segment
        group by
            segment
        """
    )
    return (results_before,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Did the men's email increase purchases?
    Two-proportion z-test, Mens E-Mail vs No E-Mail.
    """)
    return


@app.cell
def purchases_mens(dim_segment, gold_customers, pivots):
    purchases_mens = mo.sql(
        f"""
        with
            pivots as (
                pivot (
                    SELECT
                        segment,
                        count(*) as customers,
                        avg(conversion) as avg_conversions,
                    FROM
                        gold_customers
                        left join dim_segment on gold_customers.key_segment = dim_segment.key_segment
                    where
                        segment in ('Mens E-Mail', 'No E-Mail')
                    group by
                        segment
                ) on segment,
                using sum(customers) as customers,
                sum(avg_conversions) as avg_conversions
            ),
            p as (
                select
                    *,
                    "Mens E-Mail_avg_conversions" - "No E-Mail_avg_conversions" gap,
                    (
                        "Mens E-Mail_customers" * "Mens E-Mail_avg_conversions"
                    ) as "Men's email conversions",
                    (
                        "No E-Mail_customers" * "No E-Mail_avg_conversions"
                    ) as "No email conversions",
                    (
                        (
                            "Mens E-Mail_customers" * "Mens E-Mail_avg_conversions"
                        ) + (
                            "No E-Mail_customers" * "No E-Mail_avg_conversions"
                        )
                    ) / ("Mens E-Mail_customers" + "No E-Mail_customers") p
                from
                    pivots
            ),
            standard_error as (
                select
                    *,
                    (
                        p * (1 - p) * (
                            1 / "No E-Mail_customers" + 1 / "Mens E-Mail_customers"
                        )
                    ) ** 0.5 as standard_error
                from
                    p
            )
        select
            (gap / standard_error) as z_score
        from
            standard_error
            --√( p × (1 − p) × (1/21,307 + 1/21,306) )
        """
    )
    return (purchases_mens,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Did the women's email increase purchases?
    Two-proportion z-test, Womens E-Mail vs No E-Mail.
    """)
    return


@app.cell
def purchases_womens(dim_segment, gold_customers, pivots):
    purchases_womens = mo.sql(
        f"""
        with
            pivots as (
                pivot (
                    SELECT
                        segment,
                        count(*) as customers,
                        avg(conversion) as avg_conversions,
                    FROM
                        gold_customers
                        left join dim_segment on gold_customers.key_segment = dim_segment.key_segment
                    where
                        segment in ('Womens E-Mail', 'No E-Mail')
                    group by
                        segment
                ) on segment,
                using sum(customers) as customers,
                sum(avg_conversions) as avg_conversions
            ),
            p as (
                select
                    *,
                    "Womens E-Mail_avg_conversions" - "No E-Mail_avg_conversions" gap,
                    (
                        "Womens E-Mail_customers" * "Womens E-Mail_avg_conversions"
                    ) as "Women's email conversions",
                    (
                        "No E-Mail_customers" * "No E-Mail_avg_conversions"
                    ) as "No email conversions",
                    (
                        (
                            "Womens E-Mail_customers" * "Womens E-Mail_avg_conversions"
                        ) + (
                            "No E-Mail_customers" * "No E-Mail_avg_conversions"
                        )
                    ) / ("Womens E-Mail_customers" + "No E-Mail_customers") p
                from
                    pivots
            ),
            standard_error as (
                select
                    *,
                    (
                        p * (1 - p) * (
                            1 / "No E-Mail_customers" + 1 / "Womens E-Mail_customers"
                        )
                    ) ** 0.5 as standard_error
                from
                    p
            )
        select
            (gap / standard_error) as z_score
        from
            standard_error
            --√( p × (1 − p) × (1/21,307 + 1/21,306) )
        """
    )
    return (purchases_womens,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Which email worked better?
    Two-proportion z-test, Mens E-Mail vs Womens E-Mail.
    """)
    return


@app.cell
def purchases_mens_vs_womens(dim_segment, gold_customers, pivots):
    purchases_mens_vs_womens = mo.sql(
        f"""
        with
            pivots as (
                pivot (
                    SELECT
                        segment,
                        count(*) as customers,
                        avg(conversion) as avg_conversions,
                    FROM
                        gold_customers
                        left join dim_segment on gold_customers.key_segment = dim_segment.key_segment
                    where
                        segment in ('Mens E-Mail', 'Womens E-Mail')
                    group by
                        segment
                ) on segment,
                using sum(customers) as customers,
                sum(avg_conversions) as avg_conversions
            ),
            p as (
                select
                    *,
                    "Mens E-Mail_avg_conversions" - "Womens E-Mail_avg_conversions" gap,
                    (
                        "Mens E-Mail_customers" * "Mens E-Mail_avg_conversions"
                    ) as "Men's email conversions",
                    (
                        "Womens E-Mail_customers" * "Womens E-Mail_avg_conversions"
                    ) as "Women's email conversions",
                    (
                        (
                            "Mens E-Mail_customers" * "Mens E-Mail_avg_conversions"
                        ) + (
                            "Womens E-Mail_customers" * "Womens E-Mail_avg_conversions"
                        )
                    ) / ("Mens E-Mail_customers" + "Womens E-Mail_customers") p
                from
                    pivots
            ),
            standard_error as (
                select
                    *,
                    (
                        p * (1 - p) * (
                            1 / "Womens E-Mail_customers" + 1 / "Mens E-Mail_customers"
                        )
                    ) ** 0.5 as standard_error
                from
                    p
            )
        select
            (gap / standard_error) as z_score
        from
            standard_error
            --√( p × (1 − p) × (1/21,307 + 1/21,387) )
        """
    )
    return (purchases_mens_vs_womens,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Did the men's email increase spend?
    Two-sample test on average spend, Mens E-Mail vs No E-Mail.
    """)
    return


@app.cell
def spend_mens(dim_segment, gold_customers):
    spend_mens = mo.sql(
        f"""
        with
            a as (
                select
                    segment,
                    spend,
                    avg(spend) over (
                        partition by
                            segment
                    ) as avg_spend,
                    count(*) over (
                        partition by
                            segment
                    ) as customers
                from
                    gold_customers
                    left join dim_segment on gold_customers.key_segment = dim_segment.key_segment
                where
                    segment in ('Mens E-Mail', 'No E-Mail')
            ),
            b as (
                select
                    *,
                    (spend - avg_spend)
                from
                    a
            ),
            c as (
                select distinct
                    segment,
                    customers,
                    avg_spend,
                    (
                        (
                            sum((spend - avg_spend) ** 2) over (
                                partition by
                                    segment
                            )
                        ) / (customers -1)
                    ) ** 0.5 as std_dev_spend
                from
                    b
            )
        select
            (sum((std_dev_spend ** 2) / customers)) ** .5 as std_error_spend,
            (max(avg_spend) filter(
                where
                    segment = 'Mens E-Mail'
            )) - (max(avg_spend) filter(
                where
                    segment = 'No E-Mail'
            )) as gap,
            gap / std_error_spend as t_score
        from
            c
        """
    )
    return (spend_mens,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Did the women's email increase spend?
    Two-sample test on average spend, Womens E-Mail vs No E-Mail.
    """)
    return


@app.cell
def spend_womens(dim_segment, gold_customers):
    spend_womens = mo.sql(
        f"""
        with
            stats as (
                select
                    segment,
                    count(*) as customers,
                    avg(spend) as avg_spend,
                    stddev(spend) as sd_spend
                from
                    gold_customers
                    left join dim_segment on gold_customers.key_segment = dim_segment.key_segment
                where
                    segment in ('Womens E-Mail', 'No E-Mail')
                group by
                    segment
            )
        select
            sum(sd_spend ** 2 / customers) ** 0.5 as std_error_spend,
            max(avg_spend) filter(
                where
                    segment = 'Womens E-Mail'
            ) - max(avg_spend) filter(
                where
                    segment = 'No E-Mail'
            ) as gap,
            gap / std_error_spend as t_score
        from
            stats
        """
    )
    return (spend_womens,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Did the men's email bring in more money than the women's?
    Two-sample test on average spend, Mens E-Mail vs Womens E-Mail.
    """)
    return


@app.cell
def spend_mens_vs_womens(dim_segment, gold_customers):
    spend_mens_vs_womens = mo.sql(
        f"""
        with
            stats as (
                select
                    segment,
                    count(*) as customers,
                    avg(spend) as avg_spend,
                    stddev(spend) as sd_spend
                from
                    gold_customers
                    left join dim_segment on gold_customers.key_segment = dim_segment.key_segment
                where
                    segment in ('Mens E-Mail', 'Womens E-Mail')
                group by
                    segment
            )
        select
            sum(sd_spend ** 2 / customers) ** 0.5 as std_error_spend,
            max(avg_spend) filter (where segment = 'Mens E-Mail')
                - max(avg_spend) filter (where segment = 'Womens E-Mail') as gap,
            gap / std_error_spend as t_score
        from
            stats
        """
    )
    return (spend_mens_vs_womens,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Did the men's email bring more visits?
    Two-proportion z-test, Mens E-Mail vs No E-Mail.
    """)
    return


@app.cell
def visits_mens(dim_segment, gold_customers):
    visits_mens = mo.sql(
        f"""
        with
            stats as (
                select
                    segment,
                    count(*) as customers,
                    sum(visit) as visitors,
                    avg(visit) as visit_rate
                from
                    gold_customers
                    left join dim_segment on gold_customers.key_segment = dim_segment.key_segment
                where
                    segment in ('Mens E-Mail', 'No E-Mail')
                group by
                    segment
            )
        select
            max(visit_rate) filter (where segment = 'Mens E-Mail')
                - max(visit_rate) filter (where segment = 'No E-Mail') as gap,
            sum(visitors) / sum(customers) as p,
            (p * (1 - p) * sum(1 / customers)) ** 0.5 as standard_error,
            gap / standard_error as z_score
        from
            stats
        """
    )
    return (visits_mens,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Did the women's email bring more visits?
    Two-proportion z-test, Womens E-Mail vs No E-Mail.
    """)
    return


@app.cell
def visits_womens(dim_segment, gold_customers):
    visits_womens = mo.sql(
        f"""
        with
            stats as (
                select
                    segment,
                    count(*) as customers,
                    sum(visit) as visitors,
                    avg(visit) as visit_rate
                from
                    gold_customers
                    left join dim_segment on gold_customers.key_segment = dim_segment.key_segment
                where
                    segment in ('Womens E-Mail', 'No E-Mail')
                group by
                    segment
            )
        select
            max(visit_rate) filter (where segment = 'Womens E-Mail')
                - max(visit_rate) filter (where segment = 'No E-Mail') as gap,
            sum(visitors) / sum(customers) as p,
            (p * (1 - p) * sum(1 / customers)) ** 0.5 as standard_error,
            gap / standard_error as z_score
        from
            stats
        """
    )
    return (visits_womens,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Which email brought more visits?
    Two-proportion z-test, Mens E-Mail vs Womens E-Mail.
    """)
    return


@app.cell
def visits_mens_vs_womens(dim_segment, gold_customers):
    visits_mens_vs_womens = mo.sql(
        f"""
        with
            stats as (
                select
                    segment,
                    count(*) as customers,
                    sum(visit) as visitors,
                    avg(visit) as visit_rate
                from
                    gold_customers
                    left join dim_segment on gold_customers.key_segment = dim_segment.key_segment
                where
                    segment in ('Mens E-Mail', 'Womens E-Mail')
                group by
                    segment
            )
        select
            max(visit_rate) filter (where segment = 'Mens E-Mail')
                - max(visit_rate) filter (where segment = 'Womens E-Mail') as gap,
            sum(visitors) / sum(customers) as p,
            (p * (1 - p) * sum(1 / customers)) ** 0.5 as standard_error,
            gap / standard_error as z_score
        from
            stats
        """
    )
    return (visits_mens_vs_womens,)


@app.cell
def fake_test(customers):
    no_email = customers.filter(pl.col("segment") == "No E-Mail")

    fake_test = (
        no_email.select("visit")
        .sample(fraction=1, shuffle=True, seed=6)
        .with_columns(
            pl.Series(
                "fake_group",
                np.random.default_rng(6)
                .choice(["A", "B"], size=no_email.height)
                .tolist(),
            ),
            pl.int_range(1, pl.len() + 1).alias("arrival"),
        )
    )
    return (fake_test,)


@app.cell
def peeking_fake(fake_test):
    peeking_fake = mo.sql(
        f"""
        with
            looks as (
                select unnest(range(1, 11)) as look
            ),
            stats as (
                select
                    look,
                    fake_group,
                    count(*) as customers,
                    sum(visit) as visitors,
                    avg(visit) as visit_rate
                from
                    looks
                    join fake_test on arrival <= look * 21306 / 10
                group by
                    look,
                    fake_group
            )
        select
            look,
            sum(customers) as customers_so_far,
            max(visit_rate) filter (where fake_group = 'A')
                - max(visit_rate) filter (where fake_group = 'B') as gap,
            sum(visitors) / sum(customers) as p,
            (p * (1 - p) * sum(1 / customers)) ** 0.5 as standard_error,
            gap / standard_error as z_score
        from
            stats
        group by
            look
        order by
            look
        """
    )
    return (peeking_fake,)


@app.cell
def peeking_simulation(fake_test):
    visits = np.array(fake_test["visit"].to_list())
    n = len(visits)
    looks = np.arange(1, 11) * n // 10
    rng = np.random.default_rng(1)

    def one_fake_test():
        v = rng.permutation(visits)  # new random arrival order
        is_a = rng.random(n) < 0.5  # new coin flips for A or B
        n_a = np.cumsum(is_a)[looks - 1]  # customers in A at each look
        n_b = looks - n_a
        visits_a = np.cumsum(v * is_a)[looks - 1]
        visits_all = np.cumsum(v)[looks - 1]
        gap = visits_a / n_a - (visits_all - visits_a) / n_b
        p = visits_all / looks
        return gap / np.sqrt(p * (1 - p) * (1 / n_a + 1 / n_b))

    z_scores = np.array([one_fake_test() for _ in range(2000)])
    false_wins = np.abs(z_scores) > 1.96

    cutoffs = 2.087 * np.sqrt(10 / np.arange(1, 11))
    with_fix = (np.abs(z_scores) > cutoffs).any(axis=1).mean()
    checked_once = false_wins[:, -1].mean()
    checked_10_times = false_wins.any(axis=1).mean()
    checked_once, checked_10_times, with_fix
    return checked_10_times, checked_once, cutoffs, with_fix, z_scores


@app.cell
def real_test(customers):
    real_test = (
        customers.filter(pl.col("segment").is_in(["Mens E-Mail", "No E-Mail"]))
        .select("segment", "conversion")
        .sample(fraction=1, shuffle=True, seed=1)
        .with_columns(pl.int_range(1, pl.len() + 1).alias("arrival"))
    )
    return (real_test,)


@app.cell
def peeking_real(real_test):
    peeking_real = mo.sql(
        f"""
        with
            looks as (
                select unnest(range(1, 11)) as look
            ),
            stats as (
                select
                    look,
                    segment,
                    count(*) as customers,
                    sum(conversion) as buyers,
                    avg(conversion) as buy_rate
                from
                    looks
                    join real_test on arrival <= look * 42613 / 10
                group by
                    look,
                    segment
            )
        select
            look,
            sum(customers) as customers_so_far,
            max(buy_rate) filter (where segment = 'Mens E-Mail')
                - max(buy_rate) filter (where segment = 'No E-Mail') as gap,
            sum(buyers) / sum(customers) as p,
            (p * (1 - p) * sum(1 / customers)) ** 0.5 as standard_error,
            gap / standard_error as z_score,
            2.087 * (10 / look) ** 0.5 as cutoff,
            z_score > cutoff as can_stop
        from
            stats
        group by
            look
        order by
            look
        """
    )
    return (peeking_real,)


@app.cell
def cuped_correlation(gold_customers):
    cuped_correlation = mo.sql(
        f"""
        select
            corr(history, spend) as corr_spend,
            corr(history, spend) ** 2 as noise_removed_spend,
            corr(history, visit) as corr_visit,
            corr(history, visit) ** 2 as noise_removed_visit
        from
            gold_customers
        """
    )
    return (cuped_correlation,)


@app.cell
def cuped(dim_segment, gold_customers):
    cuped = mo.sql(
        f"""
        with
            theta as (
                select
                    covar_samp(spend, history) / var_samp(history) as theta,
                    avg(history) as avg_history
                from
                    gold_customers
            )
        select
            segment,
            avg(spend) as avg_spend,
            avg(spend - theta * (history - avg_history)) as avg_spend_cuped,
            stddev(spend) as sd_spend,
            stddev(spend - theta * (history - avg_history)) as sd_spend_cuped
        from
            gold_customers
            left join dim_segment on gold_customers.key_segment = dim_segment.key_segment
            cross join theta
        group by
            segment
        """
    )
    return (cuped,)


@app.cell
def critical_values():
    from statistics import NormalDist

    z95 = NormalDist().inv_cdf(0.975)
    cutoff_three = NormalDist().inv_cdf(1 - 0.05 / (2 * 3))
    critical_values = {
        "z95": z95,
        "cutoff_three": cutoff_three,
        "comparisons": 3,
        "alpha": 0.05,
    }
    critical_values
    return cutoff_three, z95


@app.cell
def purchase_rate_intervals(results_after, segment_counts, z95):
    purchase_rate_intervals = (
        results_after.join(segment_counts, on="segment")
        .with_columns(
            (
                pl.col("avg_conversion")
                * (1 - pl.col("avg_conversion"))
                / pl.col("count")
            )
            .sqrt()
            .alias("standard_error")
        )
        .select(
            pl.col("segment"),
            (pl.col("avg_conversion") * 1000).alias("buyers_per_1000"),
            ((pl.col("avg_conversion") - z95 * pl.col("standard_error")) * 1000).alias(
                "low_per_1000"
            ),
            ((pl.col("avg_conversion") + z95 * pl.col("standard_error")) * 1000).alias(
                "high_per_1000"
            ),
            (pl.col("avg_visit") * 1000).alias("visitors_per_1000"),
            pl.col("avg_spend").alias("spend_per_customer"),
            pl.col("count").cast(pl.Int32).alias("customers"),
        )
        .sort("buyers_per_1000", descending=True)
    )
    purchase_rate_intervals
    return (purchase_rate_intervals,)


@app.cell
def spend_lift_interval(spend_mens, z95):
    spend_lift_interval = spend_mens.select(
        pl.col("gap").cast(pl.Float64).alias("extra_spend_per_customer"),
        (pl.col("gap") - z95 * pl.col("std_error_spend"))
        .cast(pl.Float64)
        .alias("low"),
        (pl.col("gap") + z95 * pl.col("std_error_spend"))
        .cast(pl.Float64)
        .alias("high"),
        pl.col("std_error_spend").cast(pl.Float64),
        pl.col("t_score").cast(pl.Float64),
    )
    spend_lift_interval
    return (spend_lift_interval,)


@app.cell
def split_fairness(chi_square_test):
    split_fairness = {
        "groups": chi_square_test.select(
            pl.col("segment"),
            pl.col("count").cast(pl.Int32).alias("customers"),
            pl.col("expected").cast(pl.Float64).alias("expected"),
        )
        .sort("segment")
        .to_dicts(),
        "total": int(chi_square_test["count"].sum()),
        "chi_square": float(chi_square_test["chi_square"][0]),
        "pvalue": float(chi_square_test["pvalue"][0]),
        "degrees_of_freedom": chi_square_test.height - 1,
    }
    split_fairness
    return


@app.cell
def data_model(
    dim_channel,
    dim_history_segment,
    dim_segment,
    dim_zip_code,
    gold_customers,
):
    data_model = {
        "fact": {
            "table": "gold_customers",
            "rows": gold_customers.height,
            "columns": len(gold_customers.columns),
            "measures": ["visit", "conversion", "spend"],
        },
        "dimensions": [
            {
                "table": "dim_segment",
                "key": "key_segment",
                "attribute": "segment",
                "rows": dim_segment.height,
            },
            {
                "table": "dim_channel",
                "key": "key_channel",
                "attribute": "channel",
                "rows": dim_channel.height,
            },
            {
                "table": "dim_zip_code",
                "key": "key_zip_code",
                "attribute": "zip_code",
                "rows": dim_zip_code.height,
            },
            {
                "table": "dim_history_segment",
                "key": "key_history_segment",
                "attribute": "history_segment",
                "rows": dim_history_segment.height,
            },
        ],
    }
    data_model
    return


@app.cell
def comparison_table(
    cutoff_three,
    purchases_mens,
    purchases_mens_vs_womens,
    purchases_womens,
    results_after,
    spend_mens,
    spend_mens_vs_womens,
    spend_womens,
    visits_mens,
    visits_mens_vs_womens,
    visits_womens,
):
    _averages = {row["segment"]: row for row in results_after.to_dicts()}
    _metric_columns = {
        "visits": "avg_visit",
        "purchases": "avg_conversion",
        "spend": "avg_spend",
    }
    _score_frames = {
        ("visits", 0): visits_mens,
        ("visits", 1): visits_womens,
        ("visits", 2): visits_mens_vs_womens,
        ("purchases", 0): purchases_mens,
        ("purchases", 1): purchases_womens,
        ("purchases", 2): purchases_mens_vs_womens,
        ("spend", 0): spend_mens,
        ("spend", 1): spend_womens,
        ("spend", 2): spend_mens_vs_womens,
    }
    _comparisons = [
        ("Men's email vs no email", "Mens E-Mail", "No E-Mail"),
        ("Women's email vs no email", "Womens E-Mail", "No E-Mail"),
        ("Men's email vs women's email", "Mens E-Mail", "Womens E-Mail"),
    ]
    _rows = []
    for _index, (_label, _treatment, _control) in enumerate(_comparisons):
        for _metric, _column in _metric_columns.items():
            _frame = _score_frames[(_metric, _index)]
            _score_column = "z_score" if "z_score" in _frame.columns else "t_score"
            _score = float(_frame[_score_column][0])
            _difference = float(
                _averages[_treatment][_column] - _averages[_control][_column]
            )
            _rows.append(
                {
                    "comparison": _label,
                    "treatment": _treatment,
                    "control": _control,
                    "metric": _metric,
                    "difference": _difference,
                    "score": _score,
                    "proven": bool(abs(_score) > cutoff_three),
                }
            )
    comparison_table = pl.DataFrame(_rows)
    comparison_table
    return (comparison_table,)


@app.cell
def peeking_summary(
    checked_10_times,
    checked_once,
    peeking_real,
    with_fix,
    z_scores,
):
    _looks = peeking_real.select(
        pl.col("look").cast(pl.Int32),
        pl.col("customers_so_far").cast(pl.Int32),
        pl.col("z_score").cast(pl.Float64),
        pl.col("cutoff").cast(pl.Float64),
        pl.col("can_stop"),
    )
    _crossed = _looks.filter(pl.col("can_stop"))
    peeking_summary = {
        "false_win_rates": [
            {"label": "Checked once, at the end", "rate": float(checked_once)},
            {"label": "Checked 10 times", "rate": float(checked_10_times)},
            {
                "label": "Checked 10 times, stricter cut-offs",
                "rate": float(with_fix),
            },
        ],
        "looks": _looks.to_dicts(),
        "first_crossing": _crossed.to_dicts()[0] if _crossed.height else None,
        "total_customers": int(_looks["customers_so_far"].max()),
        "simulations": int(z_scores.shape[0]),
        "looks_per_test": int(z_scores.shape[1]),
    }
    peeking_summary
    return


@app.cell
def cuped_summary(cuped, cuped_correlation):
    _correlations = cuped_correlation.to_dicts()[0]
    cuped_summary = {
        "correlation_spend": float(_correlations["corr_spend"]),
        "noise_removed_spend": float(_correlations["noise_removed_spend"]),
        "correlation_visit": float(_correlations["corr_visit"]),
        "noise_removed_visit": float(_correlations["noise_removed_visit"]),
        "segments": cuped.select(
            pl.col("segment"),
            pl.col("sd_spend").cast(pl.Float64),
            pl.col("sd_spend_cuped").cast(pl.Float64),
            (1 - pl.col("sd_spend_cuped") / pl.col("sd_spend"))
            .cast(pl.Float64)
            .alias("sd_reduction"),
        )
        .sort("segment")
        .to_dicts(),
    }
    cuped_summary
    return


if __name__ == "__main__":
    app.run()
