from numbers import Real, Integral


def to_markdown_table(
        dictionary: dict[dict],
        first_column_name: str = "Experiment",
    ) -> str:
    """
    Convert a dictionary of evaluation results into a markdown table.

    Parameters
    ----------
    dictionary : dict[dict]
        A dictionary where keys are experiment names and values are dictionaries of metric results.
    
    Returns
    -------
    str
        A string representing the markdown table.
    """
    # Union of all metric names, in the order first seen
    metrics = list(dict.fromkeys(m for r in dictionary.values() for m in r))
    lines = [
        _make_row([first_column_name, *metrics]),
        _make_row(["---"] * (len(metrics) + 1)),
    ]
    for name, results in dictionary.items():
        lines.append(_make_row([name, *(results.get(m, "N/A") for m in metrics)]))

    return "\n".join(lines) + "\n"


def _make_row(cells: list) -> str:
    """
    Create a markdown table row from a list of cell values.

    Parameters
    ----------
    cells : list
        List of cell values for the row.

    Returns
    -------
    str
        A string representing the markdown table row.
    """
    return "| " + " | ".join(_format_value(c) for c in cells) + " |"


def _format_value(value: any) -> str:
    """
    Format a value for display in a markdown table.

    Parameters
    ----------
    value : any
        The value to format.

    Returns
    -------
    str
        The formatted string representation of the value.
    """
    if isinstance(value, Real) and not isinstance(value, Integral):
        return f"{value:.4f}"
    
    return str(value).replace("|", "\\|")
