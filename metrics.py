"""Deterministic financial calculator (used by the MCP calculate_metric tool)."""
import re

METRICS = ("pct_change", "ratio", "sum", "mean")


def parse_number(x) -> float:
    """Accepts 1234, '1,234.5', '$1,234', '(1,234)' (negative), '12%'."""
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    s = str(x).strip()
    neg = s.startswith("(") and s.endswith(")")
    s = re.sub(r"[,$%\s()]", "", s)
    if s.startswith("-"):
        neg, s = True, s[1:]
    if not re.fullmatch(r"\d+(\.\d+)?", s):
        raise ValueError(f"not a number: {x!r}")
    v = float(s)
    return -v if neg else v


def calculate_metric(metric: str, values) -> dict:
    """pct_change: values=[old, new] -> (new-old)/|old|*100.  ratio: [numerator, denominator].
    sum / mean: any number of values."""
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; choose from {METRICS}")
    nums = [parse_number(v) for v in values]
    if metric in ("pct_change", "ratio") and len(nums) != 2:
        raise ValueError(f"{metric} needs exactly 2 values")
    if metric in ("sum", "mean") and not nums:
        raise ValueError(f"{metric} needs at least 1 value")
    if metric == "pct_change":
        if nums[0] == 0:
            raise ValueError("pct_change undefined when the starting value is 0")
        result = (nums[1] - nums[0]) / abs(nums[0]) * 100
    elif metric == "ratio":
        if nums[1] == 0:
            raise ValueError("ratio undefined when the denominator is 0")
        result = nums[0] / nums[1]
    elif metric == "sum":
        result = sum(nums)
    else:
        result = sum(nums) / len(nums)
    return {"metric": metric, "inputs": nums, "result": result}
