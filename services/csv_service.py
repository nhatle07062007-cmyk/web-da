import base64
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MAX_FILE_SIZE = 15 * 1024 * 1024
MAX_ROWS = 300_000
MAX_COLUMNS = 200


def read_csv_bytes(content: bytes, separator: str = "auto", decimal: str = ".") -> pd.DataFrame:
    if len(content) > MAX_FILE_SIZE:
        raise ValueError("File vượt giới hạn 15 MB.")
    for encoding in ["utf-8-sig", "utf-8", "cp1258", "latin1"]:
        try:
            options = dict(encoding=encoding, decimal=decimal)
            if separator == "auto":
                options.update(sep=None, engine="python")
            else:
                options.update(sep=separator)
            df = pd.read_csv(io.BytesIO(content), **options)
            if df.empty:
                raise ValueError("File không chứa dữ liệu.")
            if len(df) > MAX_ROWS:
                raise ValueError(f"File vượt giới hạn {MAX_ROWS:,} dòng.")
            if df.shape[1] > MAX_COLUMNS:
                raise ValueError(f"File vượt giới hạn {MAX_COLUMNS} cột.")
            return df
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    raise ValueError("Không đọc được CSV; kiểm tra mã hóa và dấu phân cách.")


def compute_summary(df: pd.DataFrame) -> list[dict]:
    rows = []
    for col in df.columns:
        rows.append({
            "column": str(col),
            "dtype": str(df[col].dtype),
            "valid": int(df[col].notna().sum()),
            "missing": int(df[col].isna().sum()),
            "nunique": int(df[col].nunique(dropna=True)),
        })
    return rows


def compute_descriptive_stats(df: pd.DataFrame, columns: list[str]) -> list[dict]:
    selected = columns or list(df.columns)
    rows = []
    for col in selected:
        if col not in df.columns:
            continue
        series = df[col]
        numeric = pd.to_numeric(series, errors="coerce")
        has_num = numeric.notna().sum() > 0
        rows.append({
            "column": str(col),
            "count": int(series.count()),
            "missing": int(series.isna().sum()),
            "nunique": int(series.nunique(dropna=True)),
            "mean": round(float(numeric.mean()), 4) if has_num else None,
            "std": round(float(numeric.std()), 4) if has_num else None,
            "min": round(float(numeric.min()), 4) if has_num else None,
            "q1": round(float(numeric.quantile(0.25)), 4) if has_num else None,
            "median": round(float(numeric.median()), 4) if has_num else None,
            "q3": round(float(numeric.quantile(0.75)), 4) if has_num else None,
            "max": round(float(numeric.max()), 4) if has_num else None,
        })
    return rows


def render_chart_base64(
    df: pd.DataFrame,
    chart_type: str,
    x_col: str,
    y_col: str,
    bins: int = 20,
) -> str:
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    try:
        if chart_type == "hist":
            vals = pd.to_numeric(df[y_col], errors="coerce").dropna()
            ax.hist(vals, bins=bins, edgecolor="black", alpha=0.75)
            ax.set(xlabel=y_col, ylabel="Tần số", title=f"Histogram của {y_col}")
        elif chart_type == "box":
            vals = pd.to_numeric(df[y_col], errors="coerce").dropna()
            ax.boxplot(vals, tick_labels=[y_col])
            ax.set(ylabel="Giá trị", title=f"Boxplot của {y_col}")
        elif chart_type in {"scatter", "line"}:
            data = df[[x_col, y_col]].copy()
            data[y_col] = pd.to_numeric(data[y_col], errors="coerce")
            data = data.dropna()
            if chart_type == "scatter":
                ax.scatter(data[x_col], data[y_col], alpha=0.7)
            else:
                ax.plot(data[x_col], data[y_col], marker="o", markersize=3)
            ax.set(xlabel=x_col, ylabel=y_col, title=f"{y_col} theo {x_col}")
        else:
            data = df[[x_col, y_col]].copy()
            data[y_col] = pd.to_numeric(data[y_col], errors="coerce")
            grouped = data.dropna().groupby(x_col)[y_col].mean().head(30)
            grouped.plot(kind="bar", ax=ax, color="#338eda")
            ax.set(xlabel=x_col, ylabel=f"Trung bình {y_col}", title=f"Trung bình {y_col} theo {x_col}")
        ax.grid(alpha=0.2)
        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")
    finally:
        plt.close(fig)
