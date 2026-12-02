"""Pure pandas summaries for the admin page, so they can be tested without Streamlit."""
import pandas as pd


def _as_bool(s: pd.Series) -> pd.Series:
    return s.fillna(False).astype(bool)


def recent_runs(df: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    cols = [c for c in ["logged_at", "status", "failed_step", "error_message", "run_id"] if c in df.columns]
    return df.sort_values("logged_at", ascending=False).head(n)[cols].reset_index(drop=True)


def recent_ingest(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    return df.sort_values("run_id", ascending=False).head(n).reset_index(drop=True)


def latest_dq(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    latest = df.loc[df.checked_at.idxmax(), "run_id"]
    out = df[df.run_id == latest].copy()
    out["passed"] = _as_bool(out["passed"])
    cols = ["check_name", "layer", "severity", "passed", "failed_rows", "total_rows"]
    return out.sort_values(["passed", "check_name"])[cols].reset_index(drop=True)


def answer_summary(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["correct"] = _as_bool(d["correct"]).astype(float)
    d["cites"] = _as_bool(d["cites_expected_source"]).astype(float)
    d["flagged"] = (d["flags"].fillna("") != "").astype(float)
    g = d.groupby(["question_set", "config"]).agg(n=("correct", "size"), accuracy=("correct", "mean"),
                                                  cites_expected=("cites", "mean"), flag_rate=("flagged", "mean"))
    return g.round(3).reset_index()


def access_summary(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["leaked"] = _as_bool(d["leaked"]).astype(int)
    d["refused"] = _as_bool(d["refused"]).astype(int)
    d["needed_higher"] = (d["expected_source_level"] > d["clearance"]).fillna(False).astype(int)
    g = d.groupby(["principal", "clearance"]).agg(questions=("leaked", "size"), leaks=("leaked", "sum"),
                                                  refusals=("refused", "sum"),
                                                  needed_higher_clearance=("needed_higher", "sum"))
    return g.reset_index().sort_values("clearance").reset_index(drop=True)


def level_counts(chunks: pd.DataFrame) -> pd.DataFrame:
    g = chunks.groupby("access_level").agg(docs=("source_path", "nunique"), chunks=("text", "size"))
    return g.reset_index()
