import pandas as pd
import json

def profiler_csv(file_path:str) -> dict:
    df = pd.read_csv(file_path)
    file_info = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "duplicate_rows":int(df.duplicated().sum()),
    }
    columns_info = {}
    for col in df.columns:
        series=df[col]
        null_count = int(series.isna().sum())
        null_pct = round((null_count / len(df)) * 100, 2) if len(df) > 0 else 0.0
        col_stats={
            "dtype": str(series.dtype),
            "null_count": null_count,
            "null_pct": null_pct,
            "unique_count": int(series.nunique()),
        }
        if pd.api.types.is_numeric_dtype(series.dtype):
            if series.notna().any():
                col_stats["min"]=float(series.min())
                col_stats["max"]=float(series.max())
                col_stats["median"]=float(series.median())
        else:
                non_null_str = series.dropna().astype(str)
                cleaned_lower = non_null_str.str.strip().str.lower()

                col_stats["simple_values"] = non_null_str.unique()[:5].tolist()
                col_stats["has_whitespace_issues"] = bool((non_null_str != non_null_str.str.strip()).any())
                col_stats["fake_null_count"] = int(cleaned_lower.isin(["n/a","na","null","none","-",""]).sum())
        columns_info[col] = col_stats
    sample_rows = json.loads(df.head(5).to_json(orient="records"))

    return {
        "file_info" : file_info,
         "column_info" : columns_info,
         "simple_rows" : sample_rows,
   }

if __name__ == '__main__':
    report = profiler_csv("data/messy_data.csv")
    print(json.dumps(report, indent=2, ensure_ascii=False))