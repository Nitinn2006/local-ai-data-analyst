import json
import sys
from .profiler import profiler_csv


def main() -> None:
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/messy_data.csv"
    print(json.dumps(profiler_csv(csv_path), indent=2, ensure_ascii=False))
