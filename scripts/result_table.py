from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import soundfile as sf


TableRow = Dict[str, Any]


def _collect_metadata(paths: Iterable[Path]) -> List[TableRow]:
    rows: List[TableRow] = []
    for meta_path in sorted(paths):
        data = json.loads(meta_path.read_text())
        base = data.get("base_name", meta_path.stem.replace("__metadata", ""))
        final_path = Path(data.get("final_path", ""))
        duration = "?"
        sr = data.get("final_sr")
        if final_path.exists():
            try:
                info = sf.info(str(final_path))
                duration = f"{info.frames / max(info.samplerate, 1):.2f}"
                sr = info.samplerate
            except RuntimeError:
                duration = "?"
        rows.append(
            {
                "Base": base,
                "Engine": data.get("separation_engine") or data.get("separation_model"),
                "Models": data.get("separation_model", ""),
                "Enhancer": data.get("enhancer", "-"),
                "Final LUFS": f"{data.get('final_loudness', '–')}",
                "TP (dBFS)": f"{data.get('final_true_peak', '–')}",
                "SR": sr or data.get("sample_rate", "?"),
                "Dur (s)": duration,
                "Output": str(final_path) if final_path else "",
            }
        )
    return rows


def _as_markdown(rows: List[TableRow]) -> str:
    if not rows:
        return "| No data |\n|---|\n"
    headers = list(rows[0].keys())
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        values = [str(row.get(h, "")) for h in headers]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _as_csv(rows: List[TableRow]) -> str:
    if not rows:
        return "Base,Engine,Models,Enhancer,Final LUFS,TP (dBFS),SR,Dur (s),Output"
    headers = list(rows[0].keys())
    out = [",".join(headers)]
    for row in rows:
        out.append(
            ",".join(str(row.get(h, "")) for h in headers)
        )
    return "\n".join(out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize pipeline results in a table")
    parser.add_argument(
        "--pattern",
        default="artifacts/**/*__metadata.json",
        help="Glob for metadata JSON files",
    )
    parser.add_argument(
        "--format",
        choices=["markdown", "csv"],
        default="markdown",
        help="Table output format",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    paths = list(Path().glob(args.pattern))
    rows = _collect_metadata(paths)
    output = _as_markdown(rows) if args.format == "markdown" else _as_csv(rows)
    print(output)


if __name__ == "__main__":
    main()
