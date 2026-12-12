"""Read-only AST inventory of structured logging producers and literal fields."""
import ast
import argparse
from pathlib import Path


def inventory(root):
    rows = []
    for directory in ("agent", "tui", "utils"):
        for path in sorted((root / directory).rglob("*.py")):
            if path.name == "api_client copy.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                name = getattr(node.func, "attr", getattr(node.func, "id", ""))
                if name not in {"log", "_log", "log_event", "log_api_record", "log_to_jsonl"}:
                    continue
                for arg in node.args:
                    if isinstance(arg, ast.Dict):
                        fields = {k.value: v for k, v in zip(arg.keys, arg.values)
                                  if isinstance(k, ast.Constant) and isinstance(k.value, str)}
                        event = fields.get("event")
                        event = event.value if isinstance(event, ast.Constant) else "API/variable"
                        rows.append((str(path.relative_to(root)).replace("\\", "/"), node.lineno,
                                     event, sorted(fields)))
    return sorted(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = inventory(Path(__file__).resolve().parents[1])
    lines = ["# Current structured log fields", "",
             "Generated from source AST, not runtime/private log data. Dynamic level messages and lifecycle gaps are described in logging_sql.md. Regenerate with utils/audit_logging.py --output docs/logging_event_inventory.md.", "",
             "| Source | Event | Fields |", "| --- | --- | --- |"]
    for path, line, event, fields in rows:
        lines.append(f"| {path}:{line} | {event} | {', '.join(fields)} |")
    if args.output:
        args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote {len(rows)} structured producer sites to {args.output}")
    else:
        print("\n".join(lines))
