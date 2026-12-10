"""Render the README history example from the synthetic qualification fixture."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sonde", default="sonde-llm")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
with TemporaryDirectory() as tmp:
    directory = Path(tmp)
    releases = []
    for i, factor in enumerate((0.71, 0.81, 0.85, 0.76, 0.88, 0.97, 1.0), 1):
        receipt = json.loads((ROOT / "tests/fixtures/sample_receipt.json").read_bytes())
        receipt["created_utc"] = f"2026-01-{i:02}T00:00:00Z"
        receipt["kv_pool_tokens"] = (900_000 if i < 3 else 1_200_000) + i * 18_000
        for cell in receipt["cells"]:
            for key in ("decode_tok_s_p50", "decode_aggregate_tok_s", "prefill_tok_s"):
                if cell.get(key) is not None:
                    cell[key] *= factor
            if cell.get("ttft_s_p50") is not None:
                cell["ttft_s_p50"] /= factor
                cell["ttft_s_p99"] = cell["ttft_s_p50"] * (2.5 if i == 3 else 1.6)
        filename = f"release-{i}.json"
        (directory / filename).write_text(json.dumps(receipt))
        row = {"source": filename, "label": f"v{i}"}
        if i == 1:
            row.update(floor_method="Mixed prompts", prefill_method="Fixed depth ramp")
        if i == 4:
            row["floor_method"] = "Longer reasoning prompts"
        releases.append(row)
    spec = directory / "chart.json"
    spec.write_text(json.dumps({"title": "Serving history · synthetic example", "releases": releases}))
    subprocess.run([args.sonde, "history", str(directory), "--chart-spec", str(spec), "--chart-out", str(args.out)],
                   check=True, stdout=subprocess.DEVNULL)
