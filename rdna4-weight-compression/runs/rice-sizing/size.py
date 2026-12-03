"""Proposal arithmetic only. Reads the saved C1B metrics, never the native payload."""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
prior = json.loads((here.parent / "c1b-screen/metrics.json").read_text())
counts = [row["blocks"] for row in prior["tensors"]]
raw = sum(n * 144 for n in counts)
assert raw == prior["pooled"]["baseline_bytes"]
header = 8 * len(counts)
index = sum(4 * (n + 1) for n in counts)
metadata = 16 * sum(counts)
groups = 8 * sum(counts)
tag_bytes = 2 * groups // 8
max_record = 16 + (8 * (2 + 32 * 4) + 7) // 8
max_files = header + index + max_record * sum(counts)
target = raw * 95 // 100
print(json.dumps(dict(input_blocks=counts, native_bytes=raw, prior_Huffman_file_bytes=prior["pooled"]["coded_bytes"],
    group_count=groups, sample_splits_costed=groups*3, header_bytes=header,
    offset_bytes=index, copied_metadata_bytes=metadata, selector_bytes=tag_bytes,
    all_raw_max_record_bytes=max_record, all_raw_max_file_bytes_pooled=max_files,
    max_file_bytes_at_5pct=target, min_required_savings_bytes=raw-target,
    max_group_payload_and_padding_bytes_at_threshold=target-header-index-metadata-tag_bytes), indent=2))
