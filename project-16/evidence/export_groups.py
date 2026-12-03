"""Convert saved aggregate diagnostic arrays to portable numeric records. No weights or encoders used."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import struct
from pathlib import Path


def export(run, target):
    identities = json.loads(Path(__file__).with_name("local-artifact-identities.json").read_text())
    def doubles(name):
        data = (run / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == identities["runs/h1h2/"+name]["sha256"]
        return [x for x, in struct.iter_unpack("<d", data)]

    operands = doubles("operands.f64")
    errors = doubles("errors.f64")
    metrics = json.loads((run / "metrics.json").read_text())
    arms = metrics["raw_schema"]["arms"]
    modes = metrics["raw_schema"]["modes"]
    count = 4*256*16
    assert len(operands) == len(modes)*count*3 and len(errors) == len(arms)*count*2
    cols = ["tile","row_in_tile","group32","original_energy"]
    cols += [f"crest{size}_{m}" for size in (32,256) for m in modes]
    cols += [f"{kind}_{a}" for a in arms for kind in ("original_SSE","operand_SSE")]
    def crest(m, first, groups):
        base = 3*(m*count+first)
        subset = operands[base:base+3*groups]
        energy = sum(subset[2::3])
        peak = max(-min(subset[0::3]), max(subset[1::3]))
        return peak / math.sqrt(energy/(32*groups)) if energy else ""
    with target.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb",mtime=0) as archive:
        with io.TextIOWrapper(archive, encoding="ascii", newline="") as stream:
            writer = csv.writer(stream,lineterminator="\n")
            writer.writerow(cols)
            for i in range(count):
                t,j = divmod(i,4096)
                row,g = divmod(j,16)
                values = [t,row,g,operands[3*i+2]]
                values += [crest(m,i,1) for m in range(len(modes))]
                values += [crest(m,i,8) if g%8==0 else "" for m in range(len(modes))]
                for arm in range(len(arms)):
                    p = 2*(arm*count+i)
                    values.extend(errors[p:p+2])
                writer.writerow(values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historical_run",type=Path)
    parser.add_argument("output_csv_gz",type=Path)
    args = parser.parse_args()
    export(args.historical_run,args.output_csv_gz)
