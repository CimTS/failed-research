"""Check the predeclared integer identities and E2M1 table using Python integers."""
import json
from pathlib import Path

config = json.loads(Path("config.json").read_text())
lo, hi = -(1<<31), (1<<31)-1
codes = []
for bits in range(16):
    sign, exp, frac = bits>>3, (bits>>1)&3, bits&1
    twice = frac if exp==0 else (2+frac) << (exp-1)
    codes.append({"bits":bits, "negative":bool(sign), "doubled":-twice if sign else twice})
values = [c["doubled"] for c in codes]
table_errors = sum(v != wanted for v,wanted in zip(values,config["expected_doubled"],strict=True))
signed_zeros = [c["bits"] for c in codes if c["doubled"]==0 and c["negative"]]
plane_errors = 0
for x in range(-128,128):
    byte = x & 255
    h, l = byte>>4, byte&15
    if h & 8:
        h -= 16
    plane_errors += not (-8 <= h <= 7 and 0 <= l <= 15 and 16*h+l==x and (h,l)==divmod(x,16))

cases = []
errors = 0
for name, b_lo, b_hi in [("s8_s8",-128,127),("s8_u8",0,255)]:
    products = [a*b for a in range(-128,128) for b in range(b_lo,b_hi+1)]
    pmin,pmax = min(products),max(products)
    errors += (pmin,pmax) != tuple(config["product_extrema"][name])
    for initial in [0,lo,hi]:
        endpoints = [initial + config["K"]*p for p in (pmin,pmax)]
        flags = [endpoints[0]<lo,endpoints[1]>hi]
        errors += flags != [initial==lo,initial==hi]
        crossings = []
        for step,rail in [(pmin,lo),(pmax,hi)]:
            first = (rail-initial)//step+1
            prev,after = initial+(first-1)*step,initial+first*step
            ok = lo<=prev<=hi and ((after<lo) if step<0 else (after>hi))
            errors += not ok
            crossings.append({"step":step,"first_overflow_K":first,"preceding_safe_value":prev,"first_outside_value":after,"pass":ok})
        cases.append({"operands":name,"product_extrema":[pmin,pmax],"initial":initial,"K":config["K"],
                      "I32_math_bounds":endpoints,"below_min_above_max":flags,"crossings":crossings})
counts = {"numeric_table":table_errors,"planes":plane_errors,"bounds":errors}
ok = not any(counts.values()) and signed_zeros==[8] and len(set(values))==15 and all(-128<=n<=127 for n in values) and any(n>7 or n< -8 for n in values)
result = {"valid":ok,"encodings":codes,"distinct_numeric_values":len(set(values)),"negative_zero_codes":signed_zeros,
          "plane_inputs":256,"mismatch_counts":counts,"accumulation":cases}
Path("metrics.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps({"pass":ok,"mismatches":counts,"cases":len(cases)}))
raise SystemExit(0 if ok else 1)
