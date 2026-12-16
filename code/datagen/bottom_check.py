"""Check whether the bottom dead zone is removed."""
import csv, glob
for f in sorted(glob.glob("out_v2/cav_*.radius.csv")):
    rows = list(csv.reader(open(f)))
    col = [float(r[-1]) for r in rows[1:]]      # First row = cavity floor; last column = final time
    q = len(col) // 4
    print(f, " bottom-quarter max r =", round(max(col[:q]), 2), "ft")
