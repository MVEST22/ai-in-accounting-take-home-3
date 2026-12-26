import csv, math
from pathlib import Path
root=Path(__file__).resolve().parent/"results"
with (root/"raw_responses.csv").open(encoding="utf-8",newline="") as f:
    rows={(r["id"],r["format"]):r for r in csv.DictReader(f) if r["status"]=="ok"}
summary=[]
for discipline in ("all","financial","management"):
    for fmt in ("mcq","open"):
        group=[r for r in rows.values() if r["format"]==fmt and (discipline=="all" or r["discipline"]==discipline)]
        n=len(group); c=sum(int(r["correct"]) for r in group)
        summary.append(dict(discipline=discipline,format=fmt,n=n,correct=c,accuracy=c/n if n else ""))
with (root/"summary.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
pairs=[(int(r["correct"]),int(rows[(i,"open")]["correct"])) for (i,fmt),r in rows.items() if fmt=="mcq" and (i,"open") in rows]
b=pairs.count((1,0));c=pairs.count((0,1));n=b+c
p=min(1,2*sum(math.comb(n,k) for k in range(min(b,c)+1))/2**n)
report=f"Complete pairs: {len(pairs)}/40\nMCQ only correct: {b}\nOpen only correct: {c}\nExact McNemar p-value: {p:.6f}\n"
(root/"paired_test.txt").write_text(report)
for r in summary: print(r)
print(report)
