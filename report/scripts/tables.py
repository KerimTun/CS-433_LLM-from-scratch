import statistics as st, sys
sys.path.insert(0, 'report/scripts')
from data import P1, P2
def ms(x): return (st.mean(x), st.stdev(x) if len(x)>1 else float('nan'))
for e, runs in P1.items():
    cols = list(zip(*runs))
    code = [(r[0]+r[1])/2 for r in runs]; math_=[(r[2]+r[3])/2 for r in runs]
    out=[]
    for c in cols[:4]+[code,math_,cols[4]]:
        m,s=ms(c); out.append(f"{m:5.2f}±{s:4.2f}")
    # check final = (code+math)/2
    chk=[abs((cd+mt)/2 - r[4])<0.02 for cd,mt,r in zip(code,math_,runs)]
    print(e, len(runs), " | ".join(out), "finalcheck", all(chk))
for k,v in P2.items(): m,s=ms(v); print(k, f"{m:.2f}±{s:.2f}")
