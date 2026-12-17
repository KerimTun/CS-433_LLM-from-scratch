import sys, statistics as st
sys.path.insert(0, 'report/scripts')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import P1, BRIEF_BASELINE
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'legend.fontsize': 7.5, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False})
W = 3.45
# ---- Figure 1: final score per Phase 1 experiment
order = ["E0","E1b","E1","E2","E2b","E3","E4","E5"]
lab = {e: e for e in order}
col = {"E0":"#8c8c8c","E1b":"#7fa7d6","E1":"#2f6db3","E2":"#d9a35b","E2b":"#e8c48f","E3":"#c0703a","E4":"#2e8b57","E5":"#1b5e3a"}
fig, ax = plt.subplots(figsize=(W, 1.95))
for i, e in enumerate(order):
    f = [r[4] for r in P1[e]]
    ax.bar(i, st.mean(f), color=col[e], width=0.68, zorder=2)
    ax.scatter([i + d for d in (-0.15, 0, 0.15)[:len(f)]], f, s=9, color='black', zorder=3)
    ax.text(i, max(f) + 0.35, f"{st.mean(f):.2f}", ha='center', va='bottom', fontsize=7.5)
ax.axhline(BRIEF_BASELINE, ls='--', lw=0.9, color='#b22222', zorder=1)
ax.text(3.0, BRIEF_BASELINE + 0.3, "baseline 8.87", ha='center', va='bottom', fontsize=7, color='#b22222')
ax.set_xticks(range(len(order))); ax.set_xticklabels([lab[e] for e in order], fontsize=8)
ax.set_ylabel("Final score S (0-100)"); ax.set_ylim(0, 16.5); ax.yaxis.grid(True, lw=0.4, alpha=0.5, zorder=0)
fig.tight_layout(pad=0.3); fig.savefig('report/figures/phase1_final.pdf', bbox_inches='tight', pad_inches=0.02); plt.close(fig)

# ---- Figure 2: per-subset accuracy, E0/E1/E4/E5 (mean of 3 runs, error bar = SD over runs)
sel = ["E0","E1","E4","E5"]; subs = ["MBPP\nEasy","Python\nMath","Arith-\nmetic","GSM8K\nEasy"]
fig, ax = plt.subplots(figsize=(W, 2.05))
w = 0.2
for k, e in enumerate(sel):
    cols = list(zip(*P1[e]))[:4]
    m = [st.mean(c) for c in cols]; s = [st.stdev(c) for c in cols]
    xs = [j + (k - 1.5) * w for j in range(4)]
    ax.bar(xs, m, w, yerr=s, color=col[e], label={"E0":"E0","E1":"E1 (text math)","E4":"E4 (Python math)","E5":"E5 (hybrid)"}[e],
           error_kw=dict(lw=0.7, capsize=1.5), zorder=2)
ax.set_xticks(range(4)); ax.set_xticklabels(subs, fontsize=7.5)
ax.set_ylabel("Accuracy (%)"); ax.yaxis.grid(True, lw=0.4, alpha=0.5, zorder=0); ax.set_ylim(0, 48)
ax.legend(ncol=4, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), handlelength=1.0, columnspacing=0.7, handletextpad=0.4, fontsize=7)
fig.tight_layout(pad=0.3); fig.savefig('report/figures/phase1_subsets.pdf', bbox_inches='tight', pad_inches=0.02); plt.close(fig)
print("ok")
