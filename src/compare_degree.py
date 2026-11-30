"""Final analysis: compare in- and out-degree between emergency and elective networks.

Run from the repo root (after src.clean_data):   python3 -m src.compare_degree

What this script does
1. Removes "entry stays", the place a patient waits before inpatient care starts:
     - the Emergency Department, when it is an admission's first stay (emergency only)
     - the Discharge Lounge, when it is an admission's first stay (elective only;
       it is used as a pre-operative holding area, see data/README.md)
   Both networks then contain only inpatient care units, so neither cohort gets
   extra edges just from how it enters the hospital.
2. Writes a cohort table (admissions, patients, units, transfers per cohort).
3. Equal-size bootstrap: 1,000 times, draw 31 admissions with replacement from each
   cohort (31 = size of the elective cohort), rebuild both networks, and record
   in-degree and out-degree. Reports each cohort's mean and 95% interval and the
   emergency minus elective difference.
4. Runs the same comparison two more ways as sensitivity checks:
     - keeping the entry stays (all units)
     - strict cohorts (EW EMER. + DIRECT EMER. vs. ELECTIVE only)

Outputs
    results/cohort_table.csv
    results/full_network_degree.csv     degree summary of the full networks
    results/bootstrap_raw.csv           one row per resample, cohort, analysis
    results/bootstrap_summary.csv       means, 95% intervals, differences
    figures/bootstrap_degree.png
    figures/networks_inpatient_units.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.build_networks import (COHORTS, COLORS, GRID, MUTED, TEXT, build_network,
                                circle_positions, draw_network)
from src.clean_data import NON_UNITS
from src.config import DATA_DIR, FIGURES_DIR, RESULTS_DIR

N_BOOT = 1000
SEED = 3891

# Metrics recorded for every network. Mean in-degree always equals mean
# out-degree (every edge leaves one unit and enters another), so it is one
# number; the median and max show how in- and out-degree are spread across units.
METRICS = ["nodes", "edges", "mean_degree", "median_in_degree", "median_out_degree",
           "max_in_degree", "max_out_degree"]


# ---------------------------------------------------------------------------
# 1. Entry stays and transitions
# ---------------------------------------------------------------------------
def flag_entry_stays(stays):
    first = stays["stay_seq"] == 1
    ed = first & (stays["careunit"] == "Emergency Department")
    lounge = first & (stays["careunit"] == "Discharge Lounge")
    return stays.assign(is_entry=ed | lounge)


def transitions_from(stays):
    """Consecutive unit-to-unit moves (same logic as clean_data.build_transitions)."""
    s = stays.sort_values(["hadm_id", "stay_seq"]).copy()
    s["to_unit"] = s.groupby("hadm_id")["careunit"].shift(-1)
    e = s.dropna(subset=["to_unit"]).rename(columns={"careunit": "from_unit"})
    e = e[~e["from_unit"].isin(NON_UNITS) & ~e["to_unit"].isin(NON_UNITS)]
    return e[["hadm_id", "cohort", "from_unit", "to_unit"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Network metrics
# ---------------------------------------------------------------------------
def network_metrics(edges):
    G = build_network(edges)
    if G.number_of_nodes() == 0:
        return dict.fromkeys(METRICS, 0)
    ind = np.array([d for _, d in G.in_degree()])
    outd = np.array([d for _, d in G.out_degree()])
    return {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "mean_degree": ind.mean(),
        "median_in_degree": np.median(ind),
        "median_out_degree": np.median(outd),
        "max_in_degree": ind.max(),
        "max_out_degree": outd.max(),
    }


# ---------------------------------------------------------------------------
# 3. Cohort table
# ---------------------------------------------------------------------------
def cohort_table(adm, stays, edges_all, edges_inpt):
    rows = {}
    for c in COHORTS:
        a = adm[adm.cohort == c]
        s = stays[stays.cohort == c]
        ea, ei = edges_all[edges_all.cohort == c], edges_inpt[edges_inpt.cohort == c]
        rows[c] = {
            "Admissions": len(a),
            "Patients": a.subject_id.nunique(),
            "Admissions starting in ED": int((a.first_unit == "Emergency Department").sum()),
            "Admissions starting in Discharge Lounge": int((a.first_unit == "Discharge Lounge").sum()),
            "Care units visited, all": s.careunit.nunique(),
            "Care units visited, inpatient only": s.loc[~s.is_entry, "careunit"].nunique(),
            "Network nodes, all": build_network(ea).number_of_nodes(),
            "Network nodes, inpatient only": build_network(ei).number_of_nodes(),
            "Transfers, all": len(ea),
            "Transfers, inpatient only": len(ei),
            "Network edges, all": build_network(ea).number_of_edges(),
            "Network edges, inpatient only": build_network(ei).number_of_edges(),
            "Age, median [IQR]": f"{a.age.median():.0f} [{a.age.quantile(.25):.0f}-{a.age.quantile(.75):.0f}]",
            "Female, n (%)": f"{(a.gender == 'F').sum()} ({(a.gender == 'F').mean():.0%})",
            "Length of stay (days), median [IQR]": f"{a.los_days.median():.1f} [{a.los_days.quantile(.25):.1f}-{a.los_days.quantile(.75):.1f}]",
            "Diagnoses, median [IQR]": f"{a.n_diagnoses.median():.0f} [{a.n_diagnoses.quantile(.25):.0f}-{a.n_diagnoses.quantile(.75):.0f}]",
            "In-hospital death, n (%)": f"{a.hospital_expire_flag.sum()} ({a.hospital_expire_flag.mean():.0%})",
        }
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Equal-size bootstrap
# ---------------------------------------------------------------------------
def bootstrap(adm, edges, analysis, n, rng):
    edges_by_adm = {h: g for h, g in edges.groupby("hadm_id")}
    empty = edges.iloc[:0]
    rows = []
    for c in COHORTS:
        ids = adm.loc[adm.cohort == c, "hadm_id"].to_numpy()
        for b in range(N_BOOT):
            draw = rng.choice(ids, size=n, replace=True)
            e = pd.concat([edges_by_adm.get(h, empty) for h in draw])
            rows.append({"analysis": analysis, "cohort": c, "resample": b,
                         **network_metrics(e)})
    return pd.DataFrame(rows)


def summarize_bootstrap(raw):
    out = []
    for analysis, d in raw.groupby("analysis", sort=False):
        wide = d.pivot(index="resample", columns="cohort", values=METRICS)
        for m in METRICS:
            em, el = wide[(m, "emergency")], wide[(m, "elective")]
            diff = em - el
            out.append({
                "analysis": analysis, "metric": m,
                "emergency_mean": em.mean(),
                "emergency_95": f"{em.quantile(.025):.2f} to {em.quantile(.975):.2f}",
                "elective_mean": el.mean(),
                "elective_95": f"{el.quantile(.025):.2f} to {el.quantile(.975):.2f}",
                "difference_mean": diff.mean(),
                "difference_95": f"{diff.quantile(.025):.2f} to {diff.quantile(.975):.2f}",
                "share_emergency_higher": (diff > 0).mean(),
                "share_tied": (diff == 0).mean(),
            })
    return pd.DataFrame(out).round(3)


# ---------------------------------------------------------------------------
# 5. Figures
# ---------------------------------------------------------------------------
def style(ax):
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_bootstrap(raw, path, n):
    d = raw[raw.analysis == "primary"]
    panels = [("mean_degree", "Mean in-degree = mean out-degree"),
              ("max_in_degree", "Max in-degree (busiest receiving unit)"),
              ("max_out_degree", "Max out-degree (busiest sending unit)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (m, title) in zip(axes, panels):
        lo, hi = d[m].min(), d[m].max()
        bins = np.arange(np.floor(lo) - 0.5, np.ceil(hi) + 1, 0.5 if m == "mean_degree" else 1)
        if m == "mean_degree":
            bins = np.linspace(lo, hi, 30)
        for c in COHORTS:
            v = d.loc[d.cohort == c, m]
            ax.hist(v, bins=bins, color=COLORS[c], alpha=0.55, label=c.capitalize())
            ax.axvline(v.mean(), color=COLORS[c], linewidth=1.5)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        style(ax)
    axes[0].set_ylabel("Resamples", color=MUTED, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"{N_BOOT} bootstrap resamples of {n} admissions per cohort, "
                 "inpatient units only (vertical line = mean)",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_networks(edges, adm, path):
    graphs = {c: build_network(edges[edges.cohort == c]) for c in COHORTS}
    all_units = set(graphs["emergency"]) | set(graphs["elective"])
    pos = circle_positions(all_units)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6))
    for ax, c in zip(axes, COHORTS):
        G = graphs[c]
        draw_network(ax, G, pos, all_units, c,
                     f"{c.capitalize()} admissions  ·  {(adm.cohort == c).sum()} admissions, "
                     f"{G.number_of_nodes()} units, {G.number_of_edges()} edges")
    fig.text(0.01, 0.02, "Inpatient units only: first stays in the ED and the "
             "pre-admission Discharge Lounge removed. Node size = in-degree + "
             "out-degree. Edge width = number of transfers. MIMIC-IV demo v2.2.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    rng = np.random.default_rng(SEED)
    adm = pd.read_csv(DATA_DIR / "admissions_clean.csv")
    stays = flag_entry_stays(pd.read_csv(DATA_DIR / "unit_stays.csv"))

    edges_all = transitions_from(stays)
    edges_inpt = transitions_from(stays[~stays.is_entry])

    table = cohort_table(adm, stays, edges_all, edges_inpt)
    table.to_csv(RESULTS_DIR / "cohort_table.csv")
    print("Cohort table\n", table.to_string(), "\n")

    full = pd.DataFrame([
        {"version": v, "cohort": c, **network_metrics(e[e.cohort == c])}
        for v, e in [("inpatient units", edges_inpt), ("all units", edges_all)]
        for c in COHORTS])
    full.round(2).to_csv(RESULTS_DIR / "full_network_degree.csv", index=False)
    print("Full networks (not size-matched)\n", full.round(2).to_string(index=False), "\n")

    n = int((adm.cohort == "elective").sum())
    strict = adm[adm.in_strict_cohort]
    n_strict = int((strict.cohort == "elective").sum())
    raw = pd.concat([
        bootstrap(adm, edges_inpt, "primary", n, rng),
        bootstrap(adm, edges_all, "sensitivity: all units", n, rng),
        bootstrap(strict, edges_inpt[edges_inpt.hadm_id.isin(strict.hadm_id)],
                  "sensitivity: strict cohorts", n_strict, rng),
    ])
    raw.to_csv(RESULTS_DIR / "bootstrap_raw.csv", index=False)
    summary = summarize_bootstrap(raw)
    summary.to_csv(RESULTS_DIR / "bootstrap_summary.csv", index=False)
    print(f"Bootstrap (n = {n} per cohort; strict n = {n_strict})")
    print(summary.to_string(index=False))

    plot_bootstrap(raw, FIGURES_DIR / "bootstrap_degree.png", n)
    plot_networks(edges_inpt, adm, FIGURES_DIR / "networks_inpatient_units.png")
    print(f"\nSaved tables to {RESULTS_DIR} and figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
