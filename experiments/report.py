"""Generate reports/RESULTS.md and reports/figures/*.png from machine-readable results only.

  python experiments/report.py --config full
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import PLANS, ROOT, quality_lookup  # noqa: E402
from atlas import config  # noqa: E402

FIG = ROOT / "reports" / "figures"
POL_ORDER = ["fixed:exact_lexical", "fixed:dense_fast", "fixed:hybrid_light", "fixed:hybrid_full",
             "fixed:hybrid_rerank", "heuristic", "learned", "learned-noload", "learned-noquery"]


def rel(p):
    return str(Path(p).relative_to(ROOT))


def md_table(df, floatfmt="{:.4g}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def paired_bootstrap(a: dict, b: dict, iters=5000, seed=0):
    """Mean of a-b over common keys (unique query ids), 95% CI by resampling queries."""
    keys = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in keys])
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (iters, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), len(keys)


# ------------------------------------------------------------------------------------------ native
def native_section(name):
    nd = ROOT / "results" / "native" / name
    sweep_f = sorted(nd.glob("2*.jsonl"))[-1]
    inter_f = sorted(p for p in nd.glob("interleaved-*.json") if "manifest" not in p.name)[-1]
    sweep = pd.read_json(sweep_f, lines=True)
    inter = json.loads(inter_f.read_text())
    res = pd.DataFrame([r for r in inter["results"] if "engine" in r])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = {"atlas": "#1f77b4", "faiss": "#d62728"}
    for (e, m, c), g in sweep[sweep.kind == "hnsw"][sweep.engine.isin(["atlas", "faiss"])].groupby(["engine", "M", "efc"]):
        g = g.sort_values("ef")
        ax.plot(g.p50_us, g.recall_test, "-o", ms=3, lw=1, alpha=0.45, color=colors[e],
                label=f"{e} sweep" if (m, c) == (8, 100) else None)
    for e, g in res.groupby("engine"):
        ax.scatter(g.p50_us, g.recall_test, s=70, marker="*", color=colors[e], zorder=5, edgecolor="k",
                   label=f"{e} matched-recall (interleaved)")
    ax.set_xscale("log")
    ax.set_xlabel("single-query p50 latency (µs, log)")
    ax.set_ylabel("Recall@10 vs exact (test queries)")
    ax.set_title(f"Native search, {int(sweep.n.iloc[0]):,} × {int(sweep.dim.iloc[0])} ESCI vectors, M2 Pro, 1 thread")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "1_recall_vs_latency.png", dpi=150)
    tab = res[["target", "engine", "M", "efc", "ef", "recall_test", "p50_us", "p99_us", "qps_t1", "qps_t8",
               "build_s_1thread", "index_rss_bytes", "bytes_per_vector"]].copy()
    tab["index_rss_MiB"] = tab.pop("index_rss_bytes") / 2**20
    fa = inter["failure_analysis"]
    lines = [
        "## 1. Custom HNSW vs FAISS at matched recall",
        f"Configurations selected on validation queries from the sweep `{json.loads(inter_f.read_text())['sweep']}`; "
        f"curves below from [{rel(sweep_f)}]({rel(sweep_f)}); timing on 1,000 test queries "
        f"with both indexes in one process, alternating queries ([{rel(inter_f)}]({rel(inter_f)})). Latency includes equal "
        "Python-binding overhead for both engines. Build is single-threaded for both.",
        "", md_table(tab), "",
        "![recall vs latency](figures/1_recall_vs_latency.png)", "",
        "Sweep curves (faint) come from sequential child processes, one engine at a time, and are noisier than the starred "
        "interleaved points.", "",
        f"**ANN failure analysis** (custom, M={fa['config']['M']}, efC={fa['config']['efc']}, ef={fa['config']['ef']}): "
        f"{fa['queries_with_lost_useful_product']} of {fa['test_queries']} test queries lost at least one Exact/Substitute "
        f"product that exact search had in its top 10; {fa['useful_lost_by_ann']} of {fa['useful_in_exact_top10']} "
        f"useful products ({100 * fa['share_of_useful_lost']:.1f}%). Losses cluster: e.g. "
        + "; ".join(f"“{e['query']}” lost {len(e['missed'])}" for e in fa["examples"][:3])
        + ". Whole-cluster misses mean the search converged in the wrong region, not that the tail was truncated.", ""]
    abl = []
    for f in sorted((ROOT / "results" / "ablation").glob("*.json")):
        d = json.loads(f.read_text())
        s = {x["ef"]: x for x in d["sweep"]}[64]
        abl.append({"config": f.stem, "build_s": d["build_s"], "recall": s["recall"], "p50_us": s["p50_us"],
                    "p99_us": s["p99_us"], "qps_1": s["qps"]["1"], "qps_8": s["qps"]["8"]})
    if abl:
        lines += ["**Ablations** (native C++, 100K, M=16 efC=100, ef=64; details in [docs/PROFILE.md](../docs/PROFILE.md)):",
                  "", md_table(pd.DataFrame(abl)), ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------- offline
def offline_section(name):
    s = json.loads((ROOT / "results" / "offline" / name / "summary.json").read_text())["test"]
    rows = []
    label = {"exact_lexical": "lexical only (BM25 + id boost)", "dense_fast": "ANN only (custom HNSW)",
             "hybrid_light": "hybrid light", "hybrid_full": "hybrid (RRF)", "hybrid_rerank": "hybrid + cross-encoder"}
    for p in PLANS:
        m = s[p]
        rows.append({"plan": p, "what": label[p], "NDCG@10": m["ndcg10"],
                     "95% CI": f"[{m['ndcg10_ci95'][0]:.4f}, {m['ndcg10_ci95'][1]:.4f}]", "MRR@10": m["mrr10"],
                     "P@10": m["p10"], "R@10": m["r10"], "R@50": m["r50"], "judged@10": m["judged10"],
                     "NDCG KDD gains": m["ndcg10_kdd"], "NDCG condensed": m["ndcg10_condensed"],
                     "NDCG id queries": m["ndcg10_ident"], "NDCG other": m["ndcg10_non_ident"]})
    n = s[PLANS[0]]
    return "\n".join([
        "## 2. Relevance baselines (unloaded, test queries)",
        f"{n['n_queries']} test queries ({n['n_ident']} contain identifiers). Gains E=3/S=2/C=1/I=0, linear, unjudged=0 "
        "(primary); sensitivity: KDD-Cup gains (E=1, S=0.1, C=0.01) and condensed lists (unjudged removed). "
        "Binary metrics use Exact as the only positive. CI: bootstrap over queries.", "",
        md_table(pd.DataFrame(rows)), ""])


# ----------------------------------------------------------------------------------------- planner
def planner_section(name):
    r = json.loads((ROOT / "results" / "planner" / name / "training_report.json").read_text())
    q = pd.DataFrame([{"plan": p, **v} for p, v in r["quality"].items() if p in PLANS])
    lat = pd.DataFrame([{"plan": p, **v} for p, v in r["latency"].items()])
    c = r["quality"]["val_choice"]
    return "\n".join([
        "## 3. Learned planner: model quality (validation)",
        "Relevance regressors (query features → unloaded NDCG@10, trained on train queries):", "", md_table(q), "",
        f"Unconstrained choice on validation: chosen-plan NDCG {c['ndcg_of_choice']:.4f} vs best fixed "
        f"({c['best_fixed']}) {c['ndcg_best_fixed']:.4f} vs per-query oracle {c['ndcg_oracle']:.4f}. "
        f"Choices: {c['choice_distribution']}.", "",
        "p95 service-time models (query + load features, held-out query groups):", "", md_table(lat), "",
        f"Planner overhead: {r['planner_overhead_ms_per_decision']:.2f} ms per decision (10 model evaluations).", ""])


# ------------------------------------------------------------------------------------------ replay
def load_runs(name):
    rd = ROOT / "results" / "replay" / name
    runs = sorted(p for p in rd.iterdir() if p.is_dir() and (p / "summaries.json").exists())
    summ, recs, series = [], [], {}
    for r in runs:
        s = json.loads((r / "summaries.json").read_text())
        for x in s:
            x["run_dir"] = r.name
        summ += s
        df = pd.read_parquet(r / "records.parquet")
        df["run_dir"] = r.name
        recs.append(df)
        series.update({f"{r.name}|{k}": v for k, v in json.loads((r / "queue_series.json").read_text()).items()})
    S, R = pd.DataFrame(summ), pd.concat(recs, ignore_index=True)
    for df in (S, R):
        if "attempt" not in df:
            df["attempt"] = 0
    S["valid"] = S["valid"].fillna(True).astype(bool) if "valid" in S else True
    keys = ["run_dir", "exp", "policy", "run", "attempt"]
    R = R.merge(S.loc[S.valid, keys], on=keys)  # records of valid attempts only
    return S[S.valid].reset_index(drop=True), R, series, S[~S.valid].reset_index(drop=True)


def replay_section(name, cfg):
    rd = ROOT / "results" / "replay" / name
    cal = json.loads((rd / "calibration.json").read_text())
    ref = json.loads((rd / "reference.json").read_text())
    off = json.loads((ROOT / "results" / "offline" / name / "summary.json").read_text())["test"]
    S, R, series, invalid = load_runs(name)
    quality = quality_lookup(cfg)
    R["ndcg"] = [quality(q, json.loads(t)) if s in ("ok", "late") else None for q, t, s in zip(R.qid, R.top, R.status)]
    R["aware"] = np.where(R.status == "ok", R.ndcg.fillna(0.0).astype(float), 0.0)
    refp = "fixed:" + ref["reference"]
    out = ["## 4. Adaptive planner under load (test queries)",
           f"CPU budget: {cal['workers']} request workers (+ {cal['workers']} dense-branch threads, 1 torch thread each), "
           f"queue capacity 64, deadline 100 ms from scheduled arrival (queue time counts). Closed-loop capacity at "
           f"calibration: " + ", ".join(f"{p} {v['capacity_qps']:.0f} QPS (p95 {v['p95_ms']:.0f} ms)" for p, v in cal["plans"].items())
           + f". Base offered rate {cal['base_rate']} QPS = 0.7 × hybrid_rerank capacity.", "",
           f"**Fixed reference (chosen on validation before the test replay): `{ref['reference']}`** — {ref['why']}. "
           f"Feasible fixed plans on validation: {ref['feasible'] or 'none'}. Unconstrained best offline plan: "
           f"`{ref['unconstrained_best_offline_val']}`.", ""]
    if len(invalid):
        out += [f"**Invalid attempts (excluded from every aggregate below, listed here):** {len(invalid)}. A run is valid "
                "only if the open-loop generator's p99 scheduling lag is ≤ 10 ms (otherwise the offered load was not the "
                "scheduled load, typically because other processes saturated this shared laptop). Each invalid run was "
                "retried with the same seed.", "",
                md_table(invalid[["exp", "policy", "run", "attempt", "sched_lag_ms_p99", "load_avg_1m", "deadline_miss_rate"]]
                         .round(3)), ""]

    P = S[S.exp == "primary"]
    if len(P):
        g = P.groupby("policy")
        agg = pd.DataFrame({
            "runs": g.size(), "miss rate": g.deadline_miss_rate.mean(), "± sd": g.deadline_miss_rate.std(),
            "p50 ms": g.p50_ms.mean(), "p95 ms": g.p95_ms.mean(), "p99 ms": g.p99_ms.mean(), "p99 sd": g.p99_ms.std(),
            "goodput QPS": g.goodput_qps.mean(), "rejected": g.rejection_rate.mean(), "late": g.timeout_rate.mean(),
            "fallback": g.fallback_rate.mean(), "NDCG completed": g.ndcg_completed.mean(),
            "NDCG deadline-aware": g.ndcg_deadline_aware.mean(), "aware sd": g.ndcg_deadline_aware.std(),
            "aware (unique q)": g.ndcg_deadline_aware_unique.mean(), "CPU cores": g.cpu_util_cores.mean(),
            "peak RSS GiB": g.peak_rss_bytes.max() / 2**30, "lag p99 ms": g.sched_lag_ms_p99.max()})
        ref_aware = agg.loc[refp, "NDCG deadline-aware"] if refp in agg.index else np.nan
        agg["retention vs ref (aware/aware)"] = agg["NDCG deadline-aware"] / ref_aware
        agg["retention vs ref offline NDCG"] = agg["NDCG deadline-aware"] / off[ref["reference"]]["ndcg10"]
        agg["vs unconstrained rerank offline"] = agg["NDCG deadline-aware"] / off["hybrid_rerank"]["ndcg10"]
        agg = agg.reindex([p for p in POL_ORDER if p in agg.index]).reset_index()
        n_req = int(P.offered.mean())
        out += [f"### Primary trace: steady → ramp to 3× → 10× burst → recovery (~{n_req:,} requests/run)", "",
                md_table(agg), "",
                f"Unloaded test NDCG@10 for reference: `{ref['reference']}` {off[ref['reference']]['ndcg10']:.4f}; "
                f"unconstrained hybrid_rerank {off['hybrid_rerank']['ndcg10']:.4f}. Deadline-aware NDCG scores every "
                "offered request, giving 0 to rejected, failed and late ones.", ""]
        Rp = R[R.exp == "primary"]
        per = {p: Rp[Rp.policy == p].groupby("qid").aware.mean().to_dict() for p in Rp.policy.unique()}
        boots = []
        for p in ("heuristic", "learned"):
            if p in per and refp in per:
                m, lo, hi, n = paired_bootstrap(per[p], per[refp])
                boots.append({"comparison": f"{p} − {ref['reference']}", "Δ deadline-aware NDCG": m, "95% CI": f"[{lo:.4f}, {hi:.4f}]", "unique queries": n})
        if "learned" in per and "heuristic" in per:
            m, lo, hi, n = paired_bootstrap(per["learned"], per["heuristic"])
            boots.append({"comparison": "learned − heuristic", "Δ deadline-aware NDCG": m, "95% CI": f"[{lo:.4f}, {hi:.4f}]", "unique queries": n})
        if boots:
            out += ["Paired bootstrap over unique held-out queries (per-query mean across runs):", "", md_table(pd.DataFrame(boots)), ""]
        out += [timeline_figure(Rp, series, refp), ""]
        out += [oracle_section(Rp, name), ""]

    W = S[S.exp == "sweep"]
    if len(W):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for p, g in W.groupby("policy"):
            g = g.sort_values("offered_qps")
            ax.plot(g.offered_qps, g.ndcg_deadline_aware, "-o", label=p)
        ax.set_xlabel("offered QPS (steady, 15 s per point)")
        ax.set_ylabel("deadline-aware NDCG@10 (all offered requests)")
        ax.set_title("Relevance delivered within 100 ms vs offered load")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "2_aware_ndcg_vs_qps.png", dpi=150)
        t = W.sort_values(["mult", "policy"])[["mult", "offered_qps", "policy", "deadline_miss_rate", "p99_ms",
                                                 "ndcg_deadline_aware", "fallback_rate"]]
        out += ["### Offered-load sweep (one 15 s run per point)", "", "![aware ndcg vs qps](figures/2_aware_ndcg_vs_qps.png)", "",
                md_table(t), "",
                "`fixed:hybrid_rerank` is not monotone in load: the engine skips rerank whenever the rolling rerank estimate "
                "exceeds the remaining budget (`fallback_rate`). Near idle it reranks most requests and many land just past "
                "100 ms; under load the estimate exceeds the budget, rerank is skipped (and, since skipped calls produce no "
                "new rerank samples, stays skipped), so it degrades to fused hybrid results that finish in time.", ""]
    for prefix, title in (("workload:", "Workload mixes (2× base, one 15 s run each)"),
                          ("fault:", "Fault injection (fault active for the first 10 s of 20 s at 1× base)")):
        X = S[S.exp.str.startswith(prefix)]
        if not len(X):
            continue
        cols = ["exp", "policy", "deadline_miss_rate", "p99_ms", "ndcg_deadline_aware", "ndcg_completed", "fallback_rate", "plans"]
        X = X[cols].sort_values(["exp", "policy"]).copy()
        X["plans"] = X.plans.map(lambda d: ", ".join(f"{k}:{v}" for k, v in sorted(d.items())))
        if prefix == "fault:":
            X["recovery_s"] = [recovery_time(R[(R.exp == e) & (R.policy == p)]) for e, p in zip(X.exp, X.policy)]
        out += [f"### {title}", "", md_table(X), ""]
        if prefix == "fault:":
            out += ["Recovery = seconds after the fault clears until the 1 s rolling deadline-miss rate stays below 5% "
                    "(inf = never within the run).", ""]
    A = S[S.policy.str.startswith("learned-")]
    if len(A):
        base = P[(P.run == 0)].set_index("policy")
        rows = [{"policy": p, "miss": base.at[p, "deadline_miss_rate"], "p99": base.at[p, "p99_ms"],
                 "aware NDCG": base.at[p, "ndcg_deadline_aware"]} for p in ("heuristic", "learned") if p in base.index]
        rows += [{"policy": r.policy, "miss": r.deadline_miss_rate, "p99": r.p99_ms, "aware NDCG": r.ndcg_deadline_aware}
                 for r in A.itertuples()]
        out += ["### Feature ablation (primary trace, seed of run 0)", "", md_table(pd.DataFrame(rows)), ""]
    return "\n".join(out)


def recovery_time(df, clear_at=10.0):
    if not len(df):
        return np.nan
    df = df.assign(sec=df.t_rel.astype(int), miss=(df.status != "ok").astype(float))
    m = df.groupby("sec").miss.mean()
    after = m[m.index >= int(clear_at)]
    for s in after.index:
        if (after.loc[s:] < 0.05).all():
            return float(s - clear_at)
    return float("inf")


def timeline_figure(Rp, series, refp):
    pols = [p for p in (refp, "heuristic", "learned") if p in Rp.policy.unique()]
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for p in pols:
        d = Rp[(Rp.policy == p) & (Rp.run == 0)]
        d = d.assign(sec=d.t_rel.astype(int))
        done = d[d.status.isin(["ok", "late"])]
        p99 = done.groupby("sec").latency_ms.quantile(0.99)
        axes[0].plot(p99.index, p99.values, label=p)
        rdir, att = (d.run_dir.iloc[0], int(d.attempt.iloc[0])) if len(d) else (None, 0)
        key = next((k for k in (f"{rdir}|primary|{p}|0|{att}", f"{rdir}|primary|{p}|0") if k in series), None)
        if key:
            s = np.array(series[key])
            axes[1].plot(s[:, 0], s[:, 1], label=p, lw=0.8)
    axes[0].axhline(100, color="k", ls="--", lw=0.8)
    axes[0].set_ylabel("p99 latency (ms, 1 s bins)")
    axes[0].set_yscale("log")
    axes[1].set_ylabel("queue depth")
    d = Rp[(Rp.policy == "learned") & (Rp.run == 0) & Rp.plan.notna()]
    if len(d):
        mix = d.assign(sec=d.t_rel.astype(int)).groupby(["sec", "plan"]).size().unstack(fill_value=0)
        mix = mix.reindex(columns=[p for p in PLANS if p in mix.columns])
        axes[2].stackplot(mix.index, (mix.T / mix.sum(1)).values, labels=mix.columns)
        axes[2].set_ylabel("learned: plan share")
        axes[2].legend(fontsize=7, loc="lower left")
    for ax in axes[:2]:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    for x in (15, 30, 38):
        for ax in axes:
            ax.axvline(x, color="grey", lw=0.6, ls=":")
    axes[2].set_xlabel("seconds (phases: steady | ramp 1→3× | burst 10× | recovery)")
    fig.suptitle("Primary trace, run 0")
    fig.tight_layout()
    fig.savefig(FIG / "3_burst_timeline.png", dpi=150)
    return "![burst timeline](figures/3_burst_timeline.png)"


def oracle_section(Rp, name):
    """Optimistic diagnostic: for each request served by the learned policy, the best plan (offline NDCG) whose
    offline-measured service time fits the remaining time it actually had. Ignores that different choices would
    change everyone's queueing — so it is an upper bound on per-request choice quality, not a deployable baseline."""
    off = pd.read_parquet(ROOT / "results" / "offline" / name / "per_query.parquet")
    off = off[off.split == "test"]
    ndcg = off.set_index(["qid", "plan"]).ndcg10.to_dict()
    svc = off.set_index(["qid", "plan"]).service_ms.to_dict()
    d = Rp[(Rp.policy == "learned")]
    vals = []
    for r in d.itertuples():
        f = json.loads(r.features) if r.features else {}
        rem = f.get("remaining_ms")
        if rem is None:
            vals.append(0.0)
            continue
        ok = [ndcg.get((r.qid, p)) or 0.0 for p in PLANS if svc.get((r.qid, p), 1e9) <= rem]
        vals.append(max(ok) if ok else 0.0)
    if not vals:
        return ""
    return (f"**Offline oracle (optimistic diagnostic, not deployable):** given the remaining time each learned-policy "
            f"request actually had when it started, the best plan that fit (offline service time) would average "
            f"deadline-aware NDCG {np.mean(vals):.4f} vs learned {d.aware.mean():.4f}. Rejected-at-queue requests count 0 "
            "for both; the oracle ignores that its choices would change queueing.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="full")
    a = ap.parse_args()
    cfg = config.load(a.config)
    FIG.mkdir(parents=True, exist_ok=True)
    parts = [f"# Atlas results ({a.config})", "Generated by `python experiments/report.py --config "
             f"{a.config}` from files under `results/`. Hardware: Apple M2 Pro (6P+4E cores), 16 GiB, macOS.", ""]
    for fn in (lambda: native_section(a.config), lambda: offline_section(a.config), lambda: planner_section(a.config),
               lambda: replay_section(a.config, cfg)):
        try:
            parts.append(fn())
        except FileNotFoundError as e:
            parts.append(f"_(section pending: missing {e.filename})_\n")
    (ROOT / "reports" / "RESULTS.md").write_text("\n".join(parts))
    print(ROOT / "reports" / "RESULTS.md")


if __name__ == "__main__":
    main()
