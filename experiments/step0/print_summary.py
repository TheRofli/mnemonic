import json
p = r"C:\Users\kanal\.gemini\antigravity\brain\931a8f63-da1d-429c-be99-d0cb10bc420c\scratch\step0\step0_results.json"
d = json.load(open(p, encoding="utf-8"))
print("META:", json.dumps(d["meta"], indent=2))
print("\n=== STAGE 0A ===")
for prof, m in d["stage0a"].items():
    print(f"\n--- {prof} ---")
    for k, v in m.items():
        a = v["all"]
        o = v["ood"]
        print(
            f"  {k:22s} | stall={a['mean_stall_ms']:6.2f}ms (OOD={o['mean_stall_ms']:6.2f}) "
            f"| tok/s={a['sim_tok_s']:5.2f} | miss={a['demand_miss_rate']:.3f} "
            f"| ontime={a['ontime_prefetch_rate']:.3f} | prec={a['pf_precision']:.3f} "
            f"| SSD={a['ssd_mib_per_tok']:5.1f}MiB | wasted={a['wasted_pf_mib_per_tok']:4.1f}MiB"
        )

print("\n=== STAGE 0B (seed 42 & 1337) ===")
for s in ["42", "1337"]:
    sd = d["stage0b"]["seeds"][s]
    print(f"\n*** SEED {s} | dev_hp_p1={sd['dev_hp_p1']} dev_hp_p2={sd['dev_hp_p2']} ***")
    for prof, arms in sd["profiles"].items():
        cis = sd["paired_ci"][prof]
        bnm = cis["best_non_ml"]
        print(f"  [{prof}] best_non_ml={bnm}")
        for aname, v in arms.items():
            a = v["all"]
            ci_str = ""
            if aname in cis:
                c = cis[aname]
                ci_str = (
                    f" | vs_best={c['stall_vs_best_non_ml_all']['rel_reduction']*100:+5.1f}% "
                    f"CI={[round(x*100,1) for x in c['stall_vs_best_non_ml_all']['rel_ci95']]} "
                    f"OOD={c['stall_vs_best_non_ml_ood']['rel_reduction']*100:+5.1f}% "
                    f"RA={c['read_amp_vs_lfu']:.3f}x"
                )
            print(
                f"    {aname:24s} | stall={a['mean_stall_ms']:6.2f}ms tok/s={a['sim_tok_s']:5.2f} "
                f"miss={a['demand_miss_rate']:.3f} ontime={a['ontime_prefetch_rate']:.3f} "
                f"prec={a['pf_precision']:.3f} SSD={a['ssd_mib_per_tok']:5.1f}MiB{ci_str}"
            )
