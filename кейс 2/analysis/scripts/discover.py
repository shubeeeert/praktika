"""Восстановление процесса по журналу кейса 2.

Запуск: python "кейс 2/analysis/scripts/discover.py"
Результаты: кейс 2/analysis/output/*.json, variants.csv, student_transitions.csv
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATA = BASE.parent / "students.csv"
OUT = BASE / "output"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA, encoding="utf-8-sig")
df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True).dt.tz_convert("Europe/Moscow")
df["ProcessInstanceId"] = df["ProcessInstanceId"].astype(str)
df = df.sort_values(["ProcessInstanceId", "EventIndex"]).reset_index(drop=True)

routes = df.groupby("ProcessInstanceId", sort=False)["ActivityName"].apply(list)
n_cases = len(routes)
variants = Counter(tuple(r) for r in routes)
order = sorted(variants.items(), key=lambda kv: (-kv[1], kv[0]))

variant_rows = []
for i, (route, cnt) in enumerate(order, 1):
    variant_rows.append(
        {
            "Variant": f"V{i}",
            "Route": " > ".join(route),
            "NumberOfCases": cnt,
            "Share": round(cnt / n_cases, 6),
        }
    )
pd.DataFrame(variant_rows).to_csv(OUT / "variants.csv", index=False, encoding="utf-8-sig")

# Directly-follows graph on activity names (technical start/end boundaries included as
# real observed activities, because they carry an ActivityName in this log).
transitions = Counter()
for route in routes:
    for a, b in zip(route, route[1:]):
        transitions[(a, b)] += 1
trans_rows = sorted(transitions.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
with open(OUT / "student_transitions.csv", "w", encoding="utf-8", newline="") as f:
    f.write("SourceActivity,TargetActivity\n")
    for (a, b), _ in trans_rows:
        f.write(f"{a},{b}\n")

# Per-activity evidence: count, roles, results, position statistics.
act_roles = defaultdict(Counter)
act_results = defaultdict(Counter)
act_pos = defaultdict(list)
act_taskids = defaultdict(set)
for pid, group in df.groupby("ProcessInstanceId", sort=False):
    for pos, row in enumerate(group.itertuples(index=False)):
        act_roles[row.ActivityName][row.Role] += 1
        act_results[row.ActivityName][str(row.Result)] += 1
        act_pos[row.ActivityName].append(pos)
        if isinstance(row.TaskId, str):
            act_taskids[row.ActivityName].add(row.TaskId)

# Repeats and loops.
repeats = {}
for name in df["ActivityName"].unique():
    counts = routes.apply(lambda r: r.count(name))
    repeats[name] = {
        "cases_with_activity": int((counts > 0).sum()),
        "cases_with_repeat": int((counts > 1).sum()),
        "max_in_case": int(counts.max()),
        "total_executions": int(counts.sum()),
    }

# Branch evidence: amounts and roles by presence of optional activities.
route_sets = routes.apply(set)
branches = {
    "with_Дополнительное_согласование": route_sets.apply(lambda s: "Дополнительное согласование" in s),
    "with_Доработка_заявки": route_sets.apply(lambda s: "Доработка заявки" in s),
    "end_Заявка_выполнена": routes.apply(lambda r: r[-1] == "Заявка выполнена"),
    "end_Заявка_отклонена": routes.apply(lambda r: r[-1] == "Заявка отклонена"),
    "end_Заявка_отменена": routes.apply(lambda r: r[-1] == "Заявка отменена"),
}
amounts = df.groupby("ProcessInstanceId")["Amount"].first()
branch_stats = {}
for label, mask in branches.items():
    s = amounts[mask]
    branch_stats[label] = {
        "cases": int(mask.sum()),
        "amount_mean": round(float(s.mean()), 2) if len(s) else None,
        "amount_median": round(float(s.median()), 2) if len(s) else None,
        "amount_min": round(float(s.min()), 2) if len(s) else None,
        "amount_max": round(float(s.max()), 2) if len(s) else None,
    }

# Timestamp sanity: working hours and monotonicity.
start_end = df.groupby("ProcessInstanceId")["Timestamp"].agg(["first", "last"])
durations = (start_end["last"] - start_end["first"]).dt.total_seconds() / 86400

summary = {
    "n_events": int(len(df)),
    "n_cases": int(n_cases),
    "n_activities": int(df["ActivityName"].nunique()),
    "n_variants": int(len(variants)),
    "date_min": str(df["Timestamp"].min()),
    "date_max": str(df["Timestamp"].max()),
    "template_versions": df["TemplateVersion"].value_counts().to_dict(),
    "first_activity": dict(Counter(r[0] for r in routes)),
    "last_activity": dict(Counter(r[-1] for r in routes)),
    "event_types": df["EventType"].value_counts().to_dict(),
    "activity_stats": {
        name: {
            "executions": int(df["ActivityName"].eq(name).sum()),
            "roles": dict(act_roles[name]),
            "results": dict(act_results[name]),
            "mean_position": round(sum(act_pos[name]) / len(act_pos[name]), 3),
            "unique_task_ids": len(act_taskids[name]),
            **repeats[name],
        }
        for name in sorted(df["ActivityName"].unique())
    },
    "transitions": [
        {"source": a, "target": b, "count": c} for (a, b), c in trans_rows
    ],
    "variants": variant_rows,
    "branch_stats": branch_stats,
    "duration_days": {
        "mean": round(float(durations.mean()), 3),
        "median": round(float(durations.median()), 3),
        "p90": round(float(durations.quantile(0.9)), 3),
        "max": round(float(durations.max()), 3),
    },
    "non_monotonic_timestamps": int(
        sum(
            (g["Timestamp"].diff().dt.total_seconds().fillna(0) < 0).sum()
            for _, g in df.groupby("ProcessInstanceId")
        )
    ),
}

with open(OUT / "discovery_results.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print(json.dumps({k: v for k, v in summary.items() if k != "variants"}, ensure_ascii=False, indent=2))
print("\nВСЕ ВАРИАНТЫ:")
for v in variant_rows:
    print(v)
