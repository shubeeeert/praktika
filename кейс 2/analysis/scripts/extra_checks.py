"""Дополнительные проверки гипотез кейса 2 (порог суммы, развилки, примеры)."""
from pathlib import Path
import json

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
df = pd.read_csv(BASE.parent / "students.csv", encoding="utf-8-sig")
df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True).dt.tz_convert("Europe/Moscow")
df = df.sort_values(["ProcessInstanceId", "EventIndex"])
first_amount = df.groupby("ProcessInstanceId")["Amount"].first()
has_director = df.groupby("ProcessInstanceId")["ActivityName"].apply(lambda s: "Дополнительное согласование" in set(s))
has_rework = df.groupby("ProcessInstanceId")["ActivityName"].apply(lambda s: "Доработка заявки" in set(s))

print("Порог суммы для дополнительного согласования:")
print("min с директором:", first_amount[has_director].min())
print("max без директора:", first_amount[~has_director].max())
print("пересечение:", first_amount[has_director].min() <= first_amount[~has_director].max())
print("строго >150000 и директор:", ((first_amount > 150000) == has_director).all())
print("строго >=150000 и директор:", ((first_amount >= 150000) == has_director).all())

print("\nДоработка и сумма:")
print("с доработкой: n=", has_rework.sum(), "min/max суммы", first_amount[has_rework].min(), first_amount[has_rework].max())
print("без доработки: min/max суммы", first_amount[~has_rework].min(), first_amount[~has_rework].max())

rows = []
for pid, g in df.groupby("ProcessInstanceId"):
    seq = " > ".join(g["ActivityName"])
    mgr = g[g["ActivityName"] == "Согласование руководителем"]["Result"].tolist()
    spec = g[g["ActivityName"] == "Первичная проверка"]["Result"].tolist()
    rows.append({"pid": pid, "amount": first_amount[pid], "director": bool(has_director[pid]),
                 "rework": bool(has_rework[pid]), "manager_results": mgr, "spec_results": spec, "seq": seq})
r = pd.DataFrame(rows)

print("\nРезультаты руководителя в зависимости от ветки:")
print(r.groupby(["director", r["manager_results"].apply(tuple)]).size().to_string())
print("\nСпециалист reject → конец:")
print(r[r["spec_results"].apply(lambda x: "reject" in x)]["seq"].value_counts().to_string())
print("\nПримеры (по одному на каждый вариант):")
for label, sel in [
    ("директор+доработка", r["director"] & r["rework"]),
    ("директор без доработки", r["director"] & ~r["rework"]),
    ("отклонен специалистом", r["spec_results"].apply(lambda x: "reject" in x)),
    ("отклонен руководителем", r["seq"].str.endswith("Заявка отклонена") & ~r["spec_results"].apply(lambda x: "reject" in x)),
    ("отменен", r["seq"].str.endswith("Заявка отменена")),
    ("2 доработки", r["rework"] & r["seq"].str.count("Доработка заявки").eq(2)),
]:
    row = r[sel].iloc[0]
    print(f"\n{label}: {row['pid']} amount={row['amount']} results_manager={row['manager_results']}")
    print(" ", row["seq"])

# Время до решения по веткам (календарные дни от регистрации до завершения).
g = df.groupby("ProcessInstanceId")["Timestamp"]
dur = (g.last() - g.first()).dt.total_seconds() / 86400
end = df.groupby("ProcessInstanceId")["ActivityName"].last()
print("\nКалендарная длительность по окончанию (дни):")
print(pd.DataFrame({"end": end, "days": dur}).groupby("end")["days"].describe()[["count", "mean", "50%", "max"]].to_string())

out = {
    "director_threshold_check": {
        "min_amount_with_director": float(first_amount[has_director].min()),
        "max_amount_without_director": float(first_amount[~has_director].max()),
        "rule_amount_gt_150000_equals_director": bool(((first_amount > 150000) == has_director).all()),
        "rule_amount_ge_150000_equals_director": bool(((first_amount >= 150000) == has_director).all()),
    },
    "example_cases": [
        {"label": label, **{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r[sel].iloc[0].to_dict().items()}}
        for label, sel in [
            ("director_and_rework", r["director"] & r["rework"]),
            ("director_no_rework", r["director"] & ~r["rework"]),
            ("rejected_by_specialist", r["spec_results"].apply(lambda x: "reject" in x)),
            ("rejected_by_manager", r["seq"].str.endswith("Заявка отклонена") & ~r["spec_results"].apply(lambda x: "reject" in x)),
            ("cancelled", r["seq"].str.endswith("Заявка отменена")),
            ("two_reworks", r["rework"] & r["seq"].str.count("Доработка заявки").eq(2)),
        ]
    ],
}
(BASE / "output" / "extra_checks.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
