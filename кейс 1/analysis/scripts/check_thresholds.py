"""Проверка порогов для длительности и возвратов."""
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
F = pd.read_csv(BASE / "output" / "case_features.csv", encoding="utf-8-sig")
df = pd.read_csv(BASE.parent / "students.csv", encoding="utf-8-sig")
df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True).dt.tz_convert("Europe/Moscow")


def wm(s, e):
    if e < s: return np.nan
    t = 0.0; d = s.normalize()
    while d <= e.normalize():
        if d.weekday() >= 5:
            d += pd.Timedelta(days=1)
            continue
        a = max(s, d + pd.Timedelta(hours=9)); b = min(e, d + pd.Timedelta(hours=18))
        if b > a: t += (b - a).total_seconds() / 60
        d += pd.Timedelta(days=1)
    return t

created = df[df.EventType == "task_created"][["ProcessInstanceId", "TaskId", "Timestamp"]].rename(columns={"Timestamp": "c"})
done = df[df.EventType == "task_completed"][["ProcessInstanceId", "TaskId", "ActivityName", "Timestamp"]].rename(columns={"Timestamp": "e"})
t = done.merge(created, on=["ProcessInstanceId", "TaskId"])
t["work_min"] = [wm(s, e) for s, e in zip(t.c, t.e)]
for act, g in t.groupby("ActivityName"):
    print(act, "work_min quantiles:", g.work_min.quantile([0.5, 0.9, 0.95, 0.99]).round(1).to_dict(),
          "max:", round(g.work_min.max(), 1), "count >480:", int((g.work_min > 480).sum()))
print("\nПроверки с work_min > 480:")
print(t[(t.ActivityName == "Проверка заявки") & (t.work_min > 480)][["ProcessInstanceId", "work_min", "c", "e"]].to_string(index=False))
print("\nРаспределение числа доработок:")
print(F.n_rework.value_counts().sort_index().to_string())
print("\nProc без проверки договора у contract:")
print(F[(F.type == "contract") & (F.final_result == "fulfilled") & (F.n_legal == 0)][["pid", "route"]].to_string(index=False, max_colwidth=100))
