"""Первичный профиль журнала кейса 1: маршруты, роли, результаты, длительности."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
df = pd.read_csv(BASE.parent / "students.csv", encoding="utf-8-sig")
df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True).dt.tz_convert("Europe/Moscow")
df = df.sort_values(["ProcessInstanceId", "EventIndex"]).reset_index(drop=True)

print("=== Общая сводка ===")
print("событий:", len(df), "процессов:", df.ProcessInstanceId.nunique())
print("период:", df.Timestamp.min(), "—", df.Timestamp.max())
print("типы заявок:", df.groupby("ProcessInstanceId")["RequestType"].first().value_counts().to_dict())
print("EventType:", df.EventType.value_counts().to_dict())
print("роли:", df.Role.value_counts(dropna=False).to_dict())
print("результаты:", df.Result.value_counts(dropna=False).to_dict())

first_type = df.groupby("ProcessInstanceId")["RequestType"].first()
routes_by_type = defaultdict(Counter)
for pid, g in df.groupby("ProcessInstanceId"):
    route = tuple(g[g.EventType == "task_completed"]["ActivityName"])
    routes_by_type[first_type[pid]][route] += 1
for typ, ctr in routes_by_type.items():
    print(f"\n=== Маршруты {typ} ({sum(ctr.values())} кейсов, {len(ctr)} вариантов) ===")
    for route, n in ctr.most_common(30):
        print(f"{n:4d}  {' > '.join(route)}")

print("\n=== Роли и результаты по активностям ===")
for act, g in df[df.EventType == "task_completed"].groupby("ActivityName"):
    print(act)
    print("  Role:", g.Role.value_counts(dropna=False).to_dict())
    print("  Result:", g.Result.value_counts(dropna=False).to_dict())
    print("  RequestType:", g.RequestType.value_counts().to_dict())

print("\n=== Завершения ===")
print(df[df.EventType == "process_completed"].Result.value_counts(dropna=False).to_dict())
print(df[df.EventType == "process_completed"].groupby("RequestType").Result.value_counts().to_dict())

print("\n=== Внеплановая проверка ===")
audit = df[df.ActivityName == "Внеплановая проверка"]
print("событий:", len(audit), "кейсов:", audit.ProcessInstanceId.nunique())
print(audit.groupby(["Role", "Result"]).size().to_dict())
print(audit.groupby("RequestType").size().to_dict())
print("ID кейсов:", sorted(audit.ProcessInstanceId.unique().tolist()))

print("\n=== Суммы по типу ===")
print(df.groupby("ProcessInstanceId").agg(t=("RequestType", "first"), amount=("Amount", "first")).groupby("t").amount.describe().to_string())

# Длительности заданий (рабочие минуты между созданием и закрытием).
created = df[df.EventType == "task_created"][["ProcessInstanceId", "TaskId", "ActivityName", "Timestamp"]].rename(
    columns={"Timestamp": "created_at", "ActivityName": "act_created"}
)
completed = df[df.EventType == "task_completed"][["ProcessInstanceId", "TaskId", "ActivityName", "Role", "Result", "Timestamp"]].rename(
    columns={"Timestamp": "closed_at", "ActivityName": "act_closed"}
)
tasks = created.merge(completed, on=["ProcessInstanceId", "TaskId"], how="left")
tasks["calendar_h"] = (tasks.closed_at - tasks.created_at).dt.total_seconds() / 3600

def working_minutes(start: pd.Timestamp, end: pd.Timestamp) -> float:
    if pd.isna(start) or pd.isna(end) or end < start:
        return np.nan
    total = 0.0
    day = start.normalize()
    while day <= end.normalize():
        ws = max(start, day + pd.Timedelta(hours=9))
        we = min(end, day + pd.Timedelta(hours=18))
        if we > ws:
            total += (we - ws).total_seconds() / 60
        day += pd.Timedelta(days=1)
    return total

tasks["work_min"] = [working_minutes(s, e) for s, e in zip(tasks.created_at, tasks.closed_at)]
print("\n=== Длительности заданий ===")
print(tasks.groupby("act_closed")[["calendar_h", "work_min"]].describe().round(2).to_string())
print("\nЗаданий без закрытия:", int(tasks.closed_at.isna().sum()))
print("Процессы с незакрытыми заданиями:", tasks[tasks.closed_at.isna()].ProcessInstanceId.nunique())
print("\nСамые длинные по рабочему времени:")
print(tasks.nlargest(20, "work_min")[["ProcessInstanceId", "TaskId", "act_closed", "Role", "Result", "created_at", "closed_at", "calendar_h", "work_min"]].to_string(index=False))

# Закрытия вне рабочего времени.
def in_work(ts):
    return ts.weekday() < 5 and 9 <= ts.hour + ts.minute / 60 < 18

human = df[df.EventType == "task_completed"].copy()
human["offhours"] = ~human.Timestamp.apply(in_work)
print("\nЗакрытий вне рабочего времени:", int(human.offhours.sum()), "процессов:", human[human.offhours].ProcessInstanceId.nunique())
print(human[human.offhours].groupby(["ActivityName", "Role"]).size().to_dict())
