"""Детальная проверка гипотез: открытые кейсы, выбросы длительностей, суммы, аудит."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
F = pd.read_csv(BASE / "output" / "case_features.csv", encoding="utf-8-sig")
df = pd.read_csv(BASE.parent / "students.csv", encoding="utf-8-sig")
df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True).dt.tz_convert("Europe/Moscow")

print("=== Открытые процессы ===")
open_cases = F[F.final_result == "OPEN"]
print(open_cases[["pid", "type", "amount", "route", "open_tasks", "work_by_task"]].to_string(index=False, max_colwidth=100))

print("\n=== Незавершённые задания ===")
print(F[F.open_tasks.notna()][["pid", "type", "route", "open_tasks"]].to_string(index=False, max_colwidth=100))

print("\n=== Таблица final_result × число этапов ===")
print(pd.crosstab([F.type, F.final_result], [F.n_mgr, F.n_budget, F.n_exec]).to_string())

print("\n=== Длительности заданий: квантили по активности ===")
tasks = df[df.EventType == "task_completed"].copy()
created = df[df.EventType == "task_created"][["ProcessInstanceId", "TaskId", "Timestamp"]].rename(columns={"Timestamp": "created_at"})
tasks = tasks.merge(created, on=["ProcessInstanceId", "TaskId"])
tasks["cal_h"] = (tasks.Timestamp - tasks.created_at).dt.total_seconds() / 3600
q = tasks.groupby("ActivityName")["cal_h"].quantile([0.5, 0.9, 0.95, 0.99, 1.0]).unstack()
print(q.round(2).to_string())
for act, g in tasks.groupby("ActivityName"):
    thr = g["cal_h"].quantile(0.99)
    out = g[g["cal_h"] > thr]
    print(f"\n{act}: >p99 ({thr:.1f} ч) — {len(out)} заданий")
    print(out[["ProcessInstanceId", "Role", "Result", "created_at", "Timestamp", "cal_h"]].to_string(index=False))

print("\n=== Топ сумм ===")
print(F.nlargest(20, "amount")[["pid", "type", "amount", "flags", "final_result", "route"]].to_string(index=False, max_colwidth=80))
print("\nСуммы: квантили по типу")
print(F.groupby("type")["amount"].quantile([0.5, 0.9, 0.95, 0.99, 1.0]).unstack().round(2).to_string())

print("\n=== Кейсы с аудитом: детали ===")
aud = F[F.n_audit > 0]
print(aud[["pid", "type", "amount", "flags", "final_result", "route", "work_by_task"]].to_string(index=False, max_colwidth=200))

print("\n=== Календарная длительность процессов по типу и результату ===")
F["proc_days"] = (pd.to_datetime(F.end) - pd.to_datetime(F.start)).dt.total_seconds() / 86400
print(F.groupby(["type", "final_result"])["proc_days"].agg(["count", "mean", "median", "max"]).round(2).to_string())

print("\n=== Workers (роли) по этапам с аномальными ролями ===")
wrong = F[F.flags.str.contains("MANAGER_WRONG_ROLE", na=False)]
for pid in wrong.pid:
    g = df[(df.ProcessInstanceId == pid) & (df.ActivityName == "Согласование руководителем")]
    print(pid, g[["EventIndex", "EventType", "Role", "Result", "Timestamp"]].to_string(index=False))
