"""Извлечение признаков по процессам кейса 1 и поиск кандидатов аномалий.

Запуск: python "кейс 1/analysis/scripts/case_features.py"
Результат: кейс 1/analysis/output/case_features.csv, candidates.json
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATA = BASE.parent / "students.csv"
OUT = BASE / "output"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA, encoding="utf-8-sig")
df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True).dt.tz_convert("Europe/Moscow")
df = df.sort_values(["ProcessInstanceId", "EventIndex"]).reset_index(drop=True)

CUTOFF = pd.Timestamp("2026-07-01 00:00:00+03:00")


def working_minutes(start: pd.Timestamp, end: pd.Timestamp) -> float:
    if pd.isna(start) or pd.isna(end) or end < start:
        return np.nan
    total = 0.0
    day = start.normalize()
    while day <= end.normalize():
        if day.weekday() >= 5:  # суббота/воскресенье не рабочие
            day += pd.Timedelta(days=1)
            continue
        ws = max(start, day + pd.Timedelta(hours=9))
        we = min(end, day + pd.Timedelta(hours=18))
        if we > ws:
            total += (we - ws).total_seconds() / 60
        day += pd.Timedelta(days=1)
    return total


created = (
    df[df.EventType == "task_created"]
    .rename(columns={"ActivityName": "Activity", "Timestamp": "created_at"})
    [["ProcessInstanceId", "TaskId", "Activity", "created_at"]]
)
completed = (
    df[df.EventType == "task_completed"]
    .rename(columns={"ActivityName": "Activity", "Timestamp": "closed_at"})
    [["ProcessInstanceId", "TaskId", "Activity", "closed_at", "Role", "Result"]]
)
tasks = created.merge(completed, on=["ProcessInstanceId", "TaskId"], how="left", suffixes=("_c", "_x"))
tasks["work_min"] = [working_minutes(s, e) for s, e in zip(tasks.created_at, tasks.closed_at)]
tasks["is_open"] = tasks.closed_at.isna()

rows = []
for pid, g in df.groupby("ProcessInstanceId", sort=False):
    ev = g.to_dict("records")
    comp = [e for e in ev if e["EventType"] == "task_completed"]
    route = [e["ActivityName"] for e in comp]
    tks = tasks[tasks.ProcessInstanceId == pid].sort_values("closed_at", na_position="last")
    final = g[g.EventType == "process_completed"]
    row = {
        "pid": pid,
        "type": g.RequestType.iloc[0],
        "amount": float(g.Amount.iloc[0]),
        "start": g.Timestamp.iloc[0],
        "end": final.Timestamp.iloc[0] if len(final) else pd.NaT,
        "final_result": final.Result.iloc[0] if len(final) else "OPEN",
        "route": " > ".join(route),
        "n_check": route.count("Проверка заявки"),
        "n_mgr": route.count("Согласование руководителем"),
        "n_rework": route.count("Доработка заявки"),
        "n_budget": route.count("Согласование бюджета"),
        "n_exec": route.count("Исполнение заявки"),
        "n_legal": route.count("Проверка договора"),
        "n_audit": route.count("Внеплановая проверка"),
        "mgr_roles": "|".join(e["Role"] for e in comp if e["ActivityName"] == "Согласование руководителем"),
        "mgr_results": "|".join(str(e["Result"]) for e in comp if e["ActivityName"] == "Согласование руководителем"),
        "check_results": "|".join(str(e["Result"]) for e in comp if e["ActivityName"] == "Проверка заявки"),
        "open_tasks": ";".join(f"{r.Activity_c}:{r.created_at:%Y-%m-%d %H:%M}" for r in tks[tks.is_open].itertuples()),
        "max_work_min": float(tks.work_min.max()) if tks.work_min.notna().any() else np.nan,
        "work_by_task": ";".join(
            f"{r.Activity_x}:{r.work_min:.0f}" for r in tks.itertuples() if pd.notna(r.work_min)
        ),
        "events": [(e["EventIndex"], e["EventType"], e["ActivityName"], e["Role"], e["Result"], str(e["Timestamp"])) for e in ev],
    }
    rows.append(row)
F = pd.DataFrame(rows)

flags = defaultdict(list)


def flag(pid, code, detail):
    flags[pid].append((code, detail))


for r in F.itertuples(index=False):
    route = r.route.split(" > ") if r.route else []
    # Пропущенный руководитель: заявка дошла до бюджета/исполнения или завершилась без согласования.
    if r.n_mgr == 0 and (r.n_budget or r.n_exec or r.final_result != "OPEN"):
        flag(r.pid, "MISSING_MANAGER", f"нет согласования руководителем, но есть {r.route}")
    # Пропущен или нарушен порядок бюджета.
    if r.n_exec and (r.n_budget == 0 or route.index("Исполнение заявки") < route.index("Согласование бюджета")):
        flag(r.pid, "BUDGET_ORDER", f"исполнение без предшествующего бюджета: {r.route}")
    # Неверная роль руководителя.
    if "requester" in r.mgr_roles.split("|"):
        flag(r.pid, "MANAGER_WRONG_ROLE", f"согласование руководителем закрыто ролью requester ({r.mgr_roles})")
    # Повтор проверки без возврата/доработки между ними.
    check_positions = [i for i, a in enumerate(route) if a == "Проверка заявки"]
    for a, b in zip(check_positions, check_positions[1:]):
        if "Доработка заявки" not in route[a:b]:
            flag(r.pid, "DUPLICATE_CHECK", f"две проверки подряд без доработки: {r.route}")
            break
    # Юридическая проверка обязательна для договорных успешных заявок и не нужна остальным.
    if r.type == "contract" and r.final_result == "fulfilled" and r.n_legal == 0:
        flag(r.pid, "MISSING_LEGAL", "договорная заявка исполнена без проверки договора")
    if r.type != "contract" and r.n_legal:
        flag(r.pid, "EXTRA_LEGAL", "проверка договора у не-договорной заявки")
    # Результат согласования не соответствует завершению.
    if r.final_result == "fulfilled" and "reject" in r.mgr_results.split("|"):
        flag(r.pid, "RESULT_CONFLICT", f"исполнено после reject руководителя: {r.mgr_results}")
    if r.final_result == "rejected" and r.n_exec:
        flag(r.pid, "RESULT_CONFLICT", "отклонено после исполнения")
    # Чрезмерные возвраты.
    if r.n_rework >= 3:
        flag(r.pid, "EXCESSIVE_REWORK", f"{r.n_rework} доработок и {r.n_mgr} согласований")

F["flags"] = [";".join(code for code, _ in flags.get(pid, [])) for pid in F.pid]
F["evidence"] = ["; ".join(d for _, d in flags.get(pid, [])) for pid in F.pid]
F.drop(columns=["events"]).to_csv(OUT / "case_features.csv", index=False, encoding="utf-8-sig")

summary = Counter(code for fl in flags.values() for code, _ in fl)
print("=== Количество флагов ===")
for code, n in summary.most_common():
    print(f"{code}: {n}")
print("Кейсов с флагами:", len(flags))
for code in summary:
    pids = [pid for pid, fl in flags.items() if any(c == code for c, _ in fl)]
    print(f"\n{code} ({len(pids)}):")
    print(F[F.pid.isin(pids)][["pid", "type", "amount", "final_result", "n_rework", "max_work_min", "route"]].to_string(index=False, max_colwidth=90))

with open(OUT / "candidates.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "summary": dict(summary),
            "candidates": [
                {"pid": pid, "flags": [{"code": c, "detail": d} for c, d in fl]}
                for pid, fl in flags.items()
            ],
        },
        f, ensure_ascii=False, indent=2,
    )
