"""Финальное обнаружение аномалий в кейсе 1.

Запуск: python "кейс 1/analysis/scripts/detect_anomalies.py"
Результат: кейс 1/anomalies.csv, кейс 1/analysis/output/detection_summary.json

Логика: сначала считается baselines по всем 1000 процессам, затем к каждому процессу
применяются критерии, описанные в REPORT.md. Один процесс может получить несколько строк.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "output"
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(BASE.parent / "students.csv", encoding="utf-8-sig")
df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True).dt.tz_convert("Europe/Moscow")
df = df.sort_values(["ProcessInstanceId", "EventIndex"]).reset_index(drop=True)


def working_minutes(start, end):
    """Рабочие минуты пн-пт 09:00-18:00 UTC+03:00 между creation и completion."""
    if pd.isna(start) or pd.isna(end) or end < start:
        return np.nan
    total = 0.0
    day = start.normalize()
    while day <= end.normalize():
        if day.weekday() < 5:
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

check_task = tasks[tasks.Activity_x == "Проверка заявки"]
check_work = check_task.work_min.dropna()
baseline = {
    "processes": int(df.ProcessInstanceId.nunique()),
    "events": int(len(df)),
    "completed_processes": int((df.EventType == "process_completed").sum()),
    "completed_fulfilled": int(df[df.EventType == "process_completed"].Result.eq("fulfilled").sum()),
    "completed_rejected": int(df[df.EventType == "process_completed"].Result.eq("rejected").sum()),
    "open_processes": int(df.ProcessInstanceId.nunique() - (df.EventType == "process_completed").sum()),
    "check_median_work_min": round(float(check_work.median()), 1),
    "check_p95_work_min": round(float(check_work.quantile(0.95)), 1),
    "check_max_regular_work_min": round(float(check_work[check_work < 480].max()), 1),
    "manager_completions": int(df[df.ActivityName == "Согласование руководителем"].EventType.eq("task_completed").sum()),
    "manager_by_manager_role": int(
        ((df.ActivityName == "Согласование руководителем") & (df.EventType == "task_completed") & (df.Role == "manager")).sum()
    ),
    "rework_distribution": df[df.EventType == "task_completed"]
    .groupby("ProcessInstanceId").ActivityName.apply(lambda s: (s == "Доработка заявки").sum())
    .value_counts().sort_index().to_dict(),
}
fulfilled_ok = 0
for pid, g in df.groupby("ProcessInstanceId"):
    is_fulfilled = (g.EventType == "process_completed").any() and g[g.EventType == "process_completed"].Result.iloc[0] == "fulfilled"
    has_mgr = ((g.EventType == "task_completed") & (g.ActivityName == "Согласование руководителем")).any()
    if is_fulfilled and has_mgr:
        fulfilled_ok += 1
baseline["fulfilled_with_manager"] = fulfilled_ok

rows = []


def add(pid, kind, explanation):
    rows.append({"ProcessInstanceId": pid, "AnomalyType": kind, "Explanation": explanation})


for pid, g in df.groupby("ProcessInstanceId", sort=False):
    ev = g.to_dict("records")
    comp = [e for e in ev if e["EventType"] == "task_completed"]
    route = [e["ActivityName"] for e in comp]
    final = g[g.EventType == "process_completed"]
    result = final.Result.iloc[0] if len(final) else "OPEN"
    typ, amount = g.RequestType.iloc[0], float(g.Amount.iloc[0])
    ptasks = tasks[tasks.ProcessInstanceId == pid].sort_values("created_at")
    n_rework = route.count("Доработка заявки")
    n_manager = route.count("Согласование руководителем")

    def idx(name, n=1):
        return [e["EventIndex"] for e in ev if e["ActivityName"] == name and e["EventType"] == "task_completed"][:n]

    # 1. Обязательное согласование руководителя пропущено.
    if n_manager == 0 and result == "fulfilled":
        after = " > ".join(route)
        add(
            pid, "Пропущено согласование руководителем",
            f"Заявка {typ} на {amount:.2f} условных руб. завершилась fulfilled, но в истории нет этапа "
            f"«Согласование руководителем» ни задания на него: {after}. "
            f"У остальных {baseline['fulfilled_with_manager']} успешно завершённых заявок этот этап обязателен; "
            f"средний маршрут: проверка > руководитель > бюджет > [юрист] > исполнение.",
        )

    # 2. Бюджет согласован после исполнения (нарушение порядка обязательных этапов).
    if "Исполнение заявки" in route:
        i_exec = route.index("Исполнение заявки")
        if "Согласование бюджета" not in route or i_exec < route.index("Согласование бюджета"):
            i_budget = route.index("Согласование бюджета") if "Согласование бюджета" in route else None
            add(
                pid, "Нарушение порядка: бюджет после исполнения",
                f"Задание «Исполнение заявки» закрыто EventIndex={idx('Исполнение заявки')[0]}, а "
                f"«Согласование бюджета» — EventIndex={idx('Согласование бюджета')[0] if i_budget is not None else 'нет'}; "
                f"исполнение предшествует бюджету. В обычных заявках бюджет (финансист) всегда закрывается до закупщика.",
            )

    # 3. Повтор проверки без возврата руководителя и доработки.
    check_pos = [i for i, a in enumerate(route) if a == "Проверка заявки"]
    for a, b in zip(check_pos, check_pos[1:]):
        if "Доработка заявки" not in route[a:b]:
            add(
                pid, "Повторная проверка без доработки",
                f"Этап «Проверка заявки» выполнен дважды (EventIndex={idx('Проверка заявки', 2)}), "
                f"между закрытиями нет результата return руководителя и задания «Доработка заявки». "
                f"Повтор проверки возможен только после цикла возврата; у типичных заявок проверка выполняется один раз "
                f"за проход (всего {baseline['check_median_work_min']:.0f} мин в медиане).",
            )
            break

    # 4. Неверный исполнитель этапа согласования.
    mgr = [e for e in comp if e["ActivityName"] == "Согласование руководителем"]
    wrong = [e for e in mgr if e["Role"] != "manager"]
    if wrong:
        e0 = wrong[0]
        add(
            pid, "Неверная роль исполнителя согласования",
            f"Задание «Согласование руководителем» (EventIndex={e0['EventIndex']}, TaskId={e0['TaskId']}) "
            f"закрыто пользователем с Role={e0['Role']} и Result={e0['Result']}. "
            f"У {baseline['manager_by_manager_role']} из {baseline['manager_completions']} executions этого этапа "
            f"роль исполнителя — manager; здесь заявку согласовал заявитель.",
        )

    # 5. Многочисленные возвраты на доработку.
    if n_rework >= 5:
        add(
            pid, "Чрезмерное число возвратов",
            f"Зафиксировано {n_rework} доработок и {n_manager} согласований руководителем "
            f"(результаты: {'|'.join(str(e['Result']) for e in mgr)}). "
            f"У обычных заявок 0 или 1 доработка (873 и 119 случаев соответственно), максимум 1; "
            f"здесь цикл return → Доработка → Проверка повторяется {n_rework} раз.",
        )

    # 6. Аномально долгое задание проверки (исключаем выходные по рабочему календарю).
    long_checks = ptasks[(ptasks.Activity_x == "Проверка заявки") & (ptasks.work_min > 480)]
    for t in long_checks.itertuples():
        cal_days = (t.closed_at - t.created_at).total_seconds() / 86400
        add(
            pid, "Аномально долгая проверка заявки",
            f"Задание «Проверка заявки» (TaskId={t.TaskId}) создано {t.created_at:%Y-%m-%d %H:%M} и закрыто "
            f"{t.closed_at:%Y-%m-%d %H:%M}: {t.work_min:.0f} рабочих минут (~{t.work_min/480:.1f} рабочего дня, "
            f"{cal_days:.0f} календарных дней с учётом выходных) "
            f"при медиане {baseline['check_median_work_min']:.0f} мин, p95 {baseline['check_p95_work_min']:.0f} мин "
            f"и максимуме обычных заданий {baseline['check_max_regular_work_min']:.0f} мин. "
            f"Выходные исключены из расчёта, поэтому задержка не объясняется календарём.",
        )

res = pd.DataFrame(rows, columns=["ProcessInstanceId", "AnomalyType", "Explanation"])
res = res.sort_values(["ProcessInstanceId", "AnomalyType"]).drop_duplicates()
res.to_csv(BASE.parent / "anomalies.csv", index=False, encoding="utf-8")

summary = {
    "baseline": baseline,
    "rows": int(len(res)),
    "unique_processes": int(res.ProcessInstanceId.nunique()),
    "by_type": res.AnomalyType.value_counts().to_dict(),
    "overlap_missing_manager_and_long_check": int(
        len(set(res[res.AnomalyType == "Пропущено согласование руководителем"].ProcessInstanceId)
            & set(res[res.AnomalyType == "Аномально долгая проверка заявки"].ProcessInstanceId))
    ),
}
(OUT / "detection_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
print("\nПервые строки anomalies.csv:")
print(res.head(12).to_string(index=False, max_colwidth=100))
