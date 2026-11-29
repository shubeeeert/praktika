"""Печать полных историй выбранных процессов кейса 1."""
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
df = pd.read_csv(BASE.parent / "students.csv", encoding="utf-8-sig")
df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True).dt.tz_convert("Europe/Moscow")
pids = sys.argv[1:]
if not pids:
    pids = [
        "17b4a994-a650-5539-979c-114b14dc20d6",
        "10daf811-5f75-5dbf-a76c-b4f818fc2e2d",
        "06dc4973-ce2e-59c5-b252-aa7f1eb62270",
        "2fc494c8-5171-54d6-bfa1-ff40af1a2b24",
        "35097b8a-4b7a-5efa-9645-b3d552458029",
        "42363de6-8f9d-52cc-8601-9de3af18a27c",
        "04b2ec71-3a30-5ed9-8480-ad66404e5104",
        "363974d3-8b55-58e7-a74e-7f3b5ec0a6b7",
    ]
for pid in pids:
    g = df[df.ProcessInstanceId == pid].sort_values("EventIndex")
    print("\n" + "=" * 100)
    print(pid, "тип:", g.RequestType.iloc[0], "сумма:", g.Amount.iloc[0])
    print(g[["EventIndex", "EventType", "ActivityName", "TaskId", "Role", "Result", "Timestamp"]].to_string(index=False))
