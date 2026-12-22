import json
from collections import deque
from datetime import datetime


class StageProgress:
    def __init__(self, directory, rank):
        self.path = directory / f"stage-{rank}.json"
        self.log_path = directory / f"stage-{rank}.log"
        self.logs = deque(maxlen=120)
        self.completed = 0
        self.total = 0

    def report(self, message, *, state="running", advance=False):
        self.completed += int(advance)
        entry = f"{datetime.now():%H:%M:%S}  {message}"
        self.logs.append(entry)
        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(entry + "\n")
        snapshot = {
            "state": state,
            "completed": self.completed,
            "total": self.total,
            "message": message.splitlines()[0],
            "logs": list(self.logs),
        }
        pending = self.path.with_suffix(".tmp")
        pending.write_text(json.dumps(snapshot), encoding="utf-8")
        pending.replace(self.path)
