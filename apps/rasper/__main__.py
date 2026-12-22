import argparse
import json
import os
import signal
import subprocess
import uuid
from dataclasses import asdict
from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from samples.cifar10_cpu.experiment import configure as cifar10_cpu

EXPERIMENTS = {"cifar10-cpu": cifar10_cpu}

ASSETS = Path(__file__).parent
FILES = {
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/metrics.js": ("metrics.js", "text/javascript"),
    "/cloud.js": ("cloud.js", "text/javascript"),
    "/digits.js": ("digits.js", "text/javascript"),
    "/journal": ("journal.html", "text/html"),
    "/journal/cifar10": ("journal-cifar10.html", "text/html"),
}


class Run:
    def __init__(self, artifacts, experiment):
        self.artifacts = artifacts
        self.experiment = experiment
        self.graph = {
            "title": experiment.title,
            "quickSummary": experiment.summary,
            "stages": [asdict(stage) for stage in experiment.stages],
            "links": [asdict(link) for link in experiment.links],
        }
        self.directory = None
        self.process = None
        self.epochs = 1
        self.mode = "full"
        self.lock = Lock()

    def start_run(self, epochs, mode, resume=None):
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                return False
            directory = self.artifacts / uuid.uuid4().hex[:12]
            directory.mkdir(parents=True)
            command = [*self.experiment.command, "--epochs", str(epochs), "--progress-dir", str(directory)]
            if mode == "quick":
                command.extend(self.experiment.quick_args)
            if resume is not None:
                source = directory / "resume.pt"
                source.write_bytes(resume)
                command.extend(("--resume", str(source)))
            with (directory / "run.log").open("wb") as log:
                self.process = subprocess.Popen(
                    command,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
            self.directory = directory
            self.epochs = epochs
            self.mode = mode
            return True

    def snapshot(self, *, include_logs=True):
        with self.lock:
            directory = self.directory
            epochs = self.epochs
            mode = self.mode
            process = self.process
            code = process.poll() if process is not None else None
        state = "idle"
        stages = []
        log = []
        if process is not None:
            state = "running" if code is None else "success" if code == 0 else "failed"
            if include_logs:
                with (directory / "run.log").open("rb") as stream:
                    stream.seek(max(0, stream.seek(0, 2) - 8192))
                    log = stream.read().decode("utf-8", errors="replace").splitlines()
        for rank in range(len(self.experiment.stages)):
            stage = {"state": "idle", "completed": 0, "total": 0, "logs": [],
                     "message": "Ожидает запуска"}
            if directory is not None:
                path = directory / f"stage-{rank}.json"
                if path.exists():
                    stage = json.loads(path.read_text(encoding="utf-8"))
            if state == "failed" and stage["state"] in {"idle", "running"}:
                stage["state"] = "stopped"
                stage["message"] = "Прогон остановлен"
                stage["logs"] += log
            if not include_logs:
                del stage["logs"]
            stages.append(stage)
        snapshot = {"state": state, "run": directory.name if directory else None,
                    "epochs": epochs, "mode": mode, "stages": stages, "log": log, "graph": self.graph,
                    "checkpoint": directory is not None and (directory / "checkpoint.pt").is_file()}
        if include_logs:
            snapshot["metrics"] = self.read_metrics(directory) if directory else []
        return snapshot

    def checkpoint_bytes(self):
        with self.lock:
            directory = self.directory
        if directory is None:
            return None
        try:
            return (directory / "checkpoint.pt").read_bytes()
        except FileNotFoundError:
            return None

    @staticmethod
    def read_metrics(directory):
        try:
            records = (directory / "metrics.jsonl").read_bytes()
        except FileNotFoundError:
            return []
        # The worker may still be writing the final line.
        return [json.loads(line) for line in records[:records.rfind(b"\n") + 1].splitlines()]

    def stop_run(self):
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                try:
                    os.killpg(self.process.pid, signal.SIGTERM)
                    self.process.wait(timeout=5)
                except ProcessLookupError:
                    pass
                except subprocess.TimeoutExpired:
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait()


class Dashboard(ThreadingHTTPServer):
    def __init__(self, args):
        super().__init__(("127.0.0.1", args.port), Request)
        self.runs = {
            slug: Run(args.artifacts, configure(args)) for slug, configure in EXPERIMENTS.items()
        }
        self.default_sample = args.experiment

    def stop_runs(self):
        for run in self.runs.values():
            run.stop_run()


class Request(BaseHTTPRequestHandler):
    timeout = 5

    def local_host(self):
        port = self.server.server_port
        if self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            return True
        self.send_error(HTTPStatus.FORBIDDEN)
        return False

    def send_content(self, content, mime, status=HTTPStatus.OK, *, download=None):
        self.send_response(status)
        self.send_header("Content-Type", mime if download else f"{mime}; charset=utf-8")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, data, status=HTTPStatus.OK):
        self.send_content(json.dumps(data).encode(), "application/json", status)

    def page(self, name, **values):
        source = (ASSETS / name).read_text(encoding="utf-8")
        for marker, value in values.items():
            source = source.replace(f"__{marker}__", value)
        self.send_content(source.encode(), "text/html")

    def catalog(self):
        cards = []
        for slug, run in self.server.runs.items():
            experiment = run.experiment
            url = f"/samples/{escape(slug)}"
            title = escape(experiment.title)
            description = escape(experiment.description)
            cards.append(
                f'<li><a class="sample-card" href="{url}">'
                f"<div><h2>{title}</h2><p>{description}</p></div>"
                '<span aria-hidden="true">↗</span></a></li>'
            )
        self.page("samples.html", SAMPLE_LIST="".join(cards))

    def api_route(self):
        parts = self.path.split("/")
        if parts[:2] != ["", "api"]:
            return None, None
        if len(parts) == 3:
            return self.server.runs[self.server.default_sample], parts[2]
        if len(parts) == 5 and parts[2] == "samples":
            return self.server.runs.get(parts[3]), parts[4]
        return None, None

    def do_GET(self):
        if not self.local_host():
            return
        path = self.path.rstrip("/") or "/"
        run, action = self.api_route()
        if run is not None and action in {"status", "graph"}:
            self.send_json(run.snapshot(include_logs=action == "status"))
            return
        if run is not None and action == "checkpoint":
            checkpoint = run.checkpoint_bytes()
            if checkpoint is None:
                self.send_error(HTTPStatus.NOT_FOUND)
            else:
                self.send_content(checkpoint, "application/octet-stream", download="rasper-cifar10.pt")
            return
        if path == "/":
            self.page("home.html")
            return
        if path == "/samples":
            self.catalog()
            return
        if path == "/graph":
            slug, view = self.server.default_sample, "graph"
        else:
            slug, _, view = path.removeprefix("/samples/").partition("/")
        if (path == "/graph" or path.startswith("/samples/")) and slug in self.server.runs:
            if view in {"", "graph"}:
                self.page("index.html", SAMPLE=escape(slug), VIEW="graph" if view else "sample")
                return
        if path in FILES:
            file, mime = FILES[path]
            self.send_content((ASSETS / file).read_bytes(), mime)
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if not self.local_host():
            return
        run, action = self.api_route()
        if run is None or action not in {"run", "resume"}:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        resume = action == "resume"
        mime = "application/octet-stream" if resume else "application/json"
        if self.headers.get("Content-Type") != mime:
            self.send_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if resume:
                if not 0 < size <= 8 * 1024 * 1024:
                    self.send_json({"error": "Выберите файл сохранения размером до 8 МБ."},
                                   HTTPStatus.BAD_REQUEST)
                    return
                epochs = int(self.headers.get("X-Rasper-Epochs", "1"))
                mode = self.headers.get("X-Rasper-Mode", "full")
            else:
                if not 0 <= size <= 1024:
                    raise ValueError()
                options = json.loads(self.rfile.read(size)) if size else {}
                if not isinstance(options, dict):
                    raise ValueError()
                epochs = options.get("epochs", 1)
                mode = options.get("mode", "full")
            if type(epochs) is not int or not 1 <= epochs <= 100:
                raise ValueError()
        except (ValueError, TimeoutError):
            self.send_json({"error": "Укажите целое число эпох от 1 до 100."}, HTTPStatus.BAD_REQUEST)
            return
        if mode not in ("full", "quick"):
            self.send_json({"error": "Выберите полное обучение или быстрый прогон."},
                           HTTPStatus.BAD_REQUEST)
            return
        try:
            checkpoint = self.rfile.read(size) if resume else None
            if resume and len(checkpoint) != size:
                raise TimeoutError()
        except TimeoutError:
            self.send_json({"error": "Не удалось получить файл сохранения целиком."},
                           HTTPStatus.BAD_REQUEST)
            return
        try:
            started = run.start_run(epochs, mode, checkpoint)
        except OSError as error:
            self.send_json({"error": str(error)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        if not started:
            self.send_json({"error": "Прогон уже выполняется"}, HTTPStatus.CONFLICT)
            return
        self.send_json(run.snapshot(), HTTPStatus.ACCEPTED)

    def log_message(self, *_):
        pass


def main():
    parser = argparse.ArgumentParser(description="Основной интерфейс распер.")
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="cifar10-cpu")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/ui"))
    parser.add_argument("--train-steps", type=int, default=100, help="Training batches per epoch in quick mode")
    parser.add_argument("--eval-steps", type=int, default=20, help="Evaluation batches per epoch in quick mode")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535 or min(args.train_steps, args.eval_steps) < 1:
        parser.error("port must be in [0, 65535] and step counts must be positive")
    with Dashboard(args) as dashboard:
        print(f"http://127.0.0.1:{dashboard.server_port}/", flush=True)
        try:
            dashboard.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            dashboard.stop_runs()


if __name__ == "__main__":
    main()
