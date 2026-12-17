"""Read and update experiment metadata in the common runs.json format."""
from contextlib import ExitStack, contextmanager
import csv
import fcntl
import io
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "experiments/data"


def index_path(group):
    return DATA / group / "runs.json"


def read_index(group):
    path = index_path(group)
    if not path.is_file():
        return {"runs": [], "reports": {}}
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def report(group, key):
    return read_index(group)["reports"][key]


def has_report(group, key):
    return key in read_index(group)["reports"]


@contextmanager
def locked_group(group):
    folder = index_path(group).parent
    folder.mkdir(parents=True, exist_ok=True)
    fd = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield folder
    finally:
        os.close(fd)


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.chmod(0o664)
    temp.replace(path)


def save_report(group, key, value, *, replace=True):
    """Update an individual report without losing other reports or the run index."""
    with locked_group(group):
        data = read_index(group)
        reports = data.setdefault("reports", {})
        if not replace and key in reports:
            raise FileExistsError(f"{index_path(group)} report {key}")
        reports[key] = value
        atomic_json(index_path(group), data)


def owt_train_loss_parts(directory):
    return sorted(directory.glob("train_loss-[0-9][0-9][0-9][0-9].csv"))


def split_owt_train_loss(source, output, *, max_bytes=45_000_000):
    """Write numbered CSVs with the same header and complete records."""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)

    def encode(row):
        buffer.seek(0)
        buffer.truncate()
        writer.writerow(row)
        return buffer.getvalue().encode("utf-8")

    with source.open(encoding="utf-8", newline="") as file, ExitStack() as parts:
        rows = csv.reader(file)
        header = encode(next(rows))
        if len(header) > max_bytes:
            raise ValueError("CSV header exceeds the part size limit")

        def open_part(number):
            part = parts.enter_context((output / f"train_loss-{number:04}.csv").open("xb"))
            part.write(header)
            return part

        number = 1
        part = open_part(number)
        size = len(header)
        for row in rows:
            record = encode(row)
            if len(header) + len(record) > max_bytes:
                raise ValueError("CSV record exceeds the part size limit")
            if size + len(record) > max_bytes:
                part.close()
                number += 1
                part = open_part(number)
                size = len(header)
            part.write(record)
            size += len(record)


def read_rows(group, table):
    """Yield the rows of an existing common CSV without materializing the whole file."""
    directory = DATA / group
    parts = owt_train_loss_parts(directory) if (group, table) == ("owt", "train_loss") else []
    for path in parts or [directory / (table + ".csv")]:
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as file:
                yield from csv.DictReader(file)


def replace_series(group, run, tables, run_entry):
    """Commit a reproduced short run to its existing tables and leave other runs intact."""
    with locked_group(group) as directory:
        with tempfile.TemporaryDirectory(prefix=".trial-", dir=directory) as work:
            for name, (fields, rows) in tables.items():
                target = Path(work) / (name + ".csv")
                with target.open("w", encoding="utf-8", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(row for row in read_rows(group, name) if row["run"] != run)
                    writer.writerows(rows)
            data = read_index(group)
            data["runs"] = [row for row in data["runs"] if row["run"] != run] + [run_entry]
            data["runs"].sort(key=lambda row: row["run"])
            atomic_json(Path(work) / "runs.json", data)
            for path in Path(work).iterdir():
                path.replace(directory / path.name)
