"""Скачивает закреплённые JAR для s3a в каталог jars Spark и сверяет sha1.

Несколько попыток и зеркало Maven Central на случай сетевых обрывов;
целостность гарантирует сверка sha1.
"""

import hashlib
import sys
import time
import urllib.request
from pathlib import Path

MIRRORS = (
    "https://repo1.maven.org/maven2",
    "https://maven-central.storage-download.googleapis.com/maven2",
    "https://repo.maven.apache.org/maven2",
)
JARS = [
    ("org/apache/hadoop/hadoop-aws/3.3.4/hadoop-aws-3.3.4.jar",
     "a65839fbf1869f81a1632e09f415e586922e4f80"),
    ("com/amazonaws/aws-java-sdk-bundle/1.12.262/aws-java-sdk-bundle-1.12.262.jar",
     "02deec3a0ad83d13d032b1812421b23d7a961eea"),
]


def fetch(path: str, sha1: str) -> bytes:
    last_error = None
    for attempt in range(1, 6):
        for mirror in MIRRORS:
            try:
                data = urllib.request.urlopen(f"{mirror}/{path}", timeout=300).read()
            except OSError as error:
                last_error = error
                print(f"attempt {attempt} {mirror}: {error}", flush=True)
                continue
            if hashlib.sha1(data).hexdigest() == sha1:
                return data
            last_error = RuntimeError(f"sha1 mismatch from {mirror}")
        time.sleep(5 * attempt)
    raise SystemExit(f"cannot download {path}: {last_error}")


def main(target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for path, sha1 in JARS:
        (target / path.rsplit("/", 1)[1]).write_bytes(fetch(path, sha1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
