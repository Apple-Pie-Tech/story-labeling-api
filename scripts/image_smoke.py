"""In-image smoke test, run by deploy.yml on the build runner before the image is pushed.

Runs inside the built image with its own interpreter, so it fails when the image
cannot work on the architecture it was built for, before Lambda ever sees it:

    docker run --rm --network none -e PYTHONPATH=/app -v "$PWD/scripts:/smoke:ro" \
      --entrypoint /app/.venv/bin/python "$IMAGE" /smoke/image_smoke.py aarch64

1. The interpreter runs the expected architecture (`platform.machine()`).
2. The Lambda Web Adapter binary is built for that architecture too. It is a
   separate image stage (LWA_ARCH in the Dockerfile), and a mismatched adapter
   only fails at the first Lambda cold start.
3. The app imports, which loads every native extension it uses.
4. One clustering pass on a small deterministic seed set, with its duration
   printed so arm64 can be compared with x86_64 (ADR-0012). The run must find
   exactly the topics the seed set was built from.

Prints one JSON line. Needs no network and no AWS credentials.
"""

from __future__ import annotations

import json
import platform
import sys
import time

ADAPTER = "/opt/extensions/lambda-adapter"
# ELF e_machine values, read from the adapter's header (offset 18, little-endian).
ELF_MACHINE = {"aarch64": 0xB7, "x86_64": 0x3E}

SEED_TOPICS = 40
SEED_POINTS = 2000
DIMENSIONS = 1536
# Per-dimension noise around each unit-length topic centre. Points sit at cosine
# ~0.8 from their centre, so same-topic pairs are ~0.36 apart in cosine distance
# and different-topic pairs ~1.0: well either side of the 0.66 threshold.
NOISE_SIGMA = 0.019


def adapter_machine() -> int:
    with open(ADAPTER, "rb") as binary:
        header = binary.read(20)
    if header[:4] != b"\x7fELF":
        raise SystemExit(f"{ADAPTER} is not an ELF binary")
    return int.from_bytes(header[18:20], "little")


def clustering_pass() -> dict[str, float | int]:
    import numpy as np

    from app.clustering import AgglomerativeClusterer
    from app.config import Settings
    from app.vector_store import StoryPoint

    rng = np.random.default_rng(6)
    centres = rng.normal(size=(SEED_TOPICS, DIMENSIONS))
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    topic = np.arange(SEED_POINTS) % SEED_TOPICS
    vectors = centres[topic] + rng.normal(0, NOISE_SIGMA, (SEED_POINTS, DIMENSIONS))
    points = [
        StoryPoint(point_id=f"seed-{i}", vector=vector.tolist(), text="", payload={})
        for i, vector in enumerate(vectors)
    ]

    clusterer = AgglomerativeClusterer(Settings(_env_file=None))
    started = time.perf_counter()
    result = clusterer.cluster(points)
    seconds = time.perf_counter() - started

    if result.clusters_found != SEED_TOPICS or result.noise_points != 0:
        raise SystemExit(
            f"clustering found {result.clusters_found} topics and {result.noise_points} "
            f"noise points; expected {SEED_TOPICS} and 0"
        )
    return {"points": SEED_POINTS, "topics": result.clusters_found, "seconds": round(seconds, 3)}


def main() -> None:
    expected = sys.argv[1] if len(sys.argv) > 1 else "aarch64"
    machine = platform.machine()
    if machine != expected:
        raise SystemExit(f"interpreter runs {machine}, expected {expected}")
    if adapter_machine() != ELF_MACHINE[expected]:
        raise SystemExit(f"{ADAPTER} is not built for {expected}")

    import app.main

    if app.main.app is None:
        raise SystemExit("app.main.app is not defined")

    report = {"machine": machine, "adapter": expected, "import": "ok", **clustering_pass()}
    print(json.dumps(report))


if __name__ == "__main__":
    main()
