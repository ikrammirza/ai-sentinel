"""Build the object model for objects.txt ahead of time.

    python -m sentinel.objects.prepare            build it if it is missing or out of date
    python -m sentinel.objects.prepare --force    build it again
    python -m sentinel.objects.prepare --test PICTURE   also list the objects found in a picture

Building needs internet once: ultralytics installs the CLIP package (from GitHub, so git must be
installed) and downloads the YOLO-World weights and the CLIP text model. The result is saved under
outputs/models/; copy that folder with the project to run on a PC without internet.
"""

from __future__ import annotations

import argparse
import sys
import time

from sentinel import config
from sentinel.objects.detector import FALLBACK_WARNING, ObjectDetector, build_open_model, model_path
from sentinel.objects.vocabulary import load_vocabulary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="build the model again even if it exists")
    parser.add_argument("--test", metavar="PICTURE", help="list the objects found in this picture")
    args = parser.parse_args(argv)

    vocabulary = load_vocabulary(config.OBJECT_LIST_PATH)
    print(f"{len(vocabulary.labels)} object names in {config.OBJECT_LIST_PATH}")
    started = time.perf_counter()
    try:
        model = build_open_model(vocabulary, force=args.force)
    except Exception as exc:
        print(f"Could not build the open-vocabulary model: {exc}")
        print(f"WARNING: {FALLBACK_WARNING}")
        print("Check the internet connection and that git is installed (git --version), then run this again.")
        return 1
    print(f"Model ready: {model_path(vocabulary)} ({time.perf_counter() - started:.0f} s)")

    if args.test:
        import cv2

        picture = cv2.imread(args.test)
        if picture is None:
            print(f"Cannot read {args.test}")
            return 1
        detector = ObjectDetector(vocabulary, model)
        started = time.perf_counter()
        found = detector.detect(picture)
        print(f"{len(found)} object(s) in {(time.perf_counter() - started) * 1000:.0f} ms:")
        for s in sorted(found, key=lambda s: -s.confidence):
            print(f"  {s.confidence:.2f}  {s.label} ({s.category})  box {[round(v) for v in s.box]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
