"""Start the AI Sentinel monitoring service:  python service.py

The service itself is sentinel/monitoring/runner.py. This file stays in the project folder so the
Cameras page and existing instructions keep working.
"""

import sys

from sentinel.monitoring.runner import main

if __name__ == "__main__":
    sys.exit(main())
