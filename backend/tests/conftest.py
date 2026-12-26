"""Point tests at a throwaway SQLite file unless DATABASE_URL is set (as in CI)."""

import os
import tempfile

if "DATABASE_URL" not in os.environ:
    os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp(prefix='nightwatch-tests-')}/jobs.db"
