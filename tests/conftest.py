"""Shared test-process setup.

USE_TF=0: the local transformers + Keras 3 combo breaks `from transformers import ...` at import time unless TF is
disabled. (The pyarrow pre-import for the SFT tests went with them, 2026-10-20.)
"""

import os

os.environ.setdefault("USE_TF", "0")
