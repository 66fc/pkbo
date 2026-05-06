"""Global constants and enums for PKBO."""

from enum import Enum
from pathlib import Path

# Default config paths
DEFAULT_CONFIG_DIR = Path.home() / ".pkbo"
DEFAULT_CONFIG_PATH = DEFAULT_CONFIG_DIR / "config.yaml"
DEFAULT_STATE_FILE = ".pkbo_state.json"

# Frontmatter keys managed by PKBO
PKBO_MANAGED_KEYS = {"tags", "category", "summary", "links"}

# Embedding dimensions for common models
EMBEDDING_DIMS = {
    "all-MiniLM-L6-v2": 384,
    "all-mpnet-base-v2": 768,
    "voyage-3-lite": 1024,
}

# Token thresholds
DEFAULT_SUMMARY_TOKEN_THRESHOLD = 500
DEFAULT_DEDUP_SIMILARITY_THRESHOLD = 0.92
DEFAULT_LINK_TOP_K = 10
DEFAULT_SEARCH_TOP_K = 10
MAX_CHUNK_TOKENS = 8000


class EmbeddingBackend(str, Enum):
    LOCAL = "local"
    VOYAGE = "voyage"
    OPENAI = "openai"


class JobType(str, Enum):
    FULL_ORGANIZATION = "full_organization"
    CLASSIFY_INCOMING = "classify_incoming"
    DEDUP_SCAN = "dedup_scan"
    REBUILD_EMBEDDINGS = "rebuild_embeddings"
