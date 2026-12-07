"""Public facade for SQLite WAL SOP/ACL registry and cross-module cache propagation."""

from .contracts import (
    RegistryEpochSnapshot,
    RegistryMutationReceipt,
    StoredAclRule,
    StoredSopDocument,
)
from .service import PlasmaDocRegistryService

__all__ = [
    "PlasmaDocRegistryService",
    "RegistryEpochSnapshot",
    "RegistryMutationReceipt",
    "StoredAclRule",
    "StoredSopDocument",
]
