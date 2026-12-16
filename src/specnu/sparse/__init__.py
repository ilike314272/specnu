"""Eigenpairs of large sparse Hermitian matrices, in memory or on disk.

    from specnu.sparse import eigh_auto, CSRBuilder, DiskCSR
    r = eigh_auto(H, 20)                        # lowest 20; picks the method
    with DiskCSR("h.csr", memory_budget=2**30) as H:
        r = eigh_auto(H, 20, which=15000.0)     # nearest to 15000
"""
from .auto import choose, eigh_auto
from .solver import EigResult, eigh_dense, eigsh_jd
from .storage import CSRBuilder, DiskCSR, FormatError, save_csr

__all__ = ["CSRBuilder", "DiskCSR", "EigResult", "FormatError", "choose", "eigh_auto",
           "eigh_dense", "eigsh_jd", "save_csr"]
