from gkmsvm._threading import pin_threading_layer, set_num_threads

pin_threading_layer()

from gkmsvm.codec import (
    encode_batch,
    one_hot_decode,
    one_hot_encode,
    reverse_complement,
    validate,
)
from gkmsvm.deltasvm import DeltaSVM
from gkmsvm.explain import gkmexplain, mutation_impact
from gkmsvm.fasta import (
    extract_loci,
    extract_variants,
    read_fasta,
    read_variants,
    write_fasta,
)
from gkmsvm.importers.classic import load_classic_model
from gkmsvm.importers.deltasvm import load_deltasvm_model
from gkmsvm.importers.lsgkm import load_lsgkm_model
from gkmsvm.importers.r_gkmsvm import load_r_gkmsvm_model
from gkmsvm.ism import ism
from gkmsvm.negatives import dinuc_shuffle, generate_gc_matched_negatives
from gkmsvm.serialization import (
    load_deltasvm_npz,
    load_model,
    load_npz,
    save_deltasvm_npz,
    save_lsgkm,
    save_npz,
)
from gkmsvm.svm import KERNEL_ALIASES, GkmSVM, resolve_kernel_type
from gkmsvm.train import (
    cross_val_gkmsvm,
    cross_val_gkmsvr,
    train_gkmsvm,
    train_gkmsvr,
)

__all__ = [
    "set_num_threads",
    "one_hot_encode",
    "one_hot_decode",
    "reverse_complement",
    "validate",
    "encode_batch",
    "GkmSVM",
    "KERNEL_ALIASES",
    "resolve_kernel_type",
    "DeltaSVM",
    "load_lsgkm_model",
    "load_classic_model",
    "load_r_gkmsvm_model",
    "load_deltasvm_model",
    "read_fasta",
    "write_fasta",
    "extract_loci",
    "read_variants",
    "extract_variants",
    "dinuc_shuffle",
    "generate_gc_matched_negatives",
    "ism",
    "gkmexplain",
    "mutation_impact",
    "train_gkmsvm",
    "train_gkmsvr",
    "cross_val_gkmsvm",
    "cross_val_gkmsvr",
    "load_model",
    "load_npz",
    "save_npz",
    "save_lsgkm",
    "save_deltasvm_npz",
    "load_deltasvm_npz",
]
