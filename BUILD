# Vendored GCC omp.h so the Swift/CUDA crosstool clang (no omp.h of its own) can
# compile the cpu/OpenMP sources via ccv.bzl's -Iexternal/ccv/ext_omp. Declare it
# here so the lib//:ccv and lib//:cmd targets can reference it as //:ext_omp/omp.h.
exports_files(["ext_omp/omp.h"])