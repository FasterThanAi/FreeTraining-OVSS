# LoRA-mix run stop, 12 Dec 22:14: DLRSD out of GPU memory (cause: memory held by other programs)

The first DLRSD training unit (U25 draw 0) ran out of memory: "GPU 0 has a total capacity of 15.57 GiB of which
123.69 MiB is free. Process 1619676 has 160.00 MiB memory in use. Including non-PyTorch memory, this process has
14.11 GiB". This unit peaked at 14.16 GiB allocated (14.72 GiB process) when it last ran (5 Dec). With nothing of ours
running, the card now holds 1.37 GB (5 Dec: about 0.9 GB): three desktop sessions (three Xorg + gnome-shell pairs,
about 0.77 GB), Firefox, and the user's 160 MB web service. None of these were touched.

Fix (memory only, same computation): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True in the runners, which cuts the
allocator's fragmentation. If DLRSD still does not fit, the remedy is to log out of the extra desktop sessions (the
user's decision). Every finished unit is kept; the run resumes at DLRSD.
