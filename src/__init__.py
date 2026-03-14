import os as _os

# AECRL is PyTorch-first. Some upstream libraries (e.g. `transformers`) may
# import TensorFlow if it is installed, which can introduce noisy warnings or
# protobuf-compat issues in mixed environments. Disable TF by default unless
# the user explicitly opts in.
_os.environ.setdefault("USE_TF", "0")
