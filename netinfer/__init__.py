"""NetInfer. Qwen3.8-27B W8A8 text inference on four Ascend 910B4s."""

TP = 4
SLOTS = 16
CONTEXT = 65_536
MAX_NEW = 4_096
PAGE = 128
# One extra page for uncommitted draft tokens at the window boundary.
TABLE_WIDTH = (CONTEXT + MAX_NEW) // PAGE + 1
VOCAB = 248_320
EOS = (248_046, 248_044)
