import inspect
from transformers.quantizers import quantizer_finegrained_fp8 as qfp8
print(inspect.getsource(qfp8)[:4000])
