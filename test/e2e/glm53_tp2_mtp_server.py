"""The GLM-5.3 (MXFP4) TP2 servers with MTP that the TP2 MTP serving test
launches: glm53_server.TP2_ARGS (FP8 KV, Triton DSA) and one draft chain of 4
tokens (``ARGS``) or 6 (``ARGS_MTP6``). The launches verify up to three MTP4
requests or two MTP6 requests (12 rows); larger batches run SGLang's forward."""

from glm53_server import ENV, MODEL, TP2_ARGS, mtp

__all__ = ["ARGS", "ARGS_MTP6", "ENV", "MODEL"]

ARGS = [*TP2_ARGS, *mtp(4)]
ARGS_MTP6 = [*TP2_ARGS, *mtp(6)]
