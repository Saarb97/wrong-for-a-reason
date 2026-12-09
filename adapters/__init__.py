from typing import Dict, Type
from .base import TestedModelAdapter
from .hf_bert import HFBertAdapter
from .sklearn_logreg import SklearnLogRegAdapter
from .external_cmd import ExternalCmdAdapter
from .hf_generic import HFGenericAdapter
from .hf_decoder import HFDecoderAdapter

# hf_llama requires peft; defer import to avoid breaking other adapters
try:
    from .hf_llama import HFLlamaAdapter
    _has_llama = True
except ImportError:
    _has_llama = False

REGISTRY: Dict[str, Type[TestedModelAdapter]] = {
    "hf_bert": HFBertAdapter,
    "sklearn_logreg": SklearnLogRegAdapter,
    "external_cmd": ExternalCmdAdapter,
    "hf_generic": HFGenericAdapter,
    "hf_decoder": HFDecoderAdapter,
    **({"hf_llama": HFLlamaAdapter} if _has_llama else {}),
    }  