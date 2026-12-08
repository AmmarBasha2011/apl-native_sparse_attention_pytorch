"""مولّد تلقائياً — مكتبة native_sparse_attention_pytorch لـ APL.

مكتبة native_sparse_attention_pytorch للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية native_sparse_attention_pytorch، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

NATIVE_SPARSE_ATTENTION_PYTORCH_FUNCS = {
    "ناتيف_سبارس_اتينتيون_بيتورتش_ترانسفورمير_اتينتيون": "native_sparse_attention_pytorch.transformer.Attention",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ترانسفورمير_اتينتيون_فوروارد": "native_sparse_attention_pytorch.transformer.Attention.forward",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ترانسفورمير_افتراضي": "native_sparse_attention_pytorch.transformer.default",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ترانسفورمير_ترانسفورمير": "native_sparse_attention_pytorch.transformer.Transformer",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ترانسفورمير_ترانسفورمير_عينة": "native_sparse_attention_pytorch.transformer.Transformer.sample",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ترانسفورمير_ترانسفورمير_فوروارد": "native_sparse_attention_pytorch.transformer.Transformer.forward",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ترانسفورمير_توب_ك": "native_sparse_attention_pytorch.transformer.top_k",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ترانسفورمير_جومبيل_عينة": "native_sparse_attention_pytorch.transformer.gumbel_sample",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ترانسفورمير_جومبيل_نويس": "native_sparse_attention_pytorch.transformer.gumbel_noise",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ترانسفورمير_سجل": "native_sparse_attention_pytorch.transformer.log",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ترانسفورمير_عند_موست_واحد_من": "native_sparse_attention_pytorch.transformer.at_most_one_of",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ترانسفورمير_فيد_فوروارد": "native_sparse_attention_pytorch.transformer.FeedForward",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ترانسفورمير_يكسيستس": "native_sparse_attention_pytorch.transformer.exists",
    "ناتيف_سبارس_اتينتيون_بيتورتش_تريتون_ناتيف_سبارس_اتينتيون_NSA": "native_sparse_attention_pytorch.triton_native_sparse_attention.NSA",
    "ناتيف_سبارس_اتينتيون_بيتورتش_تريتون_ناتيف_سبارس_اتينتيون_NSA_باكوارد": "native_sparse_attention_pytorch.triton_native_sparse_attention.NSA.backward",
    "ناتيف_سبارس_اتينتيون_بيتورتش_تريتون_ناتيف_سبارس_اتينتيون_NSA_فوروارد": "native_sparse_attention_pytorch.triton_native_sparse_attention.NSA.forward",
    "ناتيف_سبارس_اتينتيون_بيتورتش_تريتون_ناتيف_سبارس_اتينتيون_افتراضي": "native_sparse_attention_pytorch.triton_native_sparse_attention.default",
    "ناتيف_سبارس_اتينتيون_بيتورتش_تريتون_ناتيف_سبارس_اتينتيون_حشو_إلى_مولتيبل": "native_sparse_attention_pytorch.triton_native_sparse_attention.pad_to_multiple",
    "ناتيف_سبارس_اتينتيون_بيتورتش_تريتون_ناتيف_سبارس_اتينتيون_حشو_عند_ديم": "native_sparse_attention_pytorch.triton_native_sparse_attention.pad_at_dim",
    "ناتيف_سبارس_اتينتيون_بيتورتش_تريتون_ناتيف_سبارس_اتينتيون_ديفيسيبل_حسب": "native_sparse_attention_pytorch.triton_native_sparse_attention.divisible_by",
    "ناتيف_سبارس_اتينتيون_بيتورتش_تريتون_ناتيف_سبارس_اتينتيون_راوند_وب_مولتيبل": "native_sparse_attention_pytorch.triton_native_sparse_attention.round_up_multiple",
    "ناتيف_سبارس_اتينتيون_بيتورتش_تريتون_ناتيف_سبارس_اتينتيون_ناتيف_سبارس_اتن_باكوارد": "native_sparse_attention_pytorch.triton_native_sparse_attention.native_sparse_attn_backward",
    "ناتيف_سبارس_اتينتيون_بيتورتش_تريتون_ناتيف_سبارس_اتينتيون_ناتيف_سبارس_اتن_فوروارد": "native_sparse_attention_pytorch.triton_native_sparse_attention.native_sparse_attn_forward",
    "ناتيف_سبارس_اتينتيون_بيتورتش_تريتون_ناتيف_سبارس_اتينتيون_ناتيف_سبارس_اتيند": "native_sparse_attention_pytorch.triton_native_sparse_attention.native_sparse_attend",
    "ناتيف_سبارس_اتينتيون_بيتورتش_تريتون_ناتيف_سبارس_اتينتيون_هل_كونتيجواوس": "native_sparse_attention_pytorch.triton_native_sparse_attention.is_contiguous",
    "ناتيف_سبارس_اتينتيون_بيتورتش_تريتون_ناتيف_سبارس_اتينتيون_يكسيستس": "native_sparse_attention_pytorch.triton_native_sparse_attention.exists",
    "ناتيف_سبارس_اتينتيون_بيتورتش_تينسور_تيبينج_تورتش_تيبينج": "native_sparse_attention_pytorch.tensor_typing.TorchTyping",
    "ناتيف_سبارس_اتينتيون_بيتورتش_كومبريس_نيتوركس_اتينتيون_بول": "native_sparse_attention_pytorch.compress_networks.AttentionPool",
    "ناتيف_سبارس_اتينتيون_بيتورتش_كومبريس_نيتوركس_اتينتيون_بول_فوروارد": "native_sparse_attention_pytorch.compress_networks.AttentionPool.forward",
    "ناتيف_سبارس_اتينتيون_بيتورتش_كومبريس_نيتوركس_افتراضي": "native_sparse_attention_pytorch.compress_networks.default",
    "ناتيف_سبارس_اتينتيون_بيتورتش_كومبريس_نيتوركس_سيمبل_ترانسفورمير_فيد_فوروارد": "native_sparse_attention_pytorch.compress_networks.SimpleTransformerFeedForward",
    "ناتيف_سبارس_اتينتيون_بيتورتش_كومبريس_نيتوركس_سيمبل_ترانسفورمير_فيد_فوروارد_فوروارد": "native_sparse_attention_pytorch.compress_networks.SimpleTransformerFeedForward.forward",
    "ناتيف_سبارس_اتينتيون_بيتورتش_كومبريس_نيتوركس_سيمبل_ترانسفورمير_لير": "native_sparse_attention_pytorch.compress_networks.SimpleTransformerLayer",
    "ناتيف_سبارس_اتينتيون_بيتورتش_كومبريس_نيتوركس_سيمبل_ترانسفورمير_لير_فوروارد": "native_sparse_attention_pytorch.compress_networks.SimpleTransformerLayer.forward",
    "ناتيف_سبارس_اتينتيون_بيتورتش_كومبريس_نيتوركس_سيمبل_مولتيهيد_سيلف_اتينتيون": "native_sparse_attention_pytorch.compress_networks.SimpleMultiheadSelfAttention",
    "ناتيف_سبارس_اتينتيون_بيتورتش_كومبريس_نيتوركس_سيمبل_مولتيهيد_سيلف_اتينتيون_فوروارد": "native_sparse_attention_pytorch.compress_networks.SimpleMultiheadSelfAttention.forward",
    "ناتيف_سبارس_اتينتيون_بيتورتش_كومبريس_نيتوركس_سينجل_بروجيكتيون": "native_sparse_attention_pytorch.compress_networks.SingleProjection",
    "ناتيف_سبارس_اتينتيون_بيتورتش_كومبريس_نيتوركس_سينجل_بروجيكتيون_فوروارد": "native_sparse_attention_pytorch.compress_networks.SingleProjection.forward",
    "ناتيف_سبارس_اتينتيون_بيتورتش_كومبريس_نيتوركس_كومبريس_ترانسفورمير": "native_sparse_attention_pytorch.compress_networks.CompressTransformer",
    "ناتيف_سبارس_اتينتيون_بيتورتش_كومبريس_نيتوركس_كومبريس_ترانسفورمير_فوروارد": "native_sparse_attention_pytorch.compress_networks.CompressTransformer.forward",
    "ناتيف_سبارس_اتينتيون_بيتورتش_كومبريس_نيتوركس_كونف_لينير_كومبريس": "native_sparse_attention_pytorch.compress_networks.ConvLinearCompress",
    "ناتيف_سبارس_اتينتيون_بيتورتش_كومبريس_نيتوركس_كونف_لينير_كومبريس_فوروارد": "native_sparse_attention_pytorch.compress_networks.ConvLinearCompress.forward",
    "ناتيف_سبارس_اتينتيون_بيتورتش_كومبريس_نيتوركس_مجمّع_MLP": "native_sparse_attention_pytorch.compress_networks.GroupedMLP",
    "ناتيف_سبارس_اتينتيون_بيتورتش_كومبريس_نيتوركس_مجمّع_MLP_فوروارد": "native_sparse_attention_pytorch.compress_networks.GroupedMLP.forward",
    "ناتيف_سبارس_اتينتيون_بيتورتش_كومبريس_نيتوركس_يكسيستس": "native_sparse_attention_pytorch.compress_networks.exists",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ناتيف_سبارس_اتينتيون_أقصى_نيج_قيمة": "native_sparse_attention_pytorch.native_sparse_attention.max_neg_value",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ناتيف_سبارس_اتينتيون_إنشاء_فين_ماسك": "native_sparse_attention_pytorch.native_sparse_attention.create_fine_mask",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ناتيف_سبارس_اتينتيون_إنشاء_كومبريس_ماسك": "native_sparse_attention_pytorch.native_sparse_attention.create_compress_mask",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ناتيف_سبارس_اتينتيون_إنشاء_منزلق_ماسك": "native_sparse_attention_pytorch.native_sparse_attention.create_sliding_mask",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ناتيف_سبارس_اتينتيون_اتيند": "native_sparse_attention_pytorch.native_sparse_attention.attend",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ناتيف_سبارس_اتينتيون_افتراضي": "native_sparse_attention_pytorch.native_sparse_attention.default",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ناتيف_سبارس_اتينتيون_باك_واحد_ويث_ينفيرس": "native_sparse_attention_pytorch.native_sparse_attention.pack_one_with_inverse",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ناتيف_سبارس_اتينتيون_حشو_عند_ديم": "native_sparse_attention_pytorch.native_sparse_attention.pad_at_dim",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ناتيف_سبارس_اتينتيون_ديفيسيبل_حسب": "native_sparse_attention_pytorch.native_sparse_attention.divisible_by",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ناتيف_سبارس_اتينتيون_راوند_دون_مولت": "native_sparse_attention_pytorch.native_sparse_attention.round_down_mult",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ناتيف_سبارس_اتينتيون_راوند_وب_مولت": "native_sparse_attention_pytorch.native_sparse_attention.round_up_mult",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ناتيف_سبارس_اتينتيون_سبارس_اتينتيون": "native_sparse_attention_pytorch.native_sparse_attention.SparseAttention",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ناتيف_سبارس_اتينتيون_سبارس_اتينتيون_فوروارد": "native_sparse_attention_pytorch.native_sparse_attention.SparseAttention.forward",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ناتيف_سبارس_اتينتيون_سبارس_اتينتيون_فوروارد_ينفيرينك": "native_sparse_attention_pytorch.native_sparse_attention.SparseAttention.forward_inference",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ناتيف_سبارس_اتينتيون_ستريغت_ثراوغ": "native_sparse_attention_pytorch.native_sparse_attention.straight_through",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ناتيف_سبارس_اتينتيون_هل_يمبتي": "native_sparse_attention_pytorch.native_sparse_attention.is_empty",
    "ناتيف_سبارس_اتينتيون_بيتورتش_ناتيف_سبارس_اتينتيون_يكسيستس": "native_sparse_attention_pytorch.native_sparse_attention.exists",
}

NATIVE_SPARSE_ATTENTION_PYTORCH_CONSTS = {
    "ناتيف_سبارس_اتينتيون_بيتورتش_تريتون_ناتيف_سبارس_اتينتيون_تريتون_BLOCK_SIZE": "native_sparse_attention_pytorch.triton_native_sparse_attention.TRITON_BLOCK_SIZE",
    "ناتيف_سبارس_اتينتيون_بيتورتش_تريتون_ناتيف_سبارس_اتينتيون_ينستال_كوماند": "native_sparse_attention_pytorch.triton_native_sparse_attention.INSTALL_COMMAND",
}

IMPORT_MODULES = ['native_sparse_attention_pytorch', 'native_sparse_attention_pytorch.compress_networks', 'native_sparse_attention_pytorch.native_sparse_attention', 'native_sparse_attention_pytorch.tensor_typing', 'native_sparse_attention_pytorch.transformer', 'native_sparse_attention_pytorch.triton_native_sparse_attention']
IMPORT_CHECK = r"(?<![\w.])(?:native_sparse_attention_pytorch)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

NATIVE_SPARSE_ATTENTION_PYTORCH_HELP = [
    "# native_sparse_attention_pytorch - مكتبة native_sparse_attention_pytorch للغة APL",
]

_NATIVE_SPARSE_ATTENTION_PYTORCH_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _native_sparse_attention_pytorch_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in NATIVE_SPARSE_ATTENTION_PYTORCH_CONSTS:
        return NATIVE_SPARSE_ATTENTION_PYTORCH_CONSTS[word]
    if word in NATIVE_SPARSE_ATTENTION_PYTORCH_FUNCS:
        return NATIVE_SPARSE_ATTENTION_PYTORCH_FUNCS[word] + (open_paren or "")
    return match.group(0)


def NATIVE_SPARSE_ATTENTION_PYTORCH_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _NATIVE_SPARSE_ATTENTION_PYTORCH_TOKEN.sub(_native_sparse_attention_pytorch_replace, text)
