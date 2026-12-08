"""Cosmos-Embed1 remote-code compatibility patch (transformers 5 dropped BERT-era helpers)."""
import builtins
import sys
import types

from curate.curator_next import COMPAT_MARK, OPTIONAL_STAGES, patch_qformer_source, patch_remote_code

HELPERS = ("apply_chunking_to_forward", "find_pruneable_heads_and_indices", "prune_linear_layer")

OLD = '''import torch
from transformers.modeling_utils import (
    PreTrainedModel,
    apply_chunking_to_forward,
    find_pruneable_heads_and_indices,
    prune_linear_layer,
)
from transformers.models.bert.configuration_bert import BertConfig
'''

# the Hub revision Curator downloads now, which failed on the pod: pytorch_utils has no find_pruneable_heads_and_indices
NEW_UPSTREAM = '''import torch
from transformers.modeling_utils import (
    PreTrainedModel,
)
from transformers.pytorch_utils import (
    apply_chunking_to_forward,
    find_pruneable_heads_and_indices,
    prune_linear_layer,
)
from transformers.models.bert.configuration_bert import BertConfig
'''


def _run_with_transformers_5(src: str) -> dict:
    """Execute the patched import section against a stand-in transformers 5 (helpers absent)."""
    fake = {
        "transformers": types.ModuleType("transformers"),
        "transformers.modeling_utils": types.ModuleType("transformers.modeling_utils"),
        "transformers.pytorch_utils": types.ModuleType("transformers.pytorch_utils"),
        "transformers.models": types.ModuleType("transformers.models"),
        "transformers.models.bert": types.ModuleType("transformers.models.bert"),
        "transformers.models.bert.configuration_bert": types.ModuleType("transformers.models.bert.configuration_bert"),
        "torch": types.ModuleType("torch"),
    }
    fake["transformers.modeling_utils"].PreTrainedModel = object
    fake["transformers.models.bert.configuration_bert"].BertConfig = object
    saved = {k: sys.modules.get(k) for k in fake}
    sys.modules.update(fake)
    try:
        ns: dict = {"__builtins__": builtins}
        exec(compile(src, "modeling_qformer.py", "exec"), ns)
        return ns
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_both_upstream_revisions_import_on_transformers_5():
    for src in (OLD, NEW_UPSTREAM):
        new = patch_qformer_source(src)
        assert new is not None and COMPAT_MARK in new
        ns = _run_with_transformers_5(new)
        assert all(callable(ns[h]) for h in HELPERS) and ns["PreTrainedModel"] is object
        assert ns["apply_chunking_to_forward"](lambda x: x * 2, 0, 1, 21) == 42   # chunk_size 0: no torch needed
        assert patch_qformer_source(new) is None                                   # idempotent


def test_the_library_copy_wins_when_it_exists():
    new = patch_qformer_source(NEW_UPSTREAM)
    assert "from transformers.pytorch_utils import apply_chunking_to_forward" in new
    assert new.index("from transformers.pytorch_utils import apply") < new.index("def apply_chunking_to_forward")


def test_patch_remote_code_rewrites_downloaded_copies(tmp_path):
    f = tmp_path / "Cosmos-Embed1-336p" / "modeling_qformer.py"
    f.parent.mkdir()
    f.write_text(NEW_UPSTREAM)
    assert patch_remote_code(tmp_path) == [f]
    assert COMPAT_MARK in f.read_text()
    assert patch_remote_code(tmp_path) == []
    assert patch_remote_code(tmp_path / "missing") == []


def test_only_cut_and_transcode_are_required():
    assert "01-video-cut" not in OPTIONAL_STAGES and "02-video-transcode" not in OPTIONAL_STAGES
    assert "04-video-embed" in OPTIONAL_STAGES and "03-video-caption" in OPTIONAL_STAGES
