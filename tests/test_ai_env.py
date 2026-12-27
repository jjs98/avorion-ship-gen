import sys

import pytest

from avogen.shape.setup import TRIPOSG_DIR


@pytest.mark.ai
def test_gpu_and_triposg_import():
    import torch

    assert torch.cuda.is_available()
    assert float(torch.ones(2, device="cuda").sum()) == 2.0
    sys.path.insert(0, str(TRIPOSG_DIR))
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline

    assert "diso" not in sys.modules
