"""CPU tests for external staging and exact sample serialization."""
import numpy as np
import pytest
from rl_environment.experiments.hardware_external import _options,_text
from fpgai_research.experiments.hls4ml_csim_stage import CSIM_ONLY
from fpgai_research.experiments.hls4ml_csim_numeric import numeric_matrix

def test_external_exact_original_float32_serialization():
    x=np.asarray([[0.,-.75,1./3],[.75,1e-8,-1e-8]],dtype=np.float32)
    assert np.array_equal(numeric_matrix(_text(x),2,3).astype(np.float32),x)

def test_external_native_options_enable_only_csim_and_synthesis():
    before="array set opt {\n"+"".join(f"    {k} {v}\n" for k,v in CSIM_ONLY.items())+"}\n"
    after=_options(before)
    assert dict((line.split()[0],int(line.split()[1])) for line in after.splitlines()[1:-1])=={**CSIM_ONLY,"synth":1}
    with pytest.raises(ValueError):_options("arbitrary Tcl")
