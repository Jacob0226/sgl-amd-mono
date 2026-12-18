"""Named implementations of a model's monokernels (``IMPLEMENTATIONS``): each
registers under the backend SGLang looks up for ``--enable-amd-monokernel <name>``,
beside the model's default in ``SPECS``."""

import importlib
import re
from unittest import mock

import pytest

import sgl_amd_mono

try:
    from sglang.kernels.plugin_kernels.amd import spec as registry
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels import spec as registry

ARCH = "FakeMonoForCausalLM"


def _spec(path):
    module, _, attr = path.partition(":")
    return getattr(importlib.import_module(module), attr)


def test_an_implementation_registers_under_its_own_backend():
    implementations = {"other": {(ARCH, None): "fake_module:SPEC"}}
    with (
        mock.patch.dict(registry._REGISTRY, clear=True),
        mock.patch.object(sgl_amd_mono, "IMPLEMENTATIONS", implementations),
    ):
        sgl_amd_mono.register_specs()
        other = sgl_amd_mono.backend_of("other")
        assert other == f"{sgl_amd_mono.BACKEND}-other"
        assert registry.spec_registered(backend=other, architectures=[ARCH])
        # a bare flag runs the defaults only
        assert not registry.spec_registered(
            backend=sgl_amd_mono.BACKEND, architectures=[ARCH]
        )
        for architecture, model_type in sgl_amd_mono.SPECS:
            assert registry.spec_registered(
                backend=sgl_amd_mono.BACKEND,
                architectures=[architecture],
                model_type=model_type,
            )


def test_the_backends_are_the_ones_sglang_looks_up():
    backend_of = getattr(registry, "backend_of", None)
    if backend_of is None:
        pytest.skip("this SGLang's --enable-amd-monokernel takes no value")
    for implementation in (True, "gluon", "flydsl_v2"):
        assert sgl_amd_mono.backend_of(implementation) == backend_of(implementation)


def test_each_implementation_is_a_spec_of_its_own():
    """The flag accepts the name, the path is a spec, and its name differs from the
    model's default so that the startup log tells them apart."""
    for name, specs in sgl_amd_mono.IMPLEMENTATIONS.items():
        assert re.fullmatch(r"[a-z][a-z0-9_]*", name), name
        for key, path in specs.items():
            spec = _spec(path)
            assert isinstance(spec, registry.MonoSpec), path
            if key in sgl_amd_mono.SPECS:
                assert spec.name != _spec(sgl_amd_mono.SPECS[key]).name, path
