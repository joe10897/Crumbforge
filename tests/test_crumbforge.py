import numpy as np

from crumbforge import emit, features, generators, search

ORIGINAL_KEY = b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"


def test_emit_reproduces_cranmer_154():
    src = emit.program("pow", "grad2", ORIGINAL_KEY)
    assert emit.byte_count(src) == 154
    assert src.splitlines()[-1].endswith(".flat[:57])")


def test_emitted_program_runs():
    src = emit.program("sin", "grad2", b"A" * 57)
    X = np.zeros((28, 28), dtype=np.uint8)
    X[10:18, 13:15] = 255
    g = {"X": X}
    exec(src, g)
    assert 0 <= int(g["p"]) <= 9


def test_generator_weights_shape():
    for gen in generators.GENERATORS:
        W = generators.weights(gen, b"hello world")
        assert W.shape == (10, 11)


def test_feature_extract_shapes():
    Xs = np.random.default_rng(0).integers(0, 255, (5, 28, 28)).astype(np.uint8)
    for name in features.TRANSFORMS:
        F = features.extract(name, Xs, k=10)
        assert F.shape == (5, 10)


def test_search_pipeline_smoke():
    rng = np.random.default_rng(0)
    F = rng.normal(size=(500, 20))
    y = (F[:, 0] + F[:, 1] > 0).astype(int)  # binary-ish, classes 0/1 of 10
    model = search.train_softmax(F, y, epochs=50)
    W, b, mu, sd = model
    key = search.snap("sin", W, sd)
    assert len(key) == 20
    acc = search.key_acc("sin", key, F, y)
    assert 0 <= acc <= 100
