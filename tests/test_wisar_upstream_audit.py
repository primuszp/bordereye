from bordereye.ml.bev.benchmark.upstream_audit import literal_assignments


def test_literal_reader_does_not_execute_code(tmp_path):
    source = tmp_path / 'config.py'
    source.write_text("raise RuntimeError('must not execute')\neval_cfg = {'threshold': 0.1}\ncomputed = open('missing')\n")
    assert literal_assignments(source) == {'eval_cfg': {'threshold': .1}}
