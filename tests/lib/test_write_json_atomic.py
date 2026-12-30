import json
import threading

import pytest

import lib.paths
from lib.paths import write_json_atomic


def test_a_failed_write_keeps_the_old_file_and_leaves_no_temp(tmp_path):
    target = tmp_path / "state.json"
    write_json_atomic(target, {"v": 1})

    with pytest.raises(TypeError):
        write_json_atomic(target, {"v": 2, "bad": object()})  # fails half-way through

    assert json.loads(target.read_text(encoding="utf-8")) == {"v": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


def test_a_second_writer_cannot_truncate_the_file_being_published(monkeypatch, tmp_path):
    """A has written its temp file; B opens its own before A publishes."""
    target = tmp_path / "state.json"
    a_written, b_midway, a_done = (threading.Event() for _ in range(3))
    real_dump = json.dump
    published = []

    def dump(data, f, **kw):
        if data["v"] == "a":
            real_dump(data, f, **kw)
            a_written.set()
            assert b_midway.wait(10)
        else:
            f.write("{")  # B is interrupted here, half-way through
            f.flush()
            b_midway.set()
            assert a_done.wait(10)
            f.seek(0)
            real_dump(data, f, **kw)

    monkeypatch.setattr(lib.paths.json, "dump", dump)

    def write_a():
        try:
            write_json_atomic(target, {"v": "a"})
            published.append(target.read_text(encoding="utf-8"))
        except Exception as exc:
            published.append(repr(exc))  # the assertion below shows it
        finally:
            a_done.set()

    a = threading.Thread(target=write_a)
    a.start()
    assert a_written.wait(10)
    b = threading.Thread(target=write_json_atomic, args=(target, {"v": "b"}))
    b.start()
    a.join()
    b.join()

    assert json.loads(published[0]) == {"v": "a"}
