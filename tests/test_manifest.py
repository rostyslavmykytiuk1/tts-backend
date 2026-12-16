from lighttts.data import read_id_list, read_manifest


def test_manifest_skips_blank_lines(tmp_path):
    path = tmp_path / "m.jsonl"
    path.write_text('{"id": "a"}\n\n{"id": "b"}\n\n\n', encoding="utf-8")
    assert [r["id"] for r in read_manifest(path)] == ["a", "b"]


def test_id_list_ignores_comments_and_blank_lines(tmp_path):
    path = tmp_path / "ids.txt"
    path.write_text("# header comment\nclip_1\n\nclip_2# no space before comment\n"
                    "  clip_3   # indented, spaced comment\n", encoding="utf-8")
    assert read_id_list(path) == {"clip_1", "clip_2", "clip_3"}
