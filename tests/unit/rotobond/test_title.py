from rotobond.utils.title import title


class TestTitle:
    def test_title_is_string(self):
        assert isinstance(title, str)

    def test_title_non_empty(self):
        assert len(title) > 0

    def test_title_contains_version(self):
        assert "0.0.1" in title

    def test_title_contains_mit(self):
        assert "MIT" in title

    def test_title_contains_author(self):
        assert "Andrea Pellegrini" in title
