"""Tests for the rotobond ASCII banner."""

from rotobond.utils.title import title


class TestTitle:
    """Tests for the content of the ``title`` banner."""

    def test_title_is_string(self) -> None:
        """Expose the banner as a string."""
        assert isinstance(title, str)

    def test_title_non_empty(self) -> None:
        """Provide a non-empty banner."""
        assert len(title) > 0

    def test_title_contains_version(self) -> None:
        """Include the package version in the banner."""
        from importlib.metadata import version

        assert f"v. {version('rot8')}" in title

    def test_title_contains_mit(self) -> None:
        """Mention the MIT licence in the banner."""
        assert "MIT" in title

    def test_title_contains_author(self) -> None:
        """Credit the author in the banner."""
        assert "Andrea Pellegrini" in title
