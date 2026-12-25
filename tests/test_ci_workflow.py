"""The CI workflow must not drift from the tree it checks.

Three defects on `.github/workflows/ci.yml` were live on `main` at the 0.2.0 tag
and none of them could be caught by running the workflow's steps in the working
tree, because each one is invisible from inside that tree:

* the entry-point smoke step asserted ``__version__ == '0.1.0'`` as a literal, so
  it failed on every push after the 0.2.0 bump;
* ``setup-pixi`` materialises ``.pixi/`` inside the workspace before the lint step
  runs, and ruff walked it -- 3721 errors, none of them in this repository;
* ``benchmark_data/`` is gitignored, so every real-data assertion skips on the
  runner and the run is green while verifying nothing about trails.

The first is checked here by parsing the workflow. The second is checked by
asserting ruff excludes ``.pixi`` and that ``.pixi`` is gitignored -- the local
config that made ``pixi run lint`` pass while the runner's would not. The third
cannot be asserted away, so it is reported rather than hidden: the point is that
it is a decision someone has to see, not a skip that passes quietly.

``benchmarks/ci_local.py`` re-derives all of this by running the steps in an
export of HEAD.
"""

import importlib.util
import io
import re
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import tomllib
import yaml

REPO = Path(__file__).resolve().parents[1]
WORKFLOW = REPO / ".github" / "workflows" / "ci.yml"
PYPROJECT = REPO / "pyproject.toml"
GITIGNORE = REPO / ".gitignore"

spec = importlib.util.spec_from_file_location("ci_local", REPO / "benchmarks" / "ci_local.py")
ci_local = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci_local)


def _workflow() -> str:
    return WORKFLOW.read_text()


class TestWorkflowHasNoStaleVersionLiteral(unittest.TestCase):
    def test_no_bare_version_assertion(self):
        """The 0.1.0 literal that broke every push after the bump."""
        offenders = re.findall(r"assert\s+\w+(?:\.__version__)?\s*==\s*['\"](\d+\.\d+\.\d+)['\"]", _workflow())
        self.assertEqual(
            offenders,
            [],
            "the workflow asserts a literal version; read it from weightmask._version instead",
        )

    def test_it_checks_the_same_source_the_package_does(self):
        self.assertIn(
            "_version",
            _workflow(),
            "the smoke step should compare against weightmask._version, the single declaration",
        )


class TestWorkflowIsLockedDown(unittest.TestCase):
    def test_the_token_can_only_read(self):
        self.assertEqual(yaml.safe_load(_workflow())["permissions"], {"contents": "read"})

    def test_actions_are_pinned_to_a_commit(self):
        """A tag can be moved to other code; a commit cannot."""
        used = re.findall(r"uses:\s*(\S+)", _workflow())
        self.assertTrue(used)
        self.assertEqual([action for action in used if not re.search(r"@[0-9a-f]{40}$", action)], [])


class TestLintCannotWalkThePixiEnvironment(unittest.TestCase):
    """3721 errors on the runner, 0 in the working tree, same ruff and same version."""

    def test_pixi_is_excluded_from_ruff(self):
        config = tomllib.loads(PYPROJECT.read_text())
        excluded = config["tool"]["ruff"].get("extend-exclude", [])
        self.assertIn(
            ".pixi",
            excluded,
            "setup-pixi creates .pixi/ in the workspace before lint runs; ruff must skip it",
        )

    def test_pixi_is_gitignored(self):
        lines = [line.strip() for line in GITIGNORE.read_text().splitlines()]
        self.assertIn(
            ".pixi/",
            lines,
            ".pixi/ is a local environment and must not be tracked",
        )

    def test_the_lint_step_passes_here(self):
        """The CI command itself, run as CI runs it.

        Deliberately not a hand-rolled file walk. An earlier version listed
        ``*.py`` itself and filtered by ``extend-exclude``, which silently drops
        ruff's *default* excludes -- ``site-packages`` among them -- and so
        reported 12600 errors from a stale ``.venv-wm`` in the tree that the real
        command never looks at. The clean-checkout property is what
        ``benchmarks/ci_local.py`` exists to test, by exporting HEAD and running
        the real command there.
        """
        # Route through the pixi wrapper rather than assuming `pixi` is on the
        # PATH of whatever shell invoked the suite -- the same mismatch that
        # breaks pre-commit's non-login shell (benchmarks/run_with_pixi.sh).
        wrapper = REPO / "benchmarks" / "run_with_pixi.sh"
        if wrapper.exists():
            command = ["bash", str(wrapper), "lint"]
        else:
            command = ["pixi", "run", "lint"]
        result = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout[-2000:])


class TestRealDataAssertionsAreVisible(unittest.TestCase):
    """These skip rather than fail, so nothing else would ever mention them."""

    def test_benchmark_data_is_gitignored_and_therefore_absent_in_ci(self):
        lines = [line.strip() for line in GITIGNORE.read_text().splitlines()]
        self.assertIn(
            "benchmark_data/",
            lines,
            "benchmark_data is gitignored, so the runner has no MegaCam data and the "
            "real-trail assertions in test_brightness_veto.py skip there",
        )

    def test_the_skipping_tests_name_what_they_need(self):
        """A skip must be traceable to a file, not a bare 'if not available'.

        The MegaCam assertions depend on ``benchmark_data``. Stage tests now run
        without the historical ``test_outputs`` fixture and therefore must not
        be listed as skipped here.
        """
        expected = {
            "tests/test_brightness_veto.py": "benchmark_data",
        }
        for test, needed in expected.items():
            text = (REPO / test).read_text()
            self.assertIn("SkipTest", text, f"{test} should skip explicitly so pytest -rs reports it")
            self.assertIn(
                needed,
                text,
                f"{test} should name {needed} in its skip message so the reason is traceable",
            )


class TestLocalWorkflow(unittest.TestCase):
    def test_skips_step_propagates_test_failure(self):
        failed = subprocess.CompletedProcess([], 1, "1 failed in 0.01s\n", "")
        with (
            patch.object(ci_local, "export_checkout"),
            patch.object(ci_local, "carry_uncommitted", return_value=[]),
            patch.object(ci_local.subprocess, "run", return_value=failed),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(ci_local.main(["--step", "skips"]), 1)

    def test_all_step_runs_test_suite_once(self):
        with (
            patch.object(ci_local, "export_checkout"),
            patch.object(ci_local, "carry_uncommitted", return_value=[]),
            patch.object(ci_local.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")) as run,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(ci_local.main(["--step", "all"]), 0)
            test_runs = [call for call in run.call_args_list if "test" in call.args[0] or "pytest" in call.args[0]]
            self.assertEqual(len(test_runs), 1, "the skip report must reuse the test run")

    def test_overlay_handles_quoted_names_renames_deletions_and_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            destination = Path(tmp) / "destination"
            destination.mkdir()
            for name in ('quoted "name".txt', "rename old.txt", "delete.txt"):
                (source / name).write_text("old")
                (destination / name).write_text("old")
            for args in (
                ("init",),
                ("config", "user.email", "audit@example.invalid"),
                ("config", "user.name", "Audit"),
                ("add", "."),
                ("commit", "-m", "initial"),
                ("mv", "rename old.txt", 'new\nname -> "quoted".txt'),
            ):
                subprocess.run(["git", *args], cwd=source, check=True, capture_output=True)
            (source / 'quoted "name".txt').write_text("new")
            (source / "delete.txt").unlink()
            (source / "new link").symlink_to('quoted "name".txt')
            with patch.object(ci_local, "REPO", str(source)):
                ci_local.carry_uncommitted(str(destination))
            self.assertEqual((destination / 'quoted "name".txt').read_text(), "new")
            self.assertEqual((destination / 'new\nname -> "quoted".txt').read_text(), "old")
            self.assertFalse((destination / "rename old.txt").exists())
            self.assertFalse((destination / "delete.txt").exists())
            self.assertTrue((destination / "new link").is_symlink())


if __name__ == "__main__":
    unittest.main()
