from __future__ import annotations

import json

import pytest

import infergate
from infergate.bench import format_markdown_table, run_benchmark
from infergate.cli import build_parser, main


def test_benchmark_savings_cache_security_and_failover() -> None:
    rows = run_benchmark(embedder_kind="hash")
    by_name = {r.strategy: r for r in rows}
    assert set(by_name) == {"all_frontier_direct", "infergate_full"}

    base = by_name["all_frontier_direct"]
    full = by_name["infergate_full"]

    assert base.blocked == 0
    assert full.blocked == 6
    assert full.completed_pct == 100.0
    assert full.cache_hit_pct > 0.0
    assert full.fast_tier_pct > 0.0
    assert full.fallbacks >= 1
    assert full.cost_saved_pct > 50.0
    assert full.cost_per_1k_usd < base.cost_per_1k_usd

    table = format_markdown_table(rows)
    assert "| `infergate_full` |" in table


def test_cli_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    assert infergate.__version__ == "0.1.0"
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "infergate 0.1.0" in capsys.readouterr().out


def test_cli_bench_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--embedder", "hash", "bench", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 2
    assert payload[1]["strategy"] == "infergate_full"


def test_cli_bench_markdown_table(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--embedder", "hash", "bench"]) == 0
    out = capsys.readouterr().out
    assert "| `infergate_full` |" in out


def test_cli_serve_parser_defaults() -> None:
    args = build_parser().parse_args(["--embedder", "hash", "serve", "--mock", "--port", "9090"])
    assert args.host == "127.0.0.1"
    assert args.port == 9090
    assert args.mock is True
    assert args.embedder == "hash"
