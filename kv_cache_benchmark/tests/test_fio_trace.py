import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from kv_cache.benchmark import IntegratedBenchmark


DISTILL = Path(__file__).resolve().parents[1] / 'utils' / 'distill_fio.py'


def profiles_for(trace):
    standalone = subprocess.run(
        [sys.executable, str(DISTILL), '--stdout'], input=trace,
        text=True, capture_output=True, check=True,
    ).stdout
    bench = IntegratedBenchmark.__new__(IntegratedBenchmark)
    bench.model_config = SimpleNamespace(name='test', kv_cache_size_per_token=128)
    bench.num_users = 1
    bench.duration = 1
    capture = bench._parse_bpftrace_output(trace)
    integrated = bench._generate_fio_workload(capture)
    return standalone, integrated


@pytest.mark.parametrize(('interval', 'size'), [
    ('[128, 256)', '128k'),
    ('[256, 512)', '256k'),
    ('[512, 1K)', '512k'),
    ('[512, 1k)', '512k'),
    ('[1k, 2k)', '1m'),
    ('[512K, 1M)', '512m'),
    ('[1]', '1k'),
])
@pytest.mark.parametrize('direction', ['read', 'write'])
def test_replay_preserves_block_size_and_direction(interval, size, direction):
    trace = f'@bssplit_{direction}_kb:\n  {interval} 1000 |@@@@|\n'
    for profile in profiles_for(trace):
        assert '# Total traced I/Os: 1,000 ' in profile
        if direction == 'read':
            assert 'rwmixread=100' in profile.splitlines()
            assert f'bssplit={size}/100,4k/100' in profile.splitlines()
        else:
            assert 'rwmixread=0' in profile.splitlines()
            assert f'bssplit=4k/100,{size}/100' in profile.splitlines()


@pytest.mark.parametrize('trace', [
    '@bssplit_write_kb:\n[512, 1K) 0 |    |',
    '@bssplit_read_kb:\n[4, 8) 17 |@@|\n@bssplit_write_kb:\n[512, bad) 5 |@|',
    '@bssplit_write_kb:\n[0, 1) 12 |@@|',
])
def test_invalid_capture_preserves_existing_output(tmp_path, trace):
    output = tmp_path / 'workload.ini'
    output.write_text('previous workload')
    result = subprocess.run(
        [sys.executable, str(DISTILL), '-o', str(output)], input=trace,
        text=True, capture_output=True,
    )
    assert result.returncode != 0
    assert 'Error:' in result.stderr
    assert output.read_text() == 'previous workload'


def test_mixed_reads_and_writes_at_unit_boundary():
    trace = (
        '@bssplit_read_kb:\n[128, 256) 25 |@@|\n'
        '@bssplit_write_kb:\n[512, 1K) 60 |@@@@|\n[1K, 2K) 15 |@|\n'
    )
    for profile in profiles_for(trace):
        assert '# Total traced I/Os: 100 (25 reads, 75 writes)' in profile
        assert 'rwmixread=25' in profile.splitlines()
        assert 'bssplit=128k/100,512k/80:1m/20' in profile.splitlines()
