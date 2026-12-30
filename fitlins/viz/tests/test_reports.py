from pathlib import Path
import json

import pytest
from bids.modeling import BIDSStatsModelsGraph

from ..reports import (
    REPORT_LEVELS,
    build_report_dict,
    normalize_report_levels,
    write_full_report,
)


class TestNormalizeReportLevels:
    def test_defaults_and_special_values(self):
        all_levels = frozenset(REPORT_LEVELS)
        assert normalize_report_levels(None) == all_levels
        assert normalize_report_levels('all') == all_levels
        assert normalize_report_levels(['all']) == all_levels
        assert normalize_report_levels(['run', 'all']) == all_levels
        assert normalize_report_levels('none') == frozenset()
        assert normalize_report_levels(['none']) == frozenset()
        assert normalize_report_levels(['none', 'none']) == frozenset()
        assert normalize_report_levels([]) == frozenset()

    def test_specific_levels_and_case_insensitivity(self):
        assert normalize_report_levels('dataset') == frozenset({'dataset'})
        assert normalize_report_levels(['Dataset']) == frozenset({'dataset'})
        assert normalize_report_levels(('run', 'DATASET')) == frozenset({'run', 'dataset'})
        assert normalize_report_levels(x for x in ['subject', 'session']) == frozenset(
            {'subject', 'session'}
        )

    @pytest.mark.parametrize(
        'bad_value,match',
        [
            ('invalid', 'Unknown report level'),
            (['dataset', 'participant'], 'Unknown report level'),
            (['none', 'dataset'], 'cannot be combined'),
            (['none', 'all'], 'cannot be combined'),
            ([123], 'must be a string'),
        ],
    )
    def test_invalid_values(self, bad_value, match):
        with pytest.raises(ValueError, match=match):
            normalize_report_levels(bad_value)


def test_build_and_write_report_filtered_levels(tmp_path, bids_dset, sample_model):
    layout, _ = bids_dset
    model_dict = json.loads(Path(sample_model).read_text())
    graph = BIDSStatsModelsGraph(layout, model_dict)
    graph.load_collections(desc='preproc', space='T1w')

    deriv_dir = tmp_path / 'deriv'
    work_dir = tmp_path / 'work'
    # Intentionally omit work_dir/reportlets/fitlins to ensure missing dir is handled.
    ds_fig = (
        deriv_dir
        / 'node-dataset'
        / 'reports'
        / 'figures'
        / 'space-T1w_contrast-icecreamGtCake_stat-t_ortho.png'
    )
    ds_fig.parent.mkdir(parents=True, exist_ok=True)
    ds_fig.write_bytes(b'PNG')
    (deriv_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'Fitlins output', 'BIDSVersion': '1.4.0'})
    )

    report_dict = build_report_dict(
        str(deriv_dir), str(work_dir), graph, report_levels=['dataset']
    )
    assert [n['name'] for n in report_dict['nodes']] == ['dataset', 'all_food_good_food']
    assert all(n['level'] == 'dataset' for n in report_dict['nodes'])
    assert report_dict['subjects'] == ['bert', 'ernie', 'gritty']

    run_context = {
        'version': '0.0.0-test',
        'command': 'fitlins --report-levels dataset',
        'timestamp': '2026-01-01 00:00:00 +0000',
    }
    write_full_report(report_dict, run_context, str(deriv_dir))
    report_path = deriv_dir / 'reports' / 'model-junkfoodModel001.html'
    assert report_path.exists()
    html = report_path.read_text()

    # Summary keeps all participants even though run/subject report nodes were skipped.
    assert 'Participants (3): bert, ernie, gritty' in html
    # Model section omits broken run design/correlation/contrast matrix image blocks.
    assert '<h3>Design matrices</h3>' not in html
    assert '<img src=""' not in html
    # Contrasts section renders only dataset-level nodes.
    assert '<h2>Dataset level</h2>' in html
    assert '<h2>All_food_good_food level</h2>' in html
    assert '<h2>Run level</h2>' not in html
    assert '<h2>Subject level</h2>' not in html
    assert 'contrast-icecreamGtCake_stat-t_ortho.png' in html


def test_write_full_report_empty_nodes_and_legacy_dict(tmp_path):
    deriv_dir = tmp_path / 'deriv'
    deriv_dir.mkdir()
    (deriv_dir / 'dataset_description.json').write_text(
        json.dumps({'Name': 'Fitlins output', 'BIDSVersion': '1.4.0'})
    )
    run_context = {
        'version': '0.0.0-test',
        'command': 'fitlins',
        'timestamp': '2026-01-01 00:00:00 +0000',
    }

    # Empty nodes list renders cleanly without Jinja UndefinedError.
    empty_report = {
        'dataset': {'name': 'demo'},
        'model': {'name': 'empty_model'},
        'subjects': ['01'],
        'nodes': [],
    }
    write_full_report(empty_report, run_context, str(deriv_dir))
    empty_html = (deriv_dir / 'reports' / 'model-emptyModel.html').read_text()
    assert '<h3>Design matrices</h3>' not in empty_html
    assert 'Participants (1): 01' in empty_html

    # Legacy node dicts without explicit 'level' key continue to render model plots.
    legacy_report = {
        'dataset': {'name': 'demo'},
        'model': {'name': 'legacy_model'},
        'subjects': ['01'],
        'nodes': [
            {
                'name': 'run',
                'analyses': [
                    {
                        'entities': {'subject': '01'},
                        'design_matrix': 'design.svg',
                        'correlation_matrix': 'corr.svg',
                        'contrast_matrix': 'contrasts.svg',
                        'contrasts': [{'name': 'c1', 'glassbrain': 'c1.png'}],
                    }
                ],
            }
        ],
    }
    write_full_report(legacy_report, run_context, str(deriv_dir))
    legacy_html = (deriv_dir / 'reports' / 'model-legacyModel.html').read_text()
    assert '<h3>Design matrices</h3>' in legacy_html
    assert '<img src="design.svg" />' in legacy_html
