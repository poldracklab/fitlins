import json
from pathlib import Path

import pytest

from ..run import get_parser, run_fitlins


def test_parser_report_levels():
    parser = get_parser()

    default_opts = parser.parse_args(['bids', 'out', 'dataset'])
    assert default_opts.report_levels is None

    dataset_opts = parser.parse_args(['bids', 'out', 'dataset', '--report-levels', 'dataset'])
    assert dataset_opts.report_levels == ['dataset']

    multi_opts = parser.parse_args(
        ['bids', 'out', 'dataset', '--report-levels', 'run', 'dataset']
    )
    assert multi_opts.report_levels == ['run', 'dataset']

    none_opts = parser.parse_args(['bids', 'out', 'dataset', '--report-levels', 'none'])
    assert none_opts.report_levels == ['none']

    with pytest.raises(SystemExit):
        parser.parse_args(['bids', 'out', 'dataset', '--report-levels', 'invalid'])


def test_run_fitlins_rejects_invalid_report_level_combos(tmp_path):
    bids_dir = tmp_path / 'bids'
    out_dir = tmp_path / 'out'
    bids_dir.mkdir()

    with pytest.raises(ValueError, match='Cannot combine --reports-only'):
        run_fitlins(
            [str(bids_dir), str(out_dir), 'dataset', '--reports-only', '--report-levels', 'none']
        )

    with pytest.raises(ValueError, match='cannot be combined'):
        run_fitlins(
            [str(bids_dir), str(out_dir), 'dataset', '--report-levels', 'none', 'dataset']
        )


def test_run_fitlins_report_levels_none_skips_reporting(
    monkeypatch, tmp_path, bids_dir, bids_dset, sample_model
):
    from nipype.pipeline import engine as pe

    from .. import run as cli_run

    _, database_path = bids_dset
    captured = {}

    def _capture_run(self, *args, **kwargs):
        captured['nodes'] = set(self.list_node_names())
        captured['plugin'] = kwargs.get('plugin')

    def _fail_report(*args, **kwargs):
        raise AssertionError('Report generation should be skipped for --report-levels none')

    monkeypatch.setattr(pe.Workflow, 'run', _capture_run)
    monkeypatch.setattr(cli_run, 'build_report_dict', _fail_report)
    monkeypatch.setattr(cli_run, 'write_full_report', _fail_report)

    out_none = tmp_path / 'out_none'
    work_none = tmp_path / 'work_none'
    ret = run_fitlins(
        [
            str(bids_dir),
            str(out_none),
            'dataset',
            '-m',
            str(sample_model),
            '-w',
            str(work_none),
            '--database-path',
            str(database_path),
            '--space',
            'T1w',
            '--estimator',
            'nilearn',
            '--n-cpus',
            '1',
            '--report-levels',
            'none',
        ]
    )
    assert ret == 0
    assert captured['plugin'] == 'MultiProc'
    assert {
        'l1_model',
        'subject_model',
        'dataset_model',
        'allFoodGoodFood_model',
        'ds_design_matrix',
        'ds_run_contrast_maps',
        'ds_subject_contrast_maps',
        'ds_dataset_contrast_maps',
        'ds_allFoodGoodFood_contrast_maps',
    }.issubset(captured['nodes'])
    assert not any(name.startswith('plot_') for name in captured['nodes'])
    assert not any(name.endswith('_contrast_plots') for name in captured['nodes'])
    assert 'ds_model_warning' not in captured['nodes']
    assert not (out_none / 'reports').exists()

    desc = json.loads((out_none / 'dataset_description.json').read_text())
    assert desc['PipelineDescription']['Parameters']['report_levels'] == ['none']


def test_run_fitlins_report_levels_dataset_e2e(
    monkeypatch, tmp_path, bids_dir, bids_dset, sample_model
):
    from nipype.pipeline import engine as pe

    _, database_path = bids_dset

    # Execute the full Nipype workflow in-process via Linear to avoid forkserver
    # re-import overhead across MapNode subtasks in unit tests.
    orig_run = pe.Workflow.run

    def _run_linear(self, *args, **kwargs):
        assert kwargs.get('plugin') == 'MultiProc'
        return orig_run(self, plugin='Linear')

    monkeypatch.setattr(pe.Workflow, 'run', _run_linear)

    # --report-levels dataset: saves all stat maps & design TSVs, plots only dataset level.
    out_ds = tmp_path / 'out_dataset'
    work_ds = tmp_path / 'work_dataset'
    ret = run_fitlins(
        [
            str(bids_dir),
            str(out_ds),
            'dataset',
            '-m',
            str(sample_model),
            '-w',
            str(work_ds),
            '--database-path',
            str(database_path),
            '--participant-label',
            'bert',
            'ernie',
            '--space',
            'T1w',
            '--estimator',
            'nilearn',
            '--n-cpus',
            '1',
            '--report-levels',
            'dataset',
        ]
    )
    assert ret == 0
    assert list(out_ds.glob('node-run/**/*_design.tsv'))
    assert list(out_ds.glob('node-run/**/*_statmap.nii.gz'))
    assert list(out_ds.glob('node-subject/**/*_statmap.nii.gz'))
    assert list(out_ds.glob('node-dataset/**/*_statmap.nii.gz'))
    assert list(out_ds.glob('node-allFoodGoodFood/**/*_statmap.nii.gz'))
    assert not list(out_ds.glob('**/*.svg'))
    assert not list(out_ds.glob('node-run/**/*.png'))
    assert not list(out_ds.glob('node-subject/**/*.png'))
    assert list(out_ds.glob('node-dataset/**/*.png'))
    assert list(out_ds.glob('node-allFoodGoodFood/**/*.png'))

    desc = json.loads((out_ds / 'dataset_description.json').read_text())
    assert desc['PipelineDescription']['Parameters']['report_levels'] == ['dataset']

    report_html = Path(out_ds / 'reports' / 'model-junkfoodModel001.html').read_text()
    assert 'Participants (2): bert, ernie' in report_html
    assert '<h2>Dataset level</h2>' in report_html
    assert '<h2>All_food_good_food level</h2>' in report_html
    assert '<h2>Run level</h2>' not in report_html
    assert '<h2>Subject level</h2>' not in report_html
    assert '<h3>Design matrices</h3>' not in report_html
    assert 'Missing contrast skipped' not in report_html
    assert '<img src=""' not in report_html

    # --reports-only with --report-levels dataset rebuilds report without re-running workflow.
    (out_ds / 'reports' / 'model-junkfoodModel001.html').unlink()
    ret = run_fitlins(
        [
            str(bids_dir),
            str(out_ds),
            'dataset',
            '-m',
            str(sample_model),
            '-w',
            str(work_ds),
            '--database-path',
            str(database_path),
            '--participant-label',
            'bert',
            'ernie',
            '--space',
            'T1w',
            '--estimator',
            'nilearn',
            '--reports-only',
            '--report-levels',
            'dataset',
        ]
    )
    assert ret == 0
    assert (out_ds / 'reports' / 'model-junkfoodModel001.html').exists()
