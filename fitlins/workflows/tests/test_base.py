from copy import deepcopy

import bids
import os
import pytest

from bids.modeling import BIDSStatsModelsGraph
from pathlib import Path

from ..base import init_fitlins_wf
from ...utils import config


@pytest.mark.parametrize("estimator", ["nistats", "afni"])
def test_init_fitlins_wf(estimator, tmp_path, bids_dir, bids_dset, sample_model):
    layout, database_path = bids_dset
    out_dir = bids_dir / 'derivatives' / 'fitlins'
    analysis_level = 'participant'
    space = "T1w"
    model = str(sample_model)
    desc = "preproc"
    # layout = bids.BIDSLayout(bids_dir, database_path=database_path)

    import json

    if os.path.exists(model):
        model_dict = json.loads(Path(model).read_text())
    graph = BIDSStatsModelsGraph(layout, model_dict)

    run_fitlins = init_fitlins_wf(
        database_path,
        out_dir,
        graph,
        analysis_level=analysis_level,
        space=space,
        estimator=estimator,
        model=model,
        base_dir=tmp_path,
        desc=desc,
    )
    run_fitlins.config = deepcopy(config.get_fitlins_config()._sections)
    run_fitlins.config['execution']['crashdump_dir'] = tmp_path
    run_fitlins.config['execution']['crashfile_format'] = 'txt'
    run_fitlins.run()


@pytest.mark.parametrize(
    'report_levels,expected_plot_nodes,excluded_plot_nodes',
    [
        (
            None,
            {
                'ds_model_warning',
                'plot_design',
                'plot_corr',
                'plot_run_contrast_matrix',
                'ds_design',
                'ds_corr',
                'ds_run_contrasts',
                'plot_run_contrasts',
                'ds_run_contrast_plots',
                'plot_subject_contrasts',
                'ds_subject_contrast_plots',
                'plot_dataset_contrasts',
                'ds_dataset_contrast_plots',
                'plot_allFoodGoodFood_contrasts',
                'ds_allFoodGoodFood_contrast_plots',
            },
            set(),
        ),
        (
            ['dataset'],
            {
                'plot_dataset_contrasts',
                'ds_dataset_contrast_plots',
                'plot_allFoodGoodFood_contrasts',
                'ds_allFoodGoodFood_contrast_plots',
            },
            {
                'ds_model_warning',
                'plot_design',
                'plot_corr',
                'plot_run_contrast_matrix',
                'ds_design',
                'ds_corr',
                'ds_run_contrasts',
                'plot_run_contrasts',
                'ds_run_contrast_plots',
                'plot_subject_contrasts',
                'ds_subject_contrast_plots',
            },
        ),
        (
            ['run', 'dataset'],
            {
                'ds_model_warning',
                'plot_design',
                'plot_corr',
                'plot_run_contrast_matrix',
                'ds_design',
                'ds_corr',
                'ds_run_contrasts',
                'plot_run_contrasts',
                'ds_run_contrast_plots',
                'plot_dataset_contrasts',
                'ds_dataset_contrast_plots',
                'plot_allFoodGoodFood_contrasts',
                'ds_allFoodGoodFood_contrast_plots',
            },
            {
                'plot_subject_contrasts',
                'ds_subject_contrast_plots',
            },
        ),
        (
            'none',
            set(),
            {
                'ds_model_warning',
                'plot_design',
                'plot_corr',
                'plot_run_contrast_matrix',
                'ds_design',
                'ds_corr',
                'ds_run_contrasts',
                'plot_run_contrasts',
                'ds_run_contrast_plots',
                'plot_subject_contrasts',
                'ds_subject_contrast_plots',
                'plot_dataset_contrasts',
                'ds_dataset_contrast_plots',
                'plot_allFoodGoodFood_contrasts',
                'ds_allFoodGoodFood_contrast_plots',
            },
        ),
    ],
)
def test_init_fitlins_wf_report_levels_graph(
    report_levels,
    expected_plot_nodes,
    excluded_plot_nodes,
    tmp_path,
    bids_dset,
    sample_model,
):
    import json

    layout, database_path = bids_dset
    model_dict = json.loads(Path(sample_model).read_text())
    graph = BIDSStatsModelsGraph(layout, model_dict)

    wf = init_fitlins_wf(
        database_path,
        tmp_path / 'out',
        graph,
        analysis_level='dataset',
        space='T1w',
        estimator='nilearn',
        model=str(sample_model),
        base_dir=tmp_path / 'work',
        desc='preproc',
        report_levels=report_levels,
    )
    node_names = set(wf.list_node_names())

    # Statistical modeling and TSV/NIfTI derivative sinks are always preserved.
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
    }.issubset(node_names)

    assert expected_plot_nodes.issubset(node_names)
    assert excluded_plot_nodes.isdisjoint(node_names)
