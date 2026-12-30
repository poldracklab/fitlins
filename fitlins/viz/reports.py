from os import path as op
from pathlib import Path
import jinja2
from bids.layout import add_config_paths, BIDSLayout

from ..data import load_resource
from ..utils import snake_to_camel, to_alphanum
from ..utils.bids import load_all_specs

PATH_PATTERNS = [
    'reports/[sub-{subject}/][ses-{session}/][level-{level}_][sub-{subject}_][ses-{session}_]'
    '[run-{run}_]model-{model}.html'
]

REPORT_LEVELS = ('run', 'session', 'subject', 'dataset')
REPORT_LEVEL_CHOICES = REPORT_LEVELS + ('all', 'none')

add_config_paths(fitlins=load_resource('fitlins.json'))


def normalize_report_levels(report_levels=None):
    """Normalize report level selection to a frozenset of BIDS Stats Models levels.

    Parameters
    ----------
    report_levels : None, str, or iterable of str
        Levels for which visual reports should be generated. Supported values are
        ``'run'``, ``'session'``, ``'subject'``, ``'dataset'``, ``'all'``, and
        ``'none'``. ``None`` enables all levels.

    Returns
    -------
    frozenset of str
        Enabled BIDS Stats Models levels (subset of ``REPORT_LEVELS``).

    Raises
    ------
    ValueError
        If an unknown level is given or ``'none'`` is combined with other levels.
    """
    if report_levels is None:
        return frozenset(REPORT_LEVELS)

    if isinstance(report_levels, str):
        raw_levels = [report_levels]
    else:
        raw_levels = list(report_levels)

    normalized = set()
    for level in raw_levels:
        if not isinstance(level, str):
            raise ValueError(f"Report level must be a string, got {type(level).__name__}.")
        normalized.add(level.lower())

    invalid = sorted(normalized - set(REPORT_LEVEL_CHOICES))
    if invalid:
        valid_str = ', '.join(REPORT_LEVEL_CHOICES)
        invalid_str = ', '.join(invalid)
        raise ValueError(
            f"Unknown report level(s): {invalid_str}. Valid choices are: {valid_str}."
        )

    if 'none' in normalized:
        if len(normalized) > 1:
            raise ValueError("'none' cannot be combined with other report levels.")
        return frozenset()

    if 'all' in normalized:
        return frozenset(REPORT_LEVELS)

    return frozenset(normalized)


def displayify(contrast_name):
    for match, repl in (('_gt_', ' &gt; '), ('_lt_', ' &lt; '), ('_vs_', ' vs. ')):
        contrast_name = contrast_name.replace(match, repl)
    return contrast_name


def deroot(val, root):
    if isinstance(val, str):
        if val.startswith(root):
            idx = len(root)
            if val[idx] == '/':
                idx += 1
            val = val[idx:]
    elif isinstance(val, list):
        val = [deroot(elem, root) for elem in val]
    elif isinstance(val, dict):
        val = {key: deroot(value, root) for key, value in val.items()}

    return val


def build_report_dict(deriv_dir, work_dir, graph, report_levels=None):
    enabled_levels = normalize_report_levels(report_levels)
    fl_layout = BIDSLayout(deriv_dir, config=['bids', 'derivatives', 'fitlins'], validate=False)
    reportlet_dir = Path(work_dir) / 'reportlets' / 'fitlins'
    wd_layout = (
        BIDSLayout(
            reportlet_dir,
            config=['bids', 'derivatives', 'fitlins'],
            validate=False,
        )
        if reportlet_dir.exists()
        else None
    )
    all_pngs = fl_layout.get(extension='.png')
    fig_dirs = set(
        (
            png.dirname,
            tuple(ent for ent in png.entities.items() if ent[0] not in ('suffix', 'contrast')),
        )
        for png in fl_layout.get(extension='.png')
    )

    report = {
        'dataset': {
            'name': graph.layout.description['Name'],
        },
        'model': graph.model,
        'nodes': [],
    }

    if 'DatasetDOI' in graph.layout.description:
        report['dataset']['doi'] = graph.layout.description['DatasetDOI']

    all_specs = {}
    load_all_specs(all_specs, None, graph.root_node)

    subjects = set()
    for node, colls in all_specs.items():
        for coll in colls:
            subj = coll.entities.get('subject')
            if subj:
                subjects.add(subj)
            else:
                for contrast_info in coll.contrasts:
                    c_subj = contrast_info.entities.get('subject')
                    if c_subj:
                        subjects.add(c_subj)

        node_level = graph.nodes[node].level
        if node_level not in enabled_levels:
            continue

        report_node = {'name': node, 'level': node_level, 'analyses': []}
        report['nodes'].append(report_node)
        for coll in colls:
            contrasts = coll.contrasts

            analysis_dict = {'entities': {}, 'contrasts': []}

            for contrast_info in contrasts:
                glassbrain = []
                cents = contrast_info.entities.copy()
                cents["level"] = coll.node.level
                cents["name"] = coll.node.name

                contrasts = coll.contrasts
                for key in ('datatype', 'desc', 'suffix', 'extension'):
                    cents.pop(key, None)
                for key in graph.layout.get_entities(metadata=True):
                    cents.pop(key, None)

                for k, v in cents.items():
                    if k in ("name", "contrast"):
                        cents.update({k: to_alphanum(str(v))})

                # Can't use cents directly since it has keys that are not filename entities
                # Can't use contrast_info.entities directly since some formatting is done to make things filename friendly
                file_entities = {key: val for key, val in cents.items() if key in contrast_info.entities}

                glassbrain = fl_layout.get(suffix='ortho', extension='png', **file_entities)

                analysis_dict['entities'] = {
                    key: val
                    for key, val in cents.items()
                    if key in ('subject', 'session', 'task', 'run') and val
                }

                analysis_dict['contrasts'].append(
                    {
                        'name': displayify(contrast_info.name),
                        'glassbrain': glassbrain[0].path if glassbrain else None,
                    }
                )

            ents = coll.entities.copy()
            report_node['analyses'].append(analysis_dict)
            # Space doesn't apply to design/contrast matrices, or resolution
            for k in ['space', 'res']:
                ents.pop(k, None)

            design_matrix = fl_layout.get(suffix='design', extension='svg', **ents)
            correlation_matrix = fl_layout.get(suffix='corr', extension='svg', **ents)
            contrast_matrix = fl_layout.get(suffix='contrasts', extension='svg', **ents)

            warning = (
                wd_layout.get(extension='.html', suffix='snippet', **ents)
                if wd_layout is not None
                else []
            )
            if design_matrix:
                analysis_dict['design_matrix'] = design_matrix[0].path
            if correlation_matrix:
                analysis_dict['correlation_matrix'] = correlation_matrix[0].path
            if contrast_matrix:
                analysis_dict['contrast_matrix'] = contrast_matrix[0].path
            if warning:
                analysis_dict['warning'] = Path(warning[0].path).read_text()

    report['subjects'] = sorted(subjects)

    return report


def write_full_report(report_dict, run_context, deriv_dir):
    fl_layout = BIDSLayout(deriv_dir, config=['bids', 'derivatives', 'fitlins'])

    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(searchpath=load_resource())
    )

    tpl = env.get_template('full_report.tpl')

    model_name = snake_to_camel(report_dict['model'].get('name') or "untitled")
    target_file = op.join(
        deriv_dir, fl_layout.build_path({'model': model_name}, PATH_PATTERNS, validate=False)
    )
    html = tpl.render(deroot({**report_dict, **run_context}, op.dirname(target_file)))
    Path(target_file).parent.mkdir(parents=True, exist_ok=True)
    Path(target_file).write_text(html)
