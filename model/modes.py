"""Depth requirements shared by training, data loading and inference."""
DEPTH_REQUIREMENTS = {
    'dual': ('vis', 'ir'), 'vis_depth': ('vis',), 'ir_depth': ('ir',),
    'appearance': (), 'direct': (),
}
MODES = tuple(DEPTH_REQUIREMENTS)


def required_depth(mode):
    if mode not in DEPTH_REQUIREMENTS:
        raise ValueError(f'Unknown mode: {mode}')
    return DEPTH_REQUIREMENTS[mode]
