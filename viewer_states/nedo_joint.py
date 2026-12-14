"""Houdini registers the states it finds in viewer_states folders on its path."""

from nedo_houdini import joint_state


def createViewerStateTemplate():
    return joint_state.template()
