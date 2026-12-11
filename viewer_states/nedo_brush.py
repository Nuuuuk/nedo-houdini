"""Houdini registers the states it finds in viewer_states folders on its path."""

from nedo_houdini import brush


def createViewerStateTemplate():
    return brush.template()
