import numpy as np

def remove_marker_layout_extras(figure, dot_axis):
    canvas = figure.get_size_inches().copy()
    protected = [(item, item.get_offsets().copy(), item.get_sizes().copy(),
                  None if item.get_array() is None else item.get_array().copy())
                 for item in dot_axis.collections]
    for patch in list(dot_axis.patches):
        patch.remove()
    for axis in list(figure.axes):
        if axis is dot_axis or hasattr(axis, '_colorbar'):
            continue
        count_axis = bool(axis.containers) or axis.get_xlabel() in ['Count', 'Cells', 'n']
        category_strip = bool(axis.patches) and not axis.collections and not axis.texts and not axis.axison
        if count_axis or category_strip:
            axis.remove()
    for item, offsets, sizes, values in protected:
        np.testing.assert_array_equal(item.get_offsets(), offsets)
        np.testing.assert_array_equal(item.get_sizes(), sizes)
        if values is not None:
            np.testing.assert_array_equal(item.get_array(), values)
    np.testing.assert_array_equal(figure.get_size_inches(), canvas)
    for axis in figure.axes:
        axis.grid(False)
        axis.patch.set_alpha(0)
