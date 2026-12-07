"""The tables' reader: the numeric fields of a text table, parsed as the interface's read_table does.

Moved from the translation's modules (`pycosmolike/_cosmolike/`, the module named above each; the `legacy` branch keeps
them beside their plain loops), in their operations: array-in, array-out functions with no state. The translation's
modules import them from here.

"""

from pycosmolike.kernels import _accel as accel


# From pycosmolike/legacy/cosmolike/generic_interface.py
@accel.njit
def _read_table_fields_nb(b):
    """The rows and columns of a table of fields separated by spaces and tabs, lines by newlines, for
    _read_table_fast: (nrows, ncols) when every line that is not empty has the first such line's number of fields,
    else (-1, -1) (also for a line of spaces and tabs only, which read_table would keep and reject).

    Parameters: b, the text's bytes (uint8). Returns: (nrows, ncols).
    """
    nrows = 0
    ncols = -1
    fields = 0
    chars = 0
    blank = True  # the previous character is a space, a tab, or a newline (or the text starts)
    for i in range(b.size + 1):
        c = b[i] if i < b.size else 10
        if c == 10:
            if chars > 0:
                if fields == 0:
                    return -1, -1
                if ncols < 0:
                    ncols = fields
                elif fields != ncols:
                    return -1, -1
                nrows += 1
            fields = 0
            chars = 0
            blank = True
        elif c == 32 or c == 9:
            chars += 1
            blank = True
        else:
            chars += 1
            if blank:
                fields += 1
            blank = False
    if nrows == 0:
        return -1, -1
    return nrows, ncols
