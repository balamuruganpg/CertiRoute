"""Exact rational values with a float view for offline metric reporting.

The implementation lives in ``certiroute.exact_values`` so the installed package
(the dashboard in particular) does not import from this unpackaged directory.
These are the same objects, so ``isinstance`` checks agree across both names.
"""

from certiroute.exact_values import ExactFloat as ExactFloat
from certiroute.exact_values import IntervalEndpoint as IntervalEndpoint
from certiroute.exact_values import _exact_sidecar as _exact_sidecar
from certiroute.exact_values import _restore_exact as _restore_exact
from certiroute.exact_values import endpoint_exceeds as endpoint_exceeds
from certiroute.exact_values import exact_fraction as exact_fraction
from certiroute.exact_values import exact_mean as exact_mean
from certiroute.exact_values import exact_record as exact_record
from certiroute.exact_values import exact_text as exact_text
from certiroute.exact_values import format_percent as format_percent
from certiroute.exact_values import restore_exact_fields as restore_exact_fields
from certiroute.exact_values import scaled_float as scaled_float
