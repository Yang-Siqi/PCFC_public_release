"""pcfc - definitions, fitting interface and plotting code of the PCFC paper.

PCFC (pattern-constrained functional connectivity) summarizes a participant's FC along a regional weight pattern v,
q = vᵀ FC v (ASD vs TD, ABIDE I and II, Schaefer-100).

    pcfc.core        the PCFC quantities (q, assembly terms, connection contributions, Haufe map)
    pcfc.interface   the steps of the fitting code (documented stubs; the implementation is available from the
                     corresponding author on request)
    pcfc.plotting    drawing code of Figs. 1 to 3
    pcfc.config      paths and settings used by the figure scripts

Heavy imports are kept out of this file on purpose; import the submodules you need.
"""

__version__ = "1.1.0"
