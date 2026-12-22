"""Names of the ensemble products scored beside the single members.

An ensemble source is <family><kind>: the family is `wofs` (the 18 members of one
WoFS init), `hfsa` or `hfsb` (the lagged cycles of one HAFS configuration in a
window's sample) or `hafs` (HFSA and HFSB pooled); the kind is `mean` (the
ensemble mean) or `pmm` (the probability-matched mean, Ebert 2001). The names
double as the MODEL-tag prefix and the `source` column of the stat tables:

    wofsmean_i<init, 12 digits>     hfsapmm_c<youngest cycle, 10 digits>

Plain Python, so the pooling and plotting code can import it without NetCDF.
"""

FAMILIES = ("wofs", "hfsa", "hfsb", "hafs")
KINDS = ("mean", "pmm")
SOURCES = tuple(f"{f}{k}" for f in FAMILIES for k in KINDS)
MEMBER_SOURCES = ("hfsa", "hfsb", "wofs")          # single members, pooled
# HAFS configurations behind each HAFS family
FAMILY_CONFIGS = {"hfsa": ("HFSA",), "hfsb": ("HFSB",),
                  "hafs": ("HFSA", "HFSB")}

FAMILY_LABEL = {"wofs": "WoFS", "hfsa": "HFSA", "hfsb": "HFSB",
                "hafs": "HAFS (A+B)"}
KIND_LABEL = {"mean": "ens. mean", "pmm": "PM mean"}
KIND_LONG = {"mean": "Ensemble mean", "pmm": "Probability-matched mean"}


def ensemble_tag(source, init):
    """The MODEL tag of an ensemble run: wofsmean_i202410091500 (a WoFS init) or
    hfsapmm_c2024100912 (a HAFS ensemble's youngest cycle)."""
    if source.startswith("wofs"):
        return f"{source}_i{init:%Y%m%d%H%M}"
    return f"{source}_c{init:%Y%m%d%H}"


def split(source):
    """(family, kind) of an ensemble source name, or None for a member."""
    for kind in KINDS:
        if source.endswith(kind) and source[:-len(kind)] in FAMILIES:
            return source[:-len(kind)], kind
    return None


def is_ensemble(source):
    return split(source) is not None


def label(source):
    """'WoFS ens. mean', 'HAFS (A+B) PM mean'; members keep their own name."""
    parts = split(source)
    if parts is None:
        return {"hfsa": "HFSA", "hfsb": "HFSB", "wofs": "WoFS"}.get(source,
                                                                      source)
    return f"{FAMILY_LABEL[parts[0]]} {KIND_LABEL[parts[1]]}"
