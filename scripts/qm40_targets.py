"""Pure QM40 X5 target conversion. Importing this module reads no data.

The structural cleaning script must not import or call this module. Use it
only after submitting the X5 preregistration and verifying the input pin.
"""

from decimal import Decimal, InvalidOperation, localcontext


NATIVE_TARGETS = ("Polarizability", "CV", "ZPE", "HOMO", "LUMO")
UNITS = {"qm9_alpha": "a0^3", "qm9_cv": "cal/(mol K)", "qm9_zpve": "Eh",
         "qm9_gap": "Eh", "qm9_homo": "Eh"}
KCAL_PER_EH = Decimal("627.5095")


def normalized_targets(row):
    native = {}
    for k in NATIVE_TARGETS:
        s = row[k]
        if not isinstance(s, str) or not s.strip():
            raise ValueError(f"missing QM40 target column value: {k}")
        try:
            n = Decimal(s)
        except InvalidOperation as exc:
            raise ValueError(f"invalid QM40 target column value: {k}") from exc
        if not n.is_finite():
            raise ValueError(f"non-finite QM40 target column value: {k}")
        native[k] = n
    with localcontext() as ctx:
        ctx.prec = 34
        return {"qm9_alpha": native["Polarizability"], "qm9_cv": native["CV"],
                "qm9_zpve": native["ZPE"] / KCAL_PER_EH,
                "qm9_gap": native["LUMO"] - native["HOMO"],
                "qm9_homo": native["HOMO"]}
